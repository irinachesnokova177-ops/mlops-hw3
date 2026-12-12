"""Production request-state contracts, using only a private in-memory SQLite DB.

The adapter translates the small SQL subset exercised by these state tests.
It does not emulate PostgreSQL row locks, process concurrency or its query planner;
those are verified by the separate integration demonstration on the project DB.
Real psycopg.connect is blocked even if a patch or an implementation changes.
"""
import contextlib
import json
import sqlite3
import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb
from fastapi import HTTPException
def forbid_real_connection(*args, **kwargs):
    raise AssertionError("Real PostgreSQL connections are forbidden in offline state tests")


with patch.object(psycopg, "connect", side_effect=forbid_real_connection):
    from app import dialogs
    from app import agent_state as state


class Cursor:
    def __init__(self, cursor):
        self.cursor = cursor
    def convert(self, row):
        if row is None:
            return None
        result = dict(row)
        for key in ("config_snapshot", "metrics"):
            if key in result:
                result[key] = json.loads(result[key])
        return result
    def fetchone(self):
        return self.convert(self.cursor.fetchone())
    def fetchall(self):
        return [self.convert(row) for row in self.cursor.fetchall()]


class Database:
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.now = 1000.0
        self.after_assistant_insert = None
        self.fail_finalize = False
        self.db.create_function("clock_timestamp", 0, lambda: self.now)
        self.db.create_function("char_length", 1, len)
        self.db.create_function("json_merge", 2, lambda a, b: json.dumps({**json.loads(a), **json.loads(b)}))
        self.db.executescript("""
            CREATE TABLE agent_dialogs(dialog_id text PRIMARY KEY, user_id text, tenant_id text, title text, created_at real);
            CREATE TABLE agent_messages(sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id text UNIQUE, dialog_id text REFERENCES agent_dialogs(dialog_id), role text,
                content text, created_at real DEFAULT (clock_timestamp()));
        """)
    def __enter__(self):
        return self
    def __exit__(self, kind, error, traceback):
        self.db.rollback() if error else self.db.commit()
    def execute(self, sql, params=()):
        if sql.startswith("ALTER TABLE agent_messages ADD COLUMN IF NOT EXISTS"):
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(agent_messages)")}
            if "request_id" in columns:
                return Cursor(self.db.execute("SELECT 1"))
            sql = sql.replace("ADD COLUMN IF NOT EXISTS", "ADD COLUMN")
        if self.fail_finalize and sql.startswith("UPDATE agent_requests SET state='completed'"):
            raise psycopg.OperationalError("controlled finalization failure")
        adapted = sql.replace("%s", "?").replace(" FOR UPDATE", "").replace("::jsonb", "").replace("::timestamptz", "")
        adapted = adapted.replace("DEFAULT clock_timestamp()", "DEFAULT (clock_timestamp())")
        adapted = adapted.replace("clock_timestamp()+(? * interval '1 second')", "(clock_timestamp()+?)")
        adapted = adapted.replace("metrics=metrics || ?", "metrics=json_merge(metrics, ?)")
        values = tuple(v.timestamp() if isinstance(v, datetime) else str(v) if isinstance(v, UUID) else json.dumps(v.obj, ensure_ascii=False)
                       if isinstance(v, Jsonb) else v for v in params)
        cursor = self.db.execute(adapted, values)
        if "VALUES (?,?, 'assistant'" in adapted or "VALUES (?,?,'assistant'" in adapted:
            if self.after_assistant_insert:
                self.after_assistant_insert()
        return Cursor(cursor)


class StateContracts(unittest.TestCase):
    def setUp(self):
        self.db = Database()
        self.addCleanup(self.db.db.close)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(psycopg, "connect", side_effect=forbid_real_connection))
        self.stack.enter_context(patch.object(dialogs, "connect", return_value=self.db))
        self.stack.enter_context(patch.object(state, "connect", return_value=self.db))
        # Keep the real dialogs.transaction error mapping; it uses the patched
        # dialogs.connect. state.transaction is its imported alias, also isolated.
        self.alice = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        self.boris = {"user_id": "boris", "tenant_id": "borealis", "role": "user"}
        self.dialog = str(uuid4())
        self.other = str(uuid4())
        for dialog, actor in ((self.dialog, self.alice), (self.other, self.boris)):
            self.db.execute("INSERT INTO agent_dialogs VALUES (%s,%s,%s,%s,%s)",
                            (dialog, actor["user_id"], actor["tenant_id"], "test", self.db.now))
        self.db.execute("INSERT INTO agent_messages(message_id,dialog_id,role,content) VALUES (%s,%s,'user',%s)",
                        (str(uuid4()), self.dialog, "Legacy message"))
        self.db.db.commit()
        state.initialize()

    def claim(self, text="question", key="request-1", config="baseline", dialog=None, actor=None, lease=90):
        return state.claim(dialog or self.dialog, actor or self.alice, text, key,
                           {"config_version": config, "max_output_tokens": 500}, "a" * 32, lease)

    def count(self, role=None):
        sql = "SELECT count(*) AS count FROM agent_messages"
        row = self.db.execute(sql + (" WHERE role=%s" if role else ""), (role,) if role else ()).fetchone()
        return row["count"]

    def assert_http(self, code, function, *args, **kwargs):
        with self.assertRaises(HTTPException) as error:
            function(*args, **kwargs)
        self.assertEqual(error.exception.status_code, code)

    def test_claim_is_atomic_and_prevents_two_running_requests(self):
        first = self.claim()
        self.assertTrue(first["created"])
        self.assertEqual(first["request"]["state"], "running")
        self.assertEqual(self.count("user"), 2)
        self.assert_http(409, self.claim)
        self.assert_http(409, self.claim, text="different")
        self.assert_http(409, self.claim, key="request-2")
        self.assertEqual(self.count("user"), 2)
        self.assertTrue(self.claim(dialog=self.other, actor=self.boris)["created"])

    def test_completion_and_replay_do_not_duplicate_messages_or_use_new_config(self):
        request = self.claim(text=" question ")["request"]
        result = state.complete(request["request_id"], self.alice, "Answer\n", {"input_tokens": 10})
        self.assertEqual(result["state"], "completed")
        self.assertEqual(result["answer_text"], "Answer\n")
        self.assertEqual(self.count("assistant"), 1)
        replay = self.claim(text="question", config="candidate")
        self.assertFalse(replay["created"])
        self.assertEqual(replay["request"]["config_version"], "baseline")
        self.assertEqual(replay["request"]["metrics"]["input_tokens"], 10)
        again = state.complete(request["request_id"], self.alice, "A different late result")
        self.assertEqual(again["answer_text"], "Answer\n")
        self.assertEqual(self.count("assistant"), 1)

    def test_cancelled_request_cannot_be_completed_but_late_usage_is_recorded(self):
        request = self.claim()["request"]
        state.fail(request["request_id"], self.alice, "client_disconnected", cancelled=True)
        late = state.complete(request["request_id"], self.alice, "Late answer", {"output_tokens": 20})
        self.assertEqual(late["state"], "cancelled")
        self.assertEqual(late["terminal_reason"], "client_disconnected")
        self.assertEqual(late["metrics"]["output_tokens"], 20)
        self.assertEqual(self.count("assistant"), 0)
        self.assertFalse(self.claim()["created"])

    def test_history_has_legacy_and_completed_pairs_but_not_failed_or_current(self):
        first = self.claim("Successful question", "success")["request"]
        state.complete(first["request_id"], self.alice, "Successful answer")
        failed = self.claim("Failed question", "failed")["request"]
        state.fail(failed["request_id"], self.alice, "provider_timeout")
        current = self.claim("Current question", "current")["request"]
        self.assertEqual(state.history(current["request_id"], self.alice), [
            {"role": "user", "content": "Legacy message"},
            {"role": "user", "content": "Successful question"},
            {"role": "assistant", "content": "Successful answer"},
        ])

    def test_memory_cutoff_excludes_old_request_even_if_its_answer_was_saved_later(self):
        old = self.claim("Old user preference", "before-memory-write")["request"]
        self.db.now += 1
        cutoff = datetime.fromtimestamp(self.db.now, timezone.utc)
        self.db.now += 1
        state.complete(old["request_id"], self.alice, "Old preference in late answer")
        self.db.now += 1
        fresh = self.claim("New question", "after-memory-write")["request"]
        state.complete(fresh["request_id"], self.alice, "New answer")
        current = self.claim("Current", "current")["request"]
        self.assertEqual(state.history(current["request_id"], self.alice, since=cutoff), [
            {"role": "user", "content": "New question"},
            {"role": "assistant", "content": "New answer"},
        ])

    def test_expiration_is_observable_and_unblocks_next_request(self):
        request = self.claim(lease=1)["request"]
        self.db.now += 2
        expired = state.get_request(request["request_id"], self.alice)
        self.assertEqual((expired["state"], expired["terminal_reason"]), ("failed", "deadline"))
        self.assertTrue(self.claim(key="new")["created"])
        self.assertEqual(state.complete(request["request_id"], self.alice, "Too late")["state"], "failed")
        self.assertEqual(self.count("assistant"), 0)

    def test_deadline_between_assistant_insert_and_final_state_removes_draft(self):
        request = self.claim(lease=1)["request"]
        self.db.after_assistant_insert = lambda: setattr(self.db, "now", self.db.now + 2)
        result = state.complete(request["request_id"], self.alice, "Too late inside transaction")
        self.assertEqual((result["state"], result["terminal_reason"]), ("failed", "deadline"))
        self.assertEqual(self.count("assistant"), 0)

    def test_manual_append_guard_refuses_active_request(self):
        request = self.claim()["request"]
        self.assert_http(409, state.ensure_dialog_idle, self.db, self.dialog)
        state.fail(request["request_id"], self.alice, "cancelled", cancelled=True)
        state.ensure_dialog_idle(self.db, self.dialog)

    def test_request_access_is_private_even_for_operator(self):
        request = self.claim()["request"]
        others = [self.boris, {"user_id": "anton", "tenant_id": "aurora", "role": "user"},
                  {"user_id": "olga", "tenant_id": "aurora", "role": "operator"}]
        for actor in others:
            for function, extra in ((state.get_request, ()), (state.history, ()),
                                    (state.complete, ("forged",)), (state.fail, ("forged",))):
                with self.subTest(actor=actor["user_id"], operation=function.__name__):
                    self.assert_http(404, function, request["request_id"], actor, *extra)
        self.assertEqual(self.count("assistant"), 0)
        self.assertEqual(state.get_request(request["request_id"], self.alice)["state"], "running")

    def test_configuration_secrets_and_invalid_answers_are_rejected(self):
        with self.assertRaises(ValueError):
            state.claim(self.dialog, self.alice, "q", "key", {"config_version": "v1", "api_key": "secret"}, "a" * 32)
        self.assertEqual(self.count("user"), 1)
        request = self.claim()["request"]
        for answer in ("", " \n ", "x" * 4001, "bad\x00value"):
            with self.subTest(answer_length=len(answer)), self.assertRaises(ValueError):
                state.complete(request["request_id"], self.alice, answer)
        self.assertEqual(self.count("assistant"), 0)

    def test_initialization_preserves_data_and_expires_due_requests(self):
        request = self.claim(lease=1)["request"]
        state.initialize()
        self.assertEqual(state.get_request(request["request_id"], self.alice)["state"], "running")
        self.db.now += 2
        state.initialize()
        self.assertEqual(self.count("user"), 2)
        self.assertEqual(state.get_request(request["request_id"], self.alice)["state"], "failed")

    def test_failed_finalization_rolls_back_assistant_message(self):
        request = self.claim()["request"]
        self.db.fail_finalize = True
        self.assert_http(503, state.complete, request["request_id"], self.alice, "Cannot commit")
        self.assertEqual(self.count("assistant"), 0)
        self.assertEqual(state.get_request(request["request_id"], self.alice)["state"], "running")


if __name__ == "__main__":
    unittest.main(verbosity=2)
