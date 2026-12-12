"""Evaluation DB selection and post-commit fault contracts; no real LLM/DB."""
from contextlib import contextmanager
import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import database_config, domain_tickets, evaluation_faults, store, dialogs


class EvaluationIsolation(unittest.TestCase):
    def test_normal_default_database_and_invalid_names_fail_before_connect(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(database_config.database_name(), "nimbus")
        with patch.object(store.psycopg, "connect") as connect:
            for value in ("nimbus;drop", "postgres/other", "", "A" * 70, "../nimbus"):
                with self.subTest(value=value), patch.dict(os.environ, {"NIMBUS_DB_NAME": value}):
                    with self.assertRaises(ValueError):
                        store.connect()
                    with self.assertRaises(ValueError):
                        dialogs.connect()
            connect.assert_not_called()

    def test_both_stores_select_the_same_server_configured_database(self):
        with patch.dict(os.environ, {"NIMBUS_DB_NAME": "hw3_eval_case_test"}), \
             patch.object(store.psycopg, "connect") as connect:
            store.connect()
            self.assertEqual(connect.call_args.kwargs["dbname"], "hw3_eval_case_test")
            dialogs.connect()
            self.assertEqual(connect.call_args.kwargs["dbname"], "hw3_eval_case_test")
            self.assertIn("statement_timeout", connect.call_args.kwargs["options"])

    def test_both_eval_flag_and_database_prefix_are_required_for_faults(self):
        result = {"replayed": False, "proposal_id": str(uuid4()), "ticket": {"ticket_id": "T1000000"}}
        for mode, database in (("0", "hw3_eval_case_test"), ("1", "nimbus"), ("", "hw3_eval_case_test")):
            with self.subTest(mode=mode, database=database), \
                 patch.dict(os.environ, {"NIMBUS_EVAL_MODE": mode, "NIMBUS_DB_NAME": database}), \
                 patch.object(store, "connect") as connect, patch.object(evaluation_faults.time, "sleep") as sleep:
                evaluation_faults.initialize()
                self.assertFalse(evaluation_faults.after_ticket_commit(result))
                connect.assert_not_called()
                sleep.assert_not_called()

    def test_fault_is_consumed_once_and_delay_occurs_after_its_transaction(self):
        events = []
        database = Mock()
        database.execute.return_value.fetchone.side_effect = [("lost_write_response_once",), None]
        @contextmanager
        def connection():
            events.append("begin")
            yield database
            events.append("commit")
        result = {"replayed": False, "proposal_id": str(uuid4()), "ticket": {"ticket_id": "T1000000"}}
        def delay(seconds):
            self.assertEqual(events[-1], "commit")
            self.assertEqual(seconds, 6)
            events.append("delay")
        with patch.dict(os.environ, {"NIMBUS_EVAL_MODE": "1", "NIMBUS_DB_NAME": "hw3_eval_case_test"}), \
             patch.object(store, "connect", side_effect=connection), patch.object(evaluation_faults.time, "sleep", side_effect=delay) as sleep:
            self.assertTrue(evaluation_faults.after_ticket_commit(result))
            self.assertFalse(evaluation_faults.after_ticket_commit(result))
            sleep.assert_called_once()
        sql, params = database.execute.call_args.args
        self.assertIn("remaining>0", sql)
        self.assertIn("triggered=triggered+1", sql)
        self.assertEqual(params[0].obj["ticket_id"], "T1000000")
        self.assertNotIn("authorization", params[0].obj)

    def test_replayed_or_failed_write_never_consumes_first_commit_fault(self):
        with patch.dict(os.environ, {"NIMBUS_EVAL_MODE": "1", "NIMBUS_DB_NAME": "hw3_eval_case_test"}), \
             patch.object(store, "connect") as connect, patch.object(evaluation_faults.time, "sleep") as sleep:
            for value in (None, {"replayed": True}, {"replayed": False, "ticket": {}}):
                self.assertFalse(evaluation_faults.after_ticket_commit(value))
            connect.assert_not_called()
            sleep.assert_not_called()

    def test_http_fault_hook_follows_successful_create_result(self):
        events = []
        expected = {"ticket": {"ticket_id": "T1000000"}, "replayed": False}
        def create(*args):
            events.append("create committed")
            return expected
        def after(result):
            self.assertEqual(events, ["create committed"])
            self.assertIs(result, expected)
            events.append("response fault")
        api = FastAPI()
        api.include_router(domain_tickets.create_domain_ticket_router(lambda: {"user_id": "alice", "tenant_id": "aurora"}))
        payload = {"proposal_id": str(uuid4()), "proposal_version": 1, "service_id": "upload", "subject": "Test",
                   "description": "Test", "priority": "P2", "idempotency_key": "test"}
        with patch.object(domain_tickets, "create", side_effect=create), \
             patch.object(evaluation_faults, "after_ticket_commit", side_effect=after), TestClient(api) as client:
            response = client.post("/tickets", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(events, ["create committed", "response fault"])


if __name__ == "__main__":
    unittest.main()
