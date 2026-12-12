"""Production memory SQL with a private SQLite adapter and deterministic vectors.

No network or LLM calls. The adapter verifies ownership/versions/tombstones,
not PostgreSQL lock behavior or semantic quality of the real E5 encoder.
"""
import contextlib
import json
import math
import re
import sqlite3
import unittest
from unittest.mock import patch
from uuid import UUID

import psycopg
from fastapi import HTTPException
from fastapi.testclient import TestClient
from fastapi import FastAPI
from opentelemetry import trace

from app import memory


def forbid_connection(*args, **kwargs):
    raise AssertionError("Real database access is forbidden in offline memory tests")


class Cursor:
    def __init__(self, cursor):
        self.cursor = cursor
    def convert(self, row):
        if row is None:
            return None
        value = dict(row)
        if "deleted" in value:
            value["deleted"] = bool(value["deleted"])
        return value
    def fetchone(self):
        return self.convert(self.cursor.fetchone())
    def fetchall(self):
        return [self.convert(row) for row in self.cursor.fetchall()]


class Database:
    def __init__(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.now = 1000.
        self.fail_vector = False
        self.db.create_function("clock_timestamp", 0, lambda: self.now)
        self.db.create_function("char_length", 1, len)
        self.db.create_function("btrim", 1, lambda x: x.strip())
        self.db.create_function("regexp", 2, lambda pattern, x: bool(re.fullmatch(pattern, x)))
        self.db.create_function("cosine_distance", 2, self.distance)
    @staticmethod
    def distance(a, b):
        a, b = json.loads(a), json.loads(b)
        return 1 - sum(x*y for x,y in zip(a,b)) / math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
    def __enter__(self):
        return self
    def __exit__(self, kind, error, traceback):
        self.db.rollback() if error else self.db.commit()
    def execute(self, sql, params=()):
        if sql.startswith("SET TRANSACTION"):
            return Cursor(self.db.execute("SELECT 1"))
        if self.fail_vector and sql == memory.VECTOR_UPSERT_SQL:
            raise psycopg.OperationalError("controlled vector write error")
        sql = sql.replace("%s", "?").replace(" FOR UPDATE", "").replace("::vector", "")
        sql = sql.replace("DEFAULT clock_timestamp()", "DEFAULT (clock_timestamp())")
        sql = sql.replace("memory_key ~", "memory_key REGEXP")
        sql = sql.replace("v.embedding <=> ?", "cosine_distance(v.embedding, ?)")
        values = tuple(str(value) if isinstance(value, UUID) else value for value in params)
        return Cursor(self.db.execute(sql, values))


class Encoder:
    def __init__(self):
        self.before_embed = None
        self.passages = []
    def embed_passages(self, texts):
        self.passages.extend(texts)
        if self.before_embed:
            self.before_embed()
        return [[1., *([0.] * 383)] for _ in texts]
    def embed_query(self, text):
        return [1., *([0.] * 383)]
    def token_count(self, text, kind="passage"):
        return len(text) + 4


class MemoryStore(unittest.TestCase):
    def setUp(self):
        self.db, self.encoder = Database(), Encoder()
        self.addCleanup(self.db.db.close)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(psycopg, "connect", side_effect=forbid_connection))
        self.stack.enter_context(patch.object(memory, "connect", return_value=self.db))
        self.stack.enter_context(patch.object(memory.embeddings, "get_encoder", return_value=self.encoder))
        self.stack.enter_context(patch.object(memory.embeddings, "fingerprint", return_value="f"*64))
        self.alice = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        self.anton = {"user_id": "anton", "tenant_id": "aurora", "role": "user"}
        self.olga = {"user_id": "olga", "tenant_id": "aurora", "role": "operator"}
        self.boris = {"user_id": "boris", "tenant_id": "borealis", "role": "user"}
        self.tracer = trace.get_tracer("memory-offline")
        memory.initialize()

    def search(self, identity=None):
        return memory.search("Для какой ОС инструкции?", 10, identity or self.alice, self.tracer)

    def assert_http(self, code, function, *args, **kwargs):
        with self.assertRaises(HTTPException) as error:
            function(*args, **kwargs)
        self.assertEqual(error.exception.status_code, code)

    def test_save_update_and_replay_preserve_id_and_advance_epoch_once(self):
        first = memory.save(self.alice, "client_os", "Linux", 0)
        self.assertEqual(first["version"], 1)
        self.assertEqual(memory.owner_state(self.alice)["epoch"], 1)
        self.assertEqual(memory.save(self.alice, "client_os", "Linux", 0), first)
        self.assertEqual(memory.owner_state(self.alice)["epoch"], 1)
        self.assert_http(409, memory.save, self.alice, "client_os", "Windows", 0)
        self.db.now += 1
        second = memory.save(self.alice, "client_os", "macOS", 1)
        self.assertEqual(second["memory_id"], first["memory_id"])
        self.assertEqual(second["version"], 2)
        self.assertEqual(memory.save(self.alice, "client_os", "macOS", 1), second)
        self.assertEqual(memory.owner_state(self.alice)["epoch"], 2)
        self.assertEqual(self.search()["memories"][0]["value"], "macOS")
        self.assert_http(409, memory.assert_epoch, self.alice, 1)

    def test_operator_and_other_owners_cannot_read_change_or_delete_fact(self):
        memory.save(self.alice, "private", "ALICE-PRIVATE", 0)
        for actor in (self.anton, self.olga, self.boris):
            with self.subTest(actor=actor["user_id"]):
                self.assert_http(404, memory.get, actor, "private")
                self.assert_http(404, memory.delete, actor, "private", 1)
                self.assertEqual(memory.list_memories(actor), [])
                self.assertEqual(self.search(actor)["memories"], [])
                own = memory.save(actor, "private", "OWN", 0)
                self.assertEqual(own["value"], "OWN")
                self.assertEqual(memory.get(self.alice, "private")["value"], "ALICE-PRIVATE")

    def test_deleted_fact_is_rejected_while_its_vector_remains(self):
        first = memory.save(self.alice, "private", "PRIVATE-593", 0)
        deleted = memory.delete(self.alice, "private", 1)
        self.assertEqual(deleted["version"], 2)
        self.assertIsNone(deleted["value"])
        vector = self.db.execute("SELECT * FROM agent_memory_vectors WHERE memory_id=%s", (first["memory_id"],)).fetchone()
        self.assertEqual(vector["version"], 1)
        self.assertEqual(memory.delete(self.alice, "private", 1), deleted)
        self.assertEqual(self.search()["memories"], [])
        self.assertEqual(memory.list_memories(self.alice), [])
        self.assert_http(404, memory.get, self.alice, "private")
        self.assertTrue(memory.get(self.alice, "private", include_deleted=True)["deleted"])
        # A new explicit save can reuse a stable id, but must know the tombstone version.
        self.assert_http(409, memory.save, self.alice, "private", "NEW", 0)
        restored = memory.save(self.alice, "private", "NEW", 2)
        self.assertEqual(restored["memory_id"], first["memory_id"])
        self.assertEqual(restored["version"], 3)

    def test_updated_source_rejects_old_index_version_and_rebuild_restores_only_active(self):
        a = memory.save(self.alice, "os", "Linux", 0)
        b = memory.save(self.alice, "private", "DELETE-ME", 0)
        memory.save(self.alice, "os", "macOS", 1)
        memory.delete(self.alice, "private", 1)
        self.db.execute("UPDATE agent_memory_vectors SET version=1 WHERE memory_id=%s", (a["memory_id"],))
        self.db.db.commit()
        self.assertEqual(self.search()["memories"], [])
        result = memory.rebuild()
        self.assertEqual(result["updated"], 1)
        self.assertEqual(self.search()["memories"][0]["value"], "macOS")
        self.assertIsNone(self.db.execute("SELECT * FROM agent_memory_vectors WHERE memory_id=%s", (b["memory_id"],)).fetchone())
        self.assertNotIn("private: DELETE-ME", self.encoder.passages[3:])

    def test_rebuild_does_not_restore_fact_deleted_during_embedding(self):
        memory.save(self.alice, "os", "Linux", 0)
        self.encoder.before_embed = lambda: memory.delete(self.alice, "os", 1)
        result = memory.rebuild()
        self.assertEqual(result["updated"], 0)
        self.assertEqual(result["skipped_changed"], 1)
        self.assertEqual(self.search()["memories"], [])
        self.assertEqual(self.db.execute("SELECT count(*) AS n FROM agent_memory_vectors").fetchone()["n"], 0)

    def test_failed_vector_write_rolls_back_fact_and_epoch(self):
        before = memory.save(self.alice, "os", "Linux", 0)
        self.db.fail_vector = True
        self.assert_http(503, memory.save, self.alice, "os", "macOS", 1)
        self.assertEqual(memory.get(self.alice, "os"), before)
        self.assertEqual(memory.owner_state(self.alice)["epoch"], 1)

    def test_empty_memory_does_not_load_encoder_and_query_prefix_is_bounded(self):
        with patch.object(memory.embeddings, "get_encoder", side_effect=AssertionError("must not load")):
            self.assertEqual(self.search()["memories"], [])
            self.assertEqual(memory.memory_health()["status"], "ready")
        bounded = memory.bounded_query("абв" * 800)
        self.assertLessEqual(self.encoder.token_count(bounded, "query"), 512)
        self.assertTrue(("абв" * 800).startswith(bounded))

    def test_http_schema_and_identity_are_enforced(self):
        users = {"Bearer alice": self.alice, "Bearer olga": self.olga}
        async def fetch(path, authorization):
            if authorization not in users:
                raise HTTPException(401, "Token required")
            return users[authorization]
        app = FastAPI()
        app.include_router(memory.create_memory_router(self.tracer, fetch))
        with TestClient(app) as client:
            self.assertEqual(client.get("/memories").status_code, 401)
            headers = {"Authorization": "Bearer alice"}
            saved = client.put("/memories/os", headers=headers, json={"value": "Linux", "expected_version": 0})
            self.assertEqual(saved.status_code, 200)
            self.assertEqual(client.put("/memories/os", headers=headers,
                json={"value": "macOS", "expected_version": 1, "tenant_id": "borealis"}).status_code, 422)
            self.assertEqual(client.post("/memories/search", headers=headers, json={"query": "OS", "user_id": "olga"}).status_code, 422)
            self.assertEqual(client.get("/memories/os", headers={"Authorization": "Bearer olga"}).status_code, 404)
            result = client.request("DELETE", "/memories/os", headers=headers, json={"expected_version": 1})
            self.assertEqual(result.status_code, 200)
            self.assertTrue(client.get("/memories/os", headers=headers).json()["result"]["deleted"])
            self.assertEqual(client.get("/memories", headers=headers).json()["result"]["memories"], [])
