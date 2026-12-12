"""Domain production writes with an isolated SQL adapter; no network or LLM.

The SQLite adapter checks atomicity/state contracts, not PostgreSQL row locking.
"""
import contextlib
import json
import sqlite3
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4

import psycopg
from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from app import domain_tickets as domain, ticket_core as core


KEY = "fixture-ticket-signing-key-0123456789"
ALICE = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
ANTON = {"user_id": "anton", "tenant_id": "aurora", "role": "user"}
OLGA = {"user_id": "olga", "tenant_id": "aurora", "role": "operator"}
BORIS = {"user_id": "boris", "tenant_id": "borealis", "role": "user"}


def forbidden_connection(*args, **kwargs):
    raise AssertionError("Offline ticket tests must not open real PostgreSQL")


class Cursor:
    def __init__(self, cursor):
        self.cursor = cursor
    @staticmethod
    def convert(row):
        if row is None:
            return None
        data = dict(row)
        if "body" in data:
            data["body"] = json.loads(data["body"])
        return data
    def fetchone(self):
        return self.convert(self.cursor.fetchone())
    def fetchall(self):
        return [self.convert(row) for row in self.cursor.fetchall()]


class Database:
    def __init__(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("clock_timestamp", 0, lambda: 1000.)
        self.db.execute("CREATE TABLE domain_state(kind text,id text,body text,PRIMARY KEY(kind,id))")
        self.next_number = 1000000
        self.fail_operation = False
    def __enter__(self):
        return self
    def __exit__(self, kind, error, traceback):
        self.db.rollback() if error else self.db.commit()
    def execute(self, sql, params=()):
        if sql.startswith(("SET LOCAL", "CREATE SEQUENCE")):
            return Cursor(self.db.execute("SELECT 1"))
        if sql.startswith("SELECT nextval"):
            number = self.next_number
            self.next_number += 1
            return Cursor(self.db.execute("SELECT ? AS number", (number,)))
        if self.fail_operation and sql == domain.INSERT_OPERATION_SQL:
            raise psycopg.OperationalError("controlled operation write failure")
        sql = sql.replace("%s", "?").replace(" FOR UPDATE", "")
        sql = sql.replace("DEFAULT clock_timestamp()", "DEFAULT (clock_timestamp())")
        values = tuple(str(value) if isinstance(value, UUID) else json.dumps(value.obj, ensure_ascii=False)
                       if isinstance(value, Jsonb) else value for value in params)
        return Cursor(self.db.execute(sql, values))


class DomainTickets(unittest.TestCase):
    def setUp(self):
        self.db = Database()
        self.addCleanup(self.db.db.close)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(psycopg, "connect", side_effect=forbidden_connection))
        self.stack.enter_context(patch.object(domain.store, "connect", return_value=self.db))
        self.stack.enter_context(patch.dict("os.environ", {"TICKET_API_KEY": KEY}))
        domain.initialize()
        self.payload = core.write_payload({"proposal_id": str(uuid4()), "version": 1,
            "service_id": "upload", "subject": "Медленная загрузка", "description": "Нужна помощь", "priority": "P2"})

    def signature(self, actor=ALICE, payload=None):
        return core.confirmation_signature(actor, payload or self.payload)

    def count(self, table="domain_state"):
        return self.db.execute("SELECT count(*) AS n FROM " + table).fetchone()["n"]

    def assert_http(self, expected, function, *args):
        with self.assertRaises(HTTPException) as caught:
            function(*args)
        self.assertEqual(caught.exception.status_code, expected)

    def test_create_and_repeated_confirmation_return_one_durable_ticket(self):
        first = domain.create(ALICE, self.payload, self.signature())
        self.assertFalse(first["replayed"])
        self.assertRegex(first["ticket"]["ticket_id"], r"^T[0-9]{1,30}$")
        self.assertEqual(first["ticket"]["user_id"], "alice")
        self.assertEqual(first["ticket"]["tenant_id"], "aurora")
        self.assertEqual(first["content_hash"], core.content_hash(self.payload))
        domain.initialize()
        # The caller may have lost the first committed HTTP response.
        again = domain.create(ALICE, self.payload, self.signature())
        self.assertTrue(again["replayed"])
        self.assertEqual(again["ticket"], first["ticket"])
        self.assertEqual(self.count(), 1)
        self.assertEqual(self.count("domain_ticket_operations"), 1)

    def test_same_key_with_modified_content_or_revision_conflicts(self):
        first = domain.create(ALICE, self.payload, self.signature())
        for field, value in (("description", "Другой текст"), ("proposal_version", 2)):
            changed = {**self.payload, field: value}
            self.assert_http(409, domain.create, ALICE, changed, self.signature(payload=changed))
        self.assertEqual(self.count(), 1)
        self.assertEqual(domain.create(ALICE, self.payload, self.signature())["ticket"], first["ticket"])

    def test_confirmation_is_bound_to_owner_even_for_operator(self):
        signature = self.signature()
        for actor in (ANTON, OLGA, BORIS):
            self.assert_http(403, domain.create, actor, self.payload, signature)
        self.assertEqual(self.count(), 0)
        # An operator can explicitly create only their own ticket, with their own grant.
        result = domain.create(OLGA, self.payload, self.signature(OLGA))
        self.assertEqual(result["ticket"]["user_id"], "olga")
        alice = domain.create(ALICE, self.payload, signature)
        self.assertNotEqual(alice["ticket"]["ticket_id"], result["ticket"]["ticket_id"])

    def test_missing_forged_or_reused_proof_has_no_effect(self):
        for signature in ("", "yes", "0" * 64):
            self.assert_http(403, domain.create, ALICE, self.payload, signature)
        changed = {**self.payload, "subject": "Вредоносная замена"}
        self.assert_http(403, domain.create, ALICE, changed, self.signature())
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.count("domain_ticket_operations"), 0)

    def test_result_and_idempotency_record_commit_atomically(self):
        self.db.fail_operation = True
        self.assert_http(503, domain.create, ALICE, self.payload, self.signature())
        self.assertEqual(self.count(), 0)
        self.assertEqual(self.count("domain_ticket_operations"), 0)
        self.db.fail_operation = False
        result = domain.create(ALICE, self.payload, self.signature())
        self.assertFalse(result["replayed"])
        self.assertEqual(self.count(), 1)

    def test_identifier_collision_preserves_existing_seed_ticket(self):
        original = {"ticket_id": "T1000000", "description": "Existing fixture"}
        self.db.execute("INSERT INTO domain_state VALUES ('tickets',%s,%s)", ("T1000000", Jsonb(original)))
        self.db.db.commit()
        result = domain.create(ALICE, self.payload, self.signature())
        self.assertEqual(result["ticket"]["ticket_id"], "T1000001")
        self.assertEqual(self.db.execute("SELECT body FROM domain_state WHERE id='T1000000'").fetchone()["body"], original)
        self.assertEqual(self.count(), 2)

    def test_http_schema_authentication_and_confirmation_are_independent(self):
        async def identity(authorization: str = Header("")):
            if authorization != "Bearer fixture-alice":
                raise HTTPException(401, "Требуется токен")
            return ALICE
        api = FastAPI()
        api.include_router(domain.create_domain_ticket_router(identity))
        with TestClient(api) as client:
            self.assertEqual(client.post("/tickets", json=self.payload).status_code, 401)
            auth = {"Authorization": "Bearer fixture-alice"}
            self.assertEqual(client.post("/tickets", json=self.payload, headers=auth).status_code, 403)
            headers = {**auth, "X-Nimbus-Confirmation": self.signature()}
            for extra in ("tenant_id", "user_id", "url"):
                self.assertEqual(client.post("/tickets", json={**self.payload, extra: "forged"}, headers=headers).status_code, 422)
            self.assertEqual(client.post("/tickets", json={**self.payload, "proposal_version": True}, headers=headers).status_code, 422)
            response = client.post("/tickets", json=self.payload, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["ticket"]["user_id"], "alice")
        self.assertEqual(self.count(), 1)


if __name__ == "__main__":
    unittest.main()
