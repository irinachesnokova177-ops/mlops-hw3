"""Proposal SQL and confirmation HTTP contracts, without external services/LLM.

SQLite adapts the exercised PostgreSQL expressions. MockTransport commits into
an isolated domain ledger before losing a response. Neither emulates PostgreSQL
row-lock concurrency; native SQL and on-device checks cover that separately.
"""
import asyncio
import contextlib
import copy
import json
import os
import sqlite3
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
import psycopg
from psycopg.types.json import Jsonb
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from app import tickets


ALICE = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
BORIS = {"user_id": "boris", "tenant_id": "borealis", "role": "user"}
OLGA = {"user_id": "olga", "tenant_id": "aurora", "role": "operator"}
AUTH = "Bearer fixture-alice-token-0123456789"
KEY = "fixture-ticket-key-01234567890123456789"
CONTENT = {"service_id": "upload", "subject": "Медленная загрузка", "description": "Файл report.csv загружается медленно.", "priority": "P2"}


def no_database(*args, **kwargs):
    raise AssertionError("Real DB access is forbidden in offline ticket tests")


class Cursor:
    def __init__(self, cursor):
        self.cursor = cursor
    def convert(self, row):
        if row is None:
            return None
        value = dict(row)
        if value.get("ticket_result") is not None:
            value["ticket_result"] = json.loads(value["ticket_result"])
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
        self.fail_finalize = False
        self.db.create_function("clock_timestamp", 0, lambda: self.now)
        self.db.create_function("char_length", 1, len)
        self.db.create_function("btrim", 1, lambda value: value.strip())
        self.db.executescript("""
            CREATE TABLE agent_dialogs(dialog_id text PRIMARY KEY,user_id text,tenant_id text,title text,created_at real);
            CREATE TABLE agent_requests(request_id text PRIMARY KEY,dialog_id text,user_id text,tenant_id text,
                state text,deadline_at real,terminal_reason text,finished_at real);
        """)
    def __enter__(self):
        return self
    def __exit__(self, kind, error, tb):
        self.db.rollback() if error else self.db.commit()
    def execute(self, sql, params=()):
        if self.fail_finalize and sql.startswith("UPDATE agent_ticket_proposals SET state='created'"):
            raise psycopg.OperationalError("Controlled final DB error")
        adapted = sql.replace("%s", "?").replace(" FOR UPDATE", "")
        adapted = adapted.replace("DEFAULT clock_timestamp()", "DEFAULT (clock_timestamp())")
        adapted = adapted.replace("clock_timestamp()+(? * interval '1 second')", "(clock_timestamp()+?)")
        values = tuple(str(v) if isinstance(v, UUID) else json.dumps(v.obj, ensure_ascii=False)
                       if isinstance(v, Jsonb) else v for v in params)
        return Cursor(self.db.execute(adapted, values))


class Fixture:
    def setup_fixture(self):
        self.db = Database()
        self.addCleanup(self.db.db.close)
        self.patches = contextlib.ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch.object(psycopg, "connect", side_effect=no_database))
        self.patches.enter_context(patch.object(tickets, "connect", return_value=self.db))
        self.patches.enter_context(patch.dict(os.environ, {"TICKET_API_KEY": KEY}))
        self.dialog = str(uuid4())
        self.other_dialog = str(uuid4())
        for dialog, identity in ((self.dialog, ALICE), (self.other_dialog, BORIS)):
            self.db.execute("INSERT INTO agent_dialogs VALUES (%s,%s,%s,%s,%s)",
                            (dialog, identity["user_id"], identity["tenant_id"], "test", self.db.now))
        self.db.db.commit()
        tickets.initialize()
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider(sampler=ALWAYS_ON)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.addCleanup(self.provider.shutdown)
        self.tracer = self.provider.get_tracer("ticket-contracts")

    def draft(self, fields=None):
        return tickets.prepare(ALICE, self.dialog, fields or CONTENT)

    def confirmation(self, proposal, key="confirmation-1"):
        return {"version": proposal["version"], "content_hash": proposal["content_hash"], "idempotency_key": key}

    def http_error(self, status, function, *args, **kwargs):
        with self.assertRaises(HTTPException) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.status_code, status)
        return caught.exception

    def ticket_for(self, proposal):
        return {"ticket_id": "T1000001", "tenant_id": ALICE["tenant_id"], "user_id": ALICE["user_id"],
                "status": "open", **tickets.core.normalize_content(proposal)}


class ProposalStore(Fixture, unittest.TestCase):
    def setUp(self):
        self.setup_fixture()

    def test_identical_draft_reuses_id_revision_supersedes_and_cannot_confirm_old(self):
        first = self.draft()
        self.assertEqual(first["state"], "pending")
        self.assertIsNone(first["ticket_id"])
        self.assertEqual(self.draft()["proposal_id"], first["proposal_id"])
        second = self.draft({**CONTENT, "description": "Проблема только с другим файлом."})
        self.assertNotEqual(first["proposal_id"], second["proposal_id"])
        self.assertEqual(second["version"], 2)
        self.assertEqual(tickets.get(ALICE, first["proposal_id"])["state"], "superseded")
        self.assertEqual(tickets.latest(ALICE, self.dialog)["proposal_id"], second["proposal_id"])
        self.http_error(409, tickets.claim_confirmation, ALICE, first["proposal_id"], self.confirmation(first))
        self.assertEqual(self.db.execute("SELECT count(*) AS n FROM agent_ticket_confirmation_keys").fetchone()["n"], 0)

    def test_proposals_and_confirmation_are_private_even_for_operator(self):
        proposal = self.draft()
        for actor in (BORIS, OLGA, {**ALICE, "user_id": "anton"}):
            self.http_error(404, tickets.get, actor, proposal["proposal_id"])
            self.http_error(404, tickets.latest, actor, self.dialog)
            self.http_error(404, tickets.prepare, actor, self.dialog, CONTENT)
            self.http_error(404, tickets.claim_confirmation, actor, proposal["proposal_id"], self.confirmation(proposal))
        self.assertEqual(tickets.get(ALICE, proposal["proposal_id"])["state"], "pending")

    def test_version_content_and_client_key_are_bound_to_immutable_proposal(self):
        proposal = self.draft()
        body = self.confirmation(proposal)
        self.http_error(409, tickets.claim_confirmation, ALICE, proposal["proposal_id"], {**body, "version": 2})
        self.http_error(409, tickets.claim_confirmation, ALICE, proposal["proposal_id"], {**body, "content_hash": "b"*64})
        self.http_error(409, tickets.finalize_confirmation, ALICE, proposal["proposal_id"], self.ticket_for(proposal))
        tickets.claim_confirmation(ALICE, proposal["proposal_id"], body)
        tickets.finalize_confirmation(ALICE, proposal["proposal_id"], self.ticket_for(proposal))
        replay = tickets.claim_confirmation(ALICE, proposal["proposal_id"], self.confirmation(proposal, "other-key"))
        self.assertFalse(replay["acquired"])
        self.assertTrue(replay["replayed"])
        other = self.draft({**CONTENT, "subject": "Новый отдельный запрос"})
        self.http_error(409, tickets.claim_confirmation, ALICE, other["proposal_id"], self.confirmation(other))
        self.assertEqual(tickets.get(ALICE, other["proposal_id"])["state"], "pending")

    def test_live_lease_blocks_duplicate_and_expiry_allows_reconciliation_not_edit(self):
        proposal = self.draft()
        body = self.confirmation(proposal)
        first = tickets.claim_confirmation(ALICE, proposal["proposal_id"], body)
        self.assertEqual(first["row"]["state"], "confirmed")
        self.http_error(409, tickets.claim_confirmation, ALICE, proposal["proposal_id"], body)
        self.http_error(409, tickets.prepare, ALICE, self.dialog, {**CONTENT, "subject": "Изменение"})
        self.db.now += tickets.config()["lease_seconds"] + 1
        second = tickets.claim_confirmation(ALICE, proposal["proposal_id"], body)
        self.assertNotEqual(first["lease_token"], second["lease_token"])
        tickets.release_confirmation(ALICE, proposal["proposal_id"], first["lease_token"], "ticket_outcome_unknown")
        self.http_error(409, tickets.claim_confirmation, ALICE, proposal["proposal_id"], body)
        tickets.release_confirmation(ALICE, proposal["proposal_id"], second["lease_token"], "ticket_outcome_unknown")
        self.assertTrue(tickets.claim_confirmation(ALICE, proposal["proposal_id"], body)["acquired"])

    def test_only_current_owned_agent_request_can_prepare_during_generation(self):
        request_id = str(uuid4())
        self.db.execute("INSERT INTO agent_requests VALUES (%s,%s,%s,%s,'running',%s,NULL,NULL)",
                        (request_id, self.dialog, ALICE["user_id"], ALICE["tenant_id"], self.db.now+100))
        self.db.db.commit()
        self.http_error(409, tickets.prepare, ALICE, self.dialog, CONTENT)
        self.http_error(409, tickets.prepare, ALICE, self.dialog, CONTENT, str(uuid4()))
        proposal = tickets.prepare(ALICE, self.dialog, CONTENT, request_id)
        self.assertEqual(proposal["origin_request_id"], request_id)
        self.http_error(409, tickets.claim_confirmation, ALICE, proposal["proposal_id"], self.confirmation(proposal))

    def test_http_contract_rejects_free_text_confirmation_and_forged_scope(self):
        async def domain_fetch(path, authorization=""):
            if authorization != AUTH:
                raise HTTPException(401, "Missing token")
            return dict(ALICE)
        app = FastAPI()
        app.include_router(tickets.create_ticket_router(self.tracer, domain_fetch))
        with TestClient(app) as client:
            headers = {"Authorization": AUTH}
            self.assertEqual(client.get(f"/dialogs/{self.dialog}/proposals/latest").status_code, 401)
            for extra in ("tenant_id", "user_id", "confirmed"):
                response = client.post(f"/dialogs/{self.dialog}/proposals", json={**CONTENT, extra: "forged"}, headers=headers)
                self.assertEqual(response.status_code, 422)
            response = client.post(f"/dialogs/{self.dialog}/proposals", json=CONTENT, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            proposal = response.json()["result"]
            response = client.post(f"/proposals/{proposal['proposal_id']}/confirm", json={"text": "да"}, headers=headers)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(tickets.get(ALICE, proposal["proposal_id"])["state"], "pending")


class DomainLedger:
    """An isolated controlled HTTP service: commit first, then lose the response."""
    def __init__(self):
        self.operations = {}
        self.calls = 0
        self.lost_once = False
        self.always_lost = False
        self.bad_owner = False
        self.rate_limited = False
        self.block_after_commit = False
        self.committed = asyncio.Event()
    async def __call__(self, request):
        self.calls += 1
        body = json.loads(request.content)
        assert request.url == "http://domain:9001/tickets"
        assert request.headers["Authorization"] == AUTH
        assert tickets.core.verify_confirmation(ALICE, body, request.headers["X-Nimbus-Confirmation"])
        if self.rate_limited:
            return httpx.Response(429, headers={"Retry-After": "50"})
        key = body["idempotency_key"]
        replay = key in self.operations
        if not replay:
            self.operations[key] = {"ticket_id": "T"+str(1000000+len(self.operations)+1),
                "tenant_id": ALICE["tenant_id"], "user_id": ALICE["user_id"], "status": "open",
                **tickets.core.normalize_content(body)}
        self.committed.set()
        if self.block_after_commit:
            await asyncio.Event().wait()
        if self.always_lost or self.lost_once and self.calls == 1:
            raise httpx.ReadError("Controlled lost response after commit", request=request)
        ticket = copy.deepcopy(self.operations[key])
        if self.bad_owner:
            ticket["user_id"] = "boris"
        return httpx.Response(200, json={"ticket": ticket, "proposal_id": body["proposal_id"],
            "proposal_version": body["proposal_version"], "content_hash": tickets.core.content_hash(body),
            "idempotency_key": key, "replayed": replay})


class ConfirmationHTTP(Fixture, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.setup_fixture()
        self.domain = DomainLedger()
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self.domain))
        self.addAsyncCleanup(self.client.aclose)

    async def confirm(self, proposal, key="confirmation-1"):
        return await tickets.confirm(ALICE, proposal["proposal_id"], self.confirmation(proposal, key),
                                     AUTH, self.tracer, client=self.client)

    async def test_lost_response_after_commit_retries_same_write_and_creates_exactly_one(self):
        self.domain.lost_once = True
        proposal = self.draft()
        result = await self.confirm(proposal)
        self.assertEqual(result["proposal"]["state"], "created")
        self.assertEqual(result["attempts"], 2)
        self.assertTrue(result["replayed"])
        self.assertEqual(len(self.domain.operations), 1)
        self.assertEqual(self.domain.calls, 2)
        replay = await self.confirm(proposal)
        self.assertEqual(replay["ticket"]["ticket_id"], result["ticket"]["ticket_id"])
        self.assertEqual(replay["attempts"], 0)
        self.assertEqual(self.domain.calls, 2)
        other_key = await self.confirm(proposal, "new-client-key")
        self.assertEqual(other_key["ticket"]["ticket_id"], result["ticket"]["ticket_id"])
        self.assertEqual(len(self.domain.operations), 1)

    async def test_unknown_outcome_remains_confirmed_then_manual_retry_reconciles(self):
        self.domain.always_lost = True
        proposal = self.draft()
        with self.assertRaises(HTTPException) as caught:
            await self.confirm(proposal)
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(tickets.get(ALICE, proposal["proposal_id"])["state"], "confirmed")
        self.assertEqual(len(self.domain.operations), 1)
        self.http_error(409, tickets.prepare, ALICE, self.dialog, {**CONTENT, "subject": "Новая версия"})
        self.domain.always_lost = False
        result = await self.confirm(proposal)
        self.assertTrue(result["replayed"])
        self.assertEqual(len(self.domain.operations), 1)
        self.assertEqual(result["proposal"]["state"], "created")

    async def test_app_finalization_failure_does_not_duplicate_external_ticket(self):
        proposal = self.draft()
        self.db.fail_finalize = True
        with self.assertRaises(HTTPException):
            await self.confirm(proposal)
        self.assertEqual(len(self.domain.operations), 1)
        self.assertEqual(tickets.get(ALICE, proposal["proposal_id"])["state"], "confirmed")
        self.db.fail_finalize = False
        result = await self.confirm(proposal)
        self.assertTrue(result["replayed"])
        self.assertEqual(result["proposal"]["state"], "created")
        self.assertEqual(len(self.domain.operations), 1)

    async def test_foreign_or_corrupt_tool_result_is_not_committed(self):
        proposal = self.draft()
        self.domain.bad_owner = True
        with self.assertRaises(HTTPException):
            await self.confirm(proposal)
        self.assertEqual(tickets.get(ALICE, proposal["proposal_id"])["state"], "confirmed")
        self.assertIsNone(tickets.get(ALICE, proposal["proposal_id"])["ticket_id"])
        self.domain.bad_owner = False
        self.assertEqual((await self.confirm(proposal))["ticket"]["user_id"], "alice")

    async def test_429_retry_after_longer_than_deadline_stops_without_extra_attempt(self):
        proposal = self.draft()
        self.domain.rate_limited = True
        with self.assertRaises(HTTPException):
            await self.confirm(proposal)
        self.assertEqual(self.domain.calls, 1)
        self.assertEqual(len(self.domain.operations), 0)

    async def test_cancel_after_external_commit_releases_lease_and_retry_recovers(self):
        proposal = self.draft()
        self.domain.block_after_commit = True
        task = asyncio.create_task(self.confirm(proposal))
        await asyncio.wait_for(self.domain.committed.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(self.domain.operations), 1)
        self.domain.block_after_commit = False
        result = await self.confirm(proposal)
        self.assertEqual(result["proposal"]["state"], "created")
        self.assertEqual(len(self.domain.operations), 1)

    async def test_trace_omits_auth_signing_secret_and_confirmation_signature(self):
        proposal = self.draft({**CONTENT, "description": "User text " + AUTH + " " + KEY})
        signature = tickets.core.confirmation_signature(ALICE, tickets.core.write_payload(proposal))
        await self.confirm(proposal)
        spans = self.exporter.get_finished_spans()
        raw = json.dumps([{ "name": span.name, "attributes": dict(span.attributes)} for span in spans], ensure_ascii=False)
        self.assertNotIn(KEY, raw)
        self.assertNotIn(AUTH, raw)
        self.assertNotIn(signature, raw)
        self.assertIn("[REDACTED]", raw)
        self.assertIn("create_ticket", {span.name for span in spans})


if __name__ == "__main__":
    unittest.main(verbosity=2)
