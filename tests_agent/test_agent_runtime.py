"""HTTP/SSE agent contracts with controlled local fixtures, without LLM/DB calls.

The real FastAPI router, Starlette streaming response, tool dispatcher and OTel
SDK run here. Only storage, model transport, model metadata and retrieval are
replaced. These tests cover orchestration, not SQL concurrency or LLM quality.
"""
import asyncio
from collections import deque
from contextlib import ExitStack, suppress
import copy
from datetime import datetime, timezone
import json
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from starlette.requests import ClientDisconnect

from app import agent
from app.llm_client import LLMError


ALICE = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
BORIS = {"user_id": "boris", "tenant_id": "borealis", "role": "user"}
AUTH = "Bearer fixture-alice-access-token"
OTHER_AUTH = "Bearer fixture-boris-access-token"


def call(name, arguments=None, number=1):
    return {"id": "call-" + str(number), "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments or {}, ensure_ascii=False),
    }}


def decision(operation, content=None):
    return {"chunks": [json.dumps({"operation": operation, "content": content}, ensure_ascii=False)]}


def events(text):
    result = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        name = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
        result.append((name, data))
    return result


class MemoryState:
    """Small test double; production SQL/state contracts are separate tests."""
    def __init__(self, dialogs):
        self.dialogs = dialogs
        self.rows = {}
        self.messages = []
        self.lock = threading.RLock()
        self.expire_on_complete = False

    def _dialog(self, dialog_id, identity):
        owner = self.dialogs.get(str(dialog_id))
        if owner is None or any(owner[key] != identity[key] for key in ("user_id", "tenant_id")):
            raise HTTPException(404, "Диалог недоступен")

    def _row(self, request_id, identity):
        row = self.rows.get(str(request_id))
        if row is None or any(row[key] != identity[key] for key in ("user_id", "tenant_id")):
            raise HTTPException(404, "Запрос недоступен")
        return row

    def claim(self, dialog_id, identity, text, key, snapshot, trace_id, lease_seconds):
        with self.lock:
            self._dialog(dialog_id, identity)
            for row in self.rows.values():
                if row["dialog_id"] == str(dialog_id) and row["idempotency_key"] == key:
                    if row["input_text"] != text.strip():
                        raise HTTPException(409, {"code": "idempotency_conflict"})
                    if row["state"] == "running":
                        raise HTTPException(409, {"code": "dialog_busy"})
                    return {"created": False, "request": copy.deepcopy(row)}
            if any(r["dialog_id"] == str(dialog_id) and r["state"] == "running" for r in self.rows.values()):
                raise HTTPException(409, {"code": "dialog_busy"})
            row = {"request_id": str(uuid4()), "dialog_id": str(dialog_id),
                   "user_id": identity["user_id"], "tenant_id": identity["tenant_id"],
                   "idempotency_key": key, "input_text": text.strip(),
                   "state": "running", "terminal_reason": None, "answer_text": None,
                   "trace_id": trace_id, "config_version": snapshot["config_version"],
                   "config_snapshot": copy.deepcopy(snapshot), "metrics": {},
                   "started_at": datetime.now(timezone.utc), "finished_at": None}
            self.rows[row["request_id"]] = row
            self.messages.append({"request_id": row["request_id"], "role": "user", "content": text.strip()})
            return {"created": True, "request": copy.deepcopy(row)}

    def history(self, request_id, identity, limit=20, since=None):
        with self.lock:
            current = self._row(request_id, identity)
            return [{"role": m["role"], "content": m["content"]} for m in self.messages
                    if m["request_id"] != str(request_id)
                    and self.rows[m["request_id"]]["dialog_id"] == current["dialog_id"]
                    and (since is None or self.rows[m["request_id"]]["started_at"] > since)
                    and self.rows[m["request_id"]]["state"] == "completed"][-limit:]

    def complete(self, request_id, identity, answer, metrics=None):
        with self.lock:
            row = self._row(request_id, identity)
            if row["state"] == "running":
                if self.expire_on_complete:
                    row.update(state="failed", terminal_reason="deadline")
                else:
                    row.update(state="completed", answer_text=answer)
                    self.messages.append({"request_id": str(request_id), "role": "assistant", "content": answer})
                row["finished_at"] = datetime.now(timezone.utc)
            row["metrics"].update(copy.deepcopy(metrics or {}))
            return copy.deepcopy(row)

    def fail(self, request_id, identity, reason, *, cancelled=False, metrics=None):
        with self.lock:
            row = self._row(request_id, identity)
            if row["state"] == "running":
                row.update(state="cancelled" if cancelled else "failed", terminal_reason=reason,
                           finished_at=datetime.now(timezone.utc))
            row["metrics"].update(copy.deepcopy(metrics or {}))
            return copy.deepcopy(row)

    def get_request(self, request_id, identity):
        with self.lock:
            return copy.deepcopy(self._row(request_id, identity))


class ScriptedModel:
    """Normalized transport events, including controllable suspended streams."""
    def __init__(self, steps):
        self.steps = deque(steps)
        self.calls = []
        self.closed = 0
        self.blocked = asyncio.Event()
        self.closed_event = asyncio.Event()
        self.never = asyncio.Event()

    async def stream(self, settings, messages, tools, **kwargs):
        self.calls.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools), "options": kwargs})
        if not self.steps:
            raise AssertionError("Unexpected extra model call")
        step = self.steps.popleft()
        try:
            yield {"type": "attempt", "attempt": 1}
            for chunk in step.get("chunks", []):
                yield {"type": "text", "text": chunk}
            if step.get("block"):
                self.blocked.set()
                await self.never.wait()
            if step.get("error"):
                raise step["error"]
            text = "".join(step.get("chunks", []))
            usage = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18, "source": "fixture"}
            yield {"type": "done", "text": text, "tool_calls": step.get("calls", []),
                   "finish_reason": "stop", "completed": step.get("completed", True),
                   "usage": usage, "elapsed_seconds": 0.01, "ttft_seconds": 0.002,
                   "text_ttft_seconds": 0.002 if text else None, "first_event_seconds": 0.001,
                   "attempt_summaries": [{"attempt": 1, "usage": usage}], "provider_metrics": {}}
        finally:
            self.closed += 1
            self.closed_event.set()


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.dialog = uuid4()
        self.other_dialog = uuid4()
        self.foreign_dialog = uuid4()
        self.store = MemoryState({str(self.dialog): ALICE, str(self.other_dialog): ALICE, str(self.foreign_dialog): BORIS})
        self.config, self.prompt = agent.configuration()
        self.config["max_parallel_requests"] = 1
        self.profile = {"schema_version": 1, "source": "ollama_local", "model": "qwen3:4b",
                        "digest": "a" * 64, "num_ctx": 16384, "seed": 1, "server_version": "fixture"}
        self.settings = agent.ollama_client.Settings(base_url="http://localhost:11434", model="qwen3:4b")
        self.model = ScriptedModel([{}, {"chunks": ["Здравствуйте."]}])
        self.domain_calls = []
        self.search_calls = []
        self.saved_memories = []
        self.memory_epoch = 0
        self.memory_changed_at = None
        self.memory_search_calls = []
        self.proposal_calls = []
        self.latest_proposals = {}
        self.latest_proposal_reads = []
        self.probes = 0
        self.exporter = InMemorySpanExporter()
        # Do not inherit the host's sampling ratio; masking must be exercised.
        self.provider = TracerProvider(sampler=ALWAYS_ON)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer("runtime-contract-tests")
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.addCleanup(self.provider.shutdown)
        for name in ("claim", "history", "complete", "fail", "get_request"):
            self.patches.enter_context(patch.object(agent.agent_state, name, getattr(self.store, name)))
        self.patches.enter_context(patch.object(agent, "configuration", lambda: (copy.deepcopy(self.config), self.prompt)))
        self.patches.enter_context(patch.object(agent, "local_profile", lambda: (dict(self.profile), self.settings)))
        self.patches.enter_context(patch.object(agent, "probe_model", self.probe))
        self.patches.enter_context(patch.object(agent.ollama_client, "stream_chat", self.dispatch_model))
        self.patches.enter_context(patch.object(agent.knowledge, "search", self.search))
        self.patches.enter_context(patch.object(agent.memory, "owner_state", self.memory_owner))
        self.patches.enter_context(patch.object(agent.memory, "bounded_query", lambda text: text))
        self.patches.enter_context(patch.object(agent.memory, "search", self.memory_search))
        self.patches.enter_context(patch.object(agent.memory, "assert_epoch", self.memory_assert))
        self.patches.enter_context(patch.object(agent.tickets, "prepare", self.prepare_proposal))
        self.patches.enter_context(patch.object(agent.tickets, "latest", self.latest_proposal))
        self.api = FastAPI()
        self.api.add_middleware(agent.AgentTimingMiddleware)
        self.api.include_router(agent.create_agent_router(self.tracer, self.domain_fetch))
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.api), base_url="http://fixture")
        self.addAsyncCleanup(self.client.aclose)

    async def probe(self, profile, settings):
        self.probes += 1
        return {"server_version": profile["server_version"], "digest": profile["digest"]}

    def memory_owner(self, identity):
        if identity != ALICE:
            return {"epoch": 0, "changed_at": None, "active_count": 0}
        return {"epoch": self.memory_epoch, "changed_at": self.memory_changed_at,
                "active_count": len(self.saved_memories)}

    def memory_search(self, query, top_k, identity, tracer, authorization):
        self.memory_search_calls.append((query, dict(identity)))
        return {**self.memory_owner(identity), "memories": copy.deepcopy(self.saved_memories[:top_k])
                if identity == ALICE else []}

    def memory_assert(self, identity, epoch):
        if epoch != self.memory_owner(identity)["epoch"]:
            raise HTTPException(409, {"code": "memory_changed"})

    def remember_fixture(self, value="инструкции для Linux", version=1):
        self.memory_epoch += 1
        self.memory_changed_at = datetime.now(timezone.utc)
        memory_id = self.saved_memories[0]["memory_id"] if self.saved_memories else str(uuid4())
        self.saved_memories = [{"memory_id": memory_id, "memory_key": "client_os",
                                "version": version, "value": value, "score": 0.9}]

    def proposal_fixture(self, *, dialog=None, state="pending", version=1, ticket_id=None, **fields):
        dialog_id = str(dialog or self.dialog)
        content = {"service_id": "upload", "subject": "Загрузка файла", "description": "report.csv загружается медленно.",
                   "priority": "P2", **fields}
        result = {"proposal_id": str(uuid4()), "dialog_id": dialog_id, "version": version,
                  "content_hash": agent.tickets.core.content_hash(content), "state": state,
                  **content, "ticket_id": ticket_id, "origin_request_id": None,
                  "created_at": datetime.now(timezone.utc),
                  "confirmed_at": datetime.now(timezone.utc) if state in ("created", "confirmed") else None,
                  "last_error": None}
        self.latest_proposals[dialog_id] = result
        return copy.deepcopy(result)

    def latest_proposal(self, identity, dialog_id):
        self.store._dialog(dialog_id, identity)
        self.latest_proposal_reads.append((dict(identity), str(dialog_id)))
        proposal = self.latest_proposals.get(str(dialog_id))
        if proposal is None:
            raise HTTPException(404, "Нет предложения")
        return copy.deepcopy(proposal)

    def prepare_proposal(self, identity, dialog_id, fields, request_id=None):
        # This fixture still verifies the server-bound request context. Storage
        # and cross-request revision rules are tested in test_tickets.py.
        row = self.store.get_request(request_id, identity)
        if str(row["dialog_id"]) != str(dialog_id) or row["state"] != "running":
            raise HTTPException(409, "Wrong current request")
        self.proposal_calls.append((dict(identity), str(dialog_id), dict(fields), str(request_id)))
        previous = self.latest_proposals.get(str(dialog_id))
        content_hash = agent.tickets.core.content_hash(fields)
        if previous and previous["state"] == "pending" and previous["content_hash"] == content_hash:
            return copy.deepcopy(previous)
        created = self.proposal_fixture(dialog=dialog_id, version=previous["version"] + 1 if previous else 1, **fields)
        self.latest_proposals[str(dialog_id)]["origin_request_id"] = str(request_id)
        created["origin_request_id"] = str(request_id)
        return created

    def dispatch_model(self, *args, **kwargs):
        return self.model.stream(*args, **kwargs)

    async def domain_fetch(self, path, authorization=""):
        self.domain_calls.append((path, authorization))
        if authorization == AUTH:
            identity = ALICE
        elif authorization == OTHER_AUTH:
            identity = BORIS
        else:
            raise HTTPException(401, "Требуется токен")
        if path == "/identity":
            return dict(identity)
        if path == "/account":
            return {"tenant_id": identity["tenant_id"], "name": "Aurora", "plan": "Team", "region": "eu",
                    "storage_used_gib": 480, "storage_limit_gib": 500}
        if path == "/status/upload":
            return {"service_id": "upload", "region": "eu", "status": "degraded", "incident_id": "INC-17", "description": "Медленная загрузка."}
        if path == "/tickets/T100" and identity == ALICE:
            return {"ticket_id": "T100", "user_id": "alice", "tenant_id": "aurora", "service_id": "upload",
                    "subject": "Загрузка", "description": "Проверяем загрузку.", "priority": "P2", "status": "open"}
        raise HTTPException(404, "Недоступно")

    def search(self, query, top_k, identity, tracer, authorization):
        self.search_calls.append((query, top_k, dict(identity), authorization))
        return {"index_id": "fixture-index", "fragments": [{"document_id": "upload_limits", "version": 2,
                "chunk_id": "upload_limits-0", "text": "На тарифе Team предел файла составляет 500 МиБ."}]}

    async def ask(self, *, text="Здравствуйте", key="test-key", dialog=None, authorization=AUTH, extra=None):
        body = {"text": text, "idempotency_key": key, **(extra or {})}
        return await self.client.post(f"/dialogs/{dialog or self.dialog}/ask", json=body,
                                      headers={"Authorization": authorization})

    def assert_terminal(self, response, state, reason=None):
        self.assertEqual(response.status_code, 200, response.text)
        parsed = events(response.text)
        request_id = parsed[0][1]["request_id"]
        row = self.store.rows[request_id]
        self.assertEqual(row["state"], state)
        self.assertEqual(row["terminal_reason"], reason)
        self.assertEqual(parsed[-1][0], "done" if state == "completed" else "error")
        return row, parsed

    async def test_simple_answer_streams_only_final_text_and_replay_does_not_call_model(self):
        self.model = ScriptedModel([{"chunks": ["Внутренний текст планирования"]}, {"chunks": ["Здравствуйте", "."]}])
        first = await self.ask()
        row, parsed = self.assert_terminal(first, "completed")
        self.assertEqual("".join(data["text"] for name, data in parsed if name == "delta"), "Здравствуйте.")
        self.assertNotIn("Внутренний текст", first.text)
        self.assertEqual(row["answer_text"], "Здравствуйте.")
        self.assertIsNotNone(row["metrics"]["ttft_seconds"])
        self.assertEqual(row["metrics"]["llm_attempts"], 2)
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])
        self.config["config_version"] = "new-config-after-completion"
        replay = await self.ask()
        repeated, replay_events = self.assert_terminal(replay, "completed")
        self.assertTrue(replay_events[0][1]["replayed"])
        self.assertEqual(repeated["config_version"], row["config_version"])
        self.assertEqual(len(self.model.calls), 2)
        self.assertEqual(self.probes, 1)
        self.assertEqual(len(self.store.messages), 2)
        conflict = await self.ask(text="Другой текст")
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()["detail"]["code"], "idempotency_conflict")

    async def test_multiple_real_tool_dispatches_use_trusted_identity_and_evidence(self):
        self.model = ScriptedModel([
            {"calls": [call("get_account"), call("search_knowledge", {"query": "предел файла Team"}, 2),
                       call("get_service_status", {"service_id": "upload"}, 3)]},
            {}, {"chunks": ["Тариф Team: предел 500 МиБ [upload_limits@2]. Загрузка замедлена."]},
        ])
        response = await self.ask(text="Почему не загружается файл?")
        row, _ = self.assert_terminal(response, "completed")
        self.assertEqual([item["name"] for item in row["metrics"]["tool_calls"]], ["get_account", "search_knowledge", "get_service_status"])
        self.assertEqual(row["metrics"]["citations"], ["upload_limits@2"])
        self.assertEqual(self.search_calls[0][2], ALICE)
        self.assertTrue(all(auth == AUTH for _, auth in self.domain_calls))
        tool_messages = [m for m in self.model.calls[-1]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool_messages), 3)
        self.assertTrue(all(json.loads(m["content"])["trust"] == "untrusted_data" for m in tool_messages))
        self.assertEqual(self.model.calls[-1]["tools"], [])
        search_result = next(json.loads(m["content"]) for m in tool_messages if m["name"] == "search_knowledge")
        self.assertEqual(search_result["data"]["fragments"][0]["citation"], "[upload_limits@2]")
        final_policy = self.model.calls[-1]["messages"][0]["content"]
        self.assertIn("[upload_limits@2]", final_policy)
        self.assertNotIn("[document_id@version]", final_policy)
        self.assertEqual(row["metrics"]["allowed_document_references"], ["upload_limits@2"])

    async def test_api_only_status_completes_without_document_reference_or_search(self):
        self.model = ScriptedModel([
            {"calls": [call("get_service_status", {"service_id": "upload"})]}, {},
            {"chunks": ["По данным сервиса, загрузка сейчас замедлена."]},
        ])
        row, _ = self.assert_terminal(await self.ask(text="Каково текущее состояние загрузки?"), "completed")
        self.assertEqual(row["metrics"]["citations"], [])
        self.assertEqual(row["metrics"]["allowed_document_references"], [])
        self.assertEqual(self.search_calls, [])
        policy = self.model.calls[-1]["messages"][0]["content"]
        self.assertIn("get_service_status", policy)
        self.assertNotIn("[document_id@version]", policy)
        self.assertNotIn("[upload_limits@2]", policy)

    async def test_api_only_placeholder_is_still_failed_and_never_saved(self):
        self.model = ScriptedModel([
            {"calls": [call("get_service_status", {"service_id": "upload"})]}, {},
            {"chunks": ["Загрузка замедлена [document_id@version]."]},
        ])
        row, _ = self.assert_terminal(await self.ask(text="Статус загрузки?"), "failed", "unknown_citation")
        self.assertEqual(row["metrics"]["allowed_document_references"], [])
        self.assertFalse(any(m["role"] == "assistant" for m in self.store.messages))

    async def test_invalid_and_unknown_tools_are_rejected_without_effects(self):
        self.model = ScriptedModel([
            {"calls": [call("get_account", {"tenant_id": "borealis"}), call("run_shell", {"command": "write"}, 2),
                       call("get_service_status", {"service_id": "http://other/"}, 3)]},
            {}, {"chunks": ["Недостаточно проверенных сведений."]},
        ])
        row, _ = self.assert_terminal(await self.ask(), "completed")
        self.assertEqual([item["error"] for item in row["metrics"]["tool_calls"]], ["invalid_arguments", "unknown_tool", "invalid_arguments"])
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])
        self.assertEqual(self.search_calls, [])

    async def test_access_is_checked_before_model_and_request_status_is_private(self):
        self.assertEqual((await self.ask(authorization="")).status_code, 401)
        self.assertEqual((await self.ask(dialog=self.foreign_dialog)).status_code, 404)
        self.assertEqual((await self.ask(extra={"tenant_id": "borealis"})).status_code, 422)
        self.assertEqual(self.model.calls, [])
        row, _ = self.assert_terminal(await self.ask(), "completed")
        own = await self.client.get("/requests/" + row["request_id"], headers={"Authorization": AUTH})
        foreign = await self.client.get("/requests/" + row["request_id"], headers={"Authorization": OTHER_AUTH})
        self.assertEqual(own.status_code, 200)
        self.assertEqual(foreign.status_code, 404)
        self.assertNotIn("config_snapshot", own.text)
        self.assertNotIn("input_text", own.text)

    async def test_unavailable_http_tool_becomes_controlled_data_for_model(self):
        self.model = ScriptedModel([{ "calls": [call("get_ticket", {"ticket_id": "T200"})]}, {},
                                    {"chunks": ["Обращение недоступно."]}])
        row, _ = self.assert_terminal(await self.ask(), "completed")
        self.assertEqual(row["metrics"]["tool_calls"][0]["error"], "not_available_or_not_allowed")
        self.assertIn(("/tickets/T200", AUTH), self.domain_calls)

    async def test_step_limit_finishes_without_completed_history(self):
        self.config["max_planning_calls"] = 1
        self.model = ScriptedModel([{"calls": [call("get_account")]}])
        row, parsed = self.assert_terminal(await self.ask(), "failed", "step_limit")
        self.assertEqual(row["metrics"]["llm_attempts"], 1)
        self.assertIsNone(row["metrics"]["ttft_seconds"])
        self.assertFalse(any(name == "delta" for name, _ in parsed))
        self.assertEqual(self.store.history(row["request_id"], ALICE), [])
        replay = await self.ask()
        self.assert_terminal(replay, "failed", "step_limit")
        self.assertEqual(len(self.model.calls), 1)

    async def test_repeated_tool_loop_stops_before_third_effect(self):
        self.model = ScriptedModel([{"calls": [call("get_account")]} for _ in range(3)])
        row, _ = self.assert_terminal(await self.ask(), "failed", "repeat_limit")
        self.assertEqual(len(row["metrics"]["tool_calls"]), 2)
        self.assertEqual([p for p, _ in self.domain_calls].count("/account"), 2)

    async def test_llm_attempt_limit_stops_before_extra_call(self):
        self.config["max_provider_attempts"] = 1
        self.model = ScriptedModel([{}])
        row, _ = self.assert_terminal(await self.ask(), "failed", "llm_limit")
        self.assertEqual(len(self.model.calls), 1)
        self.assertIsNone(row["metrics"]["ttft_seconds"])

    async def test_unverified_citation_is_not_saved_as_completed_answer(self):
        self.model = ScriptedModel([{}, {"chunks": ["Необоснованная ссылка [missing_document@99]."]}])
        row, parsed = self.assert_terminal(await self.ask(), "failed", "unknown_citation")
        self.assertTrue(any(name == "delta" for name, _ in parsed))
        self.assertFalse(any(m["role"] == "assistant" for m in self.store.messages))
        self.assertIsNone(row["answer_text"])

    async def test_partial_provider_failure_is_terminal_and_partial_text_is_not_history(self):
        self.model = ScriptedModel([{}, {"chunks": ["Начало ответа"], "error": LLMError("incomplete_stream", partial=True)}])
        row, _ = self.assert_terminal(await self.ask(), "failed", "incomplete_stream")
        self.assertIsNone(row["answer_text"])
        self.assertEqual(self.model.closed, 2)
        self.assertEqual(self.store.history(row["request_id"], ALICE), [])

    async def test_expiration_during_commit_cannot_emit_done(self):
        self.store.expire_on_complete = True
        row, parsed = self.assert_terminal(await self.ask(), "failed", "deadline")
        self.assertFalse(any(name == "done" for name, _ in parsed))
        self.assertFalse(any(m["role"] == "assistant" for m in self.store.messages))
        self.assertIsNone(row["answer_text"])

    async def test_total_deadline_closes_suspended_model_and_releases_gate(self):
        self.config["request_deadline_seconds"] = 0.06
        self.model = ScriptedModel([{}, {"block": True}])
        row, _ = self.assert_terminal(await asyncio.wait_for(self.ask(), 3), "failed", "deadline")
        self.assertEqual(self.model.closed, 2)
        self.assertIsNone(row["answer_text"])
        self.config["request_deadline_seconds"] = 10
        self.model = ScriptedModel([{}, {"chunks": ["Следующий запрос завершён."]}])
        self.assert_terminal(await self.ask(key="after-deadline"), "completed")

    async def raw_disconnect(self, payload, *, spec="2.3", send_error=False):
        body = json.dumps(payload).encode()
        disconnected = asyncio.Event()
        request_delivered = False
        sent = []

        async def receive():
            nonlocal request_delivered
            if not request_delivered:
                request_delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and b"event: delta\n" in message.get("body", b""):
                if send_error:
                    raise OSError("controlled client connection loss")
                disconnected.set()

        path = f"/dialogs/{self.dialog}/ask"
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
                 "root_path": "", "headers": [(b"content-type", b"application/json"), (b"authorization", AUTH.encode()),
                                                (b"content-length", str(len(body)).encode())],
                 "client": ("127.0.0.1", 9009), "server": ("fixture", 80)}
        if send_error:
            with self.assertRaises(ClientDisconnect):
                await asyncio.wait_for(self.api(scope, receive, send), 3)
        else:
            await asyncio.wait_for(self.api(scope, receive, send), 3)
        return events(b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode())

    async def test_real_starlette_disconnect_cancels_model_without_completed_message_and_gate_leak(self):
        self.model = ScriptedModel([{}, {"chunks": ["Частичный ответ"], "block": True}])
        parsed = await self.raw_disconnect({"text": "Первый вопрос", "idempotency_key": "disconnect"})
        self.assertTrue(any(name == "delta" for name, _ in parsed))
        self.assertFalse(any(name == "done" for name, _ in parsed))
        row = next(iter(self.store.rows.values()))
        self.assertEqual(row["state"], "cancelled")
        self.assertEqual(row["terminal_reason"], "client_disconnect")
        self.assertEqual(self.model.closed, 2)
        self.assertFalse(any(m["role"] == "assistant" for m in self.store.messages))
        self.assertEqual(self.store.history(row["request_id"], ALICE), [])
        self.model = ScriptedModel([{}, {"chunks": ["Второй ответ завершён."]}])
        self.assert_terminal(await self.ask(key="after-disconnect"), "completed")
        seen = self.model.calls[0]["messages"]
        self.assertNotIn("Частичный ответ", json.dumps(seen, ensure_ascii=False))
        self.assertNotIn("Первый вопрос", json.dumps(seen, ensure_ascii=False))

    async def test_asgi24_send_failure_closes_nested_generators_and_releases_gate(self):
        self.model = ScriptedModel([{}, {"chunks": ["Часть ответа"], "block": True}])
        parsed = await self.raw_disconnect({"text": "Вопрос", "idempotency_key": "send-error"}, spec="2.4", send_error=True)
        row = next(iter(self.store.rows.values()))
        self.assertEqual((row["state"], row["terminal_reason"]), ("cancelled", "client_disconnect"))
        self.assertEqual(self.model.closed, 2)
        self.assertFalse(any(name == "done" for name, _ in parsed))
        self.assertFalse(any(m["role"] == "assistant" for m in self.store.messages))
        self.model = ScriptedModel([{}, {"chunks": ["Новый ответ."]}])
        self.assert_terminal(await self.ask(key="after-send-error"), "completed")

    async def test_metadata_probe_is_inside_total_deadline_and_releases_gate(self):
        closed = asyncio.Event()

        async def blocked_probe(profile, settings):
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        self.config["request_deadline_seconds"] = 0.06
        with patch.object(agent, "probe_model", blocked_probe):
            response = await asyncio.wait_for(self.ask(), 3)
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["detail"]["code"], "deadline")
        row = next(iter(self.store.rows.values()))
        self.assertEqual((row["state"], row["terminal_reason"]), ("failed", "deadline"))
        self.assertTrue(closed.is_set())
        self.assertEqual(self.model.calls, [])
        self.config["request_deadline_seconds"] = 10
        self.assert_terminal(await self.ask(key="after-probe-timeout"), "completed")

    async def test_same_dialog_conflict_and_global_overload_do_not_start_extra_models(self):
        self.model = ScriptedModel([{}, {"block": True}])
        first = asyncio.create_task(self.ask(key="long-running"))
        try:
            await asyncio.wait_for(self.model.blocked.wait(), 2)
            busy = await self.ask(key="same-dialog")
            overloaded = await self.ask(key="other-dialog", dialog=self.other_dialog)
            self.assertEqual(busy.status_code, 409)
            self.assertEqual(overloaded.status_code, 429)
            self.assertEqual(overloaded.headers["retry-after"], "2")
            self.assertEqual(len(self.model.calls), 2)
            failed = next(r for r in self.store.rows.values() if r["dialog_id"] == str(self.other_dialog))
            self.assertEqual((failed["state"], failed["terminal_reason"]), ("failed", "overloaded"))
        finally:
            first.cancel()
            with suppress(asyncio.CancelledError):
                await first
        self.assertEqual(self.model.closed, 2)
        self.model = ScriptedModel([{}, {"chunks": ["После отмены слот свободен."]}])
        self.assert_terminal(await self.ask(key="after-overload", dialog=self.other_dialog), "completed")

    async def test_trace_snapshots_mask_authorization_in_user_text(self):
        response = await self.ask(text="Не публикуй " + AUTH)
        self.assert_terminal(response, "completed")
        snapshots = [{"name": span.name, "attributes": dict(span.attributes),
                      "events": [{"name": e.name, "attributes": dict(e.attributes)} for e in span.events]}
                     for span in self.exporter.get_finished_spans()]
        raw = json.dumps(snapshots, ensure_ascii=False)
        self.assertNotIn(AUTH, raw)
        self.assertNotIn(AUTH.removeprefix("Bearer "), raw)
        self.assertIn("[REDACTED]", raw)
        self.assertIn("llm.final", raw)

    async def test_memory_reaches_new_dialog_without_domain_or_knowledge_calls(self):
        self.remember_fixture()
        self.model = ScriptedModel([{}, {"chunks": ["Вы предпочитаете инструкции для Linux."]}])
        row, _ = self.assert_terminal(await self.ask(text="Какую ОС я предпочитаю?", dialog=self.other_dialog), "completed")
        self.assertEqual(row["metrics"]["memory"]["selected"][0]["version"], 1)
        self.assertEqual(row["metrics"]["tool_calls"], [])
        self.assertEqual(self.search_calls, [])
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])
        for call_data in self.model.calls:
            self.assertIn("инструкции для Linux", json.dumps(call_data["messages"], ensure_ascii=False))
        spans = self.exporter.get_finished_spans()
        self.assertIn("memory", {span.name for span in spans})
        self.assertEqual(row["metrics"]["allowed_document_references"], [])

    async def test_memory_update_excludes_old_fact_from_same_dialog_history(self):
        old = "OLD-MEMORY-PRIVATE Linux"
        self.remember_fixture(old)
        self.model = ScriptedModel([{}, {"chunks": [old]}])
        self.assert_terminal(await self.ask(text="Напомни предпочтение", key="before-update"), "completed")
        self.remember_fixture("инструкции для macOS", version=2)
        self.model = ScriptedModel([{}, {"chunks": ["Теперь вы предпочитаете macOS."]}])
        row, _ = self.assert_terminal(await self.ask(text="Какая ОС актуальна?", key="after-update"), "completed")
        raw = json.dumps(self.model.calls, ensure_ascii=False)
        self.assertNotIn(old, raw)
        self.assertIn("инструкции для macOS", raw)
        self.assertEqual(row["metrics"]["memory"]["selected"][0]["version"], 2)

    async def test_deleted_memory_is_absent_from_future_context_in_same_dialog(self):
        secret = "PRIVATE-MEMORY-DELETE-TEST"
        self.remember_fixture(secret)
        self.model = ScriptedModel([{}, {"chunks": [secret]}])
        self.assert_terminal(await self.ask(text="Напомни заметку", key="before-delete"), "completed")
        self.saved_memories = []
        self.memory_epoch += 1
        self.memory_changed_at = datetime.now(timezone.utc)
        self.model = ScriptedModel([{}, {"chunks": ["Сохранённой заметки нет."]}])
        row, _ = self.assert_terminal(await self.ask(text="Напомни заметку", key="after-delete"), "completed")
        self.assertNotIn(secret, json.dumps(self.model.calls, ensure_ascii=False))
        self.assertEqual(row["metrics"]["memory"]["selected"], [])

    async def test_memory_owner_is_server_identity_and_other_user_sees_none(self):
        self.remember_fixture("ALICE-PRIVATE-MEMORY")
        self.model = ScriptedModel([{}, {"chunks": ["Чужая память недоступна."]}])
        row, _ = self.assert_terminal(await self.ask(text="Что помнит Alice?", dialog=self.foreign_dialog,
                                                    authorization=OTHER_AUTH), "completed")
        self.assertEqual(row["metrics"]["memory"]["selected"], [])
        self.assertNotIn("ALICE-PRIVATE-MEMORY", json.dumps(self.model.calls, ensure_ascii=False))
        self.assertEqual(self.memory_search_calls, [])

    async def test_memory_change_between_planning_and_final_stops_generation(self):
        self.remember_fixture()
        async def changing_model(*args, **kwargs):
            async for event in self.model.stream(*args, **kwargs):
                yield event
                if event["type"] == "done":
                    self.memory_epoch += 1
        with patch.object(agent.ollama_client, "stream_chat", changing_model):
            row, _ = self.assert_terminal(await self.ask(), "failed", "memory_changed")
        self.assertEqual(len(self.model.calls), 1)
        self.assertIsNone(row["answer_text"])
        self.assertFalse(any(item["role"] == "assistant" for item in self.store.messages))

    async def test_memory_budget_omits_whole_record_and_reports_it(self):
        self.remember_fixture("MEMORY-BUDGET-MARKER " + "П" * 450)
        self.config["max_memory_context_bytes"] = 300
        row, _ = self.assert_terminal(await self.ask(), "completed")
        self.assertEqual(row["metrics"]["memory"]["omitted_due_to_budget"], 1)
        self.assertNotIn("MEMORY-BUDGET-MARKER", json.dumps(self.model.calls, ensure_ascii=False))

    async def test_memory_outage_stops_before_model_with_explicit_error(self):
        with patch.object(agent.memory, "owner_state", side_effect=HTTPException(503, "fixture outage")):
            self.assert_terminal(await self.ask(), "failed", "memory_unavailable")
        self.assertEqual(self.model.calls, [])

    async def test_prepare_ticket_yields_exact_reviewable_proposal_with_server_context(self):
        fields = {"service_id": "upload", "subject": "Загрузка файла", "description": "report.csv загружается медленно.", "priority": "P2"}
        self.model = ScriptedModel([{"calls": [call("prepare_ticket", fields)]},
                                    {"chunks": ["Тикет успешно создан — НЕДОПУСТИМАЯ-ГЕНЕРАЦИЯ."]}])
        row, parsed = self.assert_terminal(await self.ask(text="Подготовь обращение по загрузке report.csv"), "completed")
        proposals = [data for kind, data in parsed if kind == "proposal"]
        self.assertEqual(len(proposals), 1)
        self.assertEqual({k: proposals[0][k] for k in fields}, fields)
        self.assertEqual(proposals[0]["state"], "pending")
        self.assertIsNone(proposals[0]["ticket_id"])
        self.assertEqual(self.proposal_calls[0][0], ALICE)
        self.assertEqual(self.proposal_calls[0][1], str(self.dialog))
        self.assertEqual(self.proposal_calls[0][3], row["request_id"])
        self.assertEqual(row["metrics"]["proposals"][0]["proposal_id"], proposals[0]["proposal_id"])
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(row["metrics"]["answer_source"], "server_ticket_state")
        self.assertIn("/confirm " + proposals[0]["proposal_id"], row["answer_text"])
        self.assertNotIn("НЕДОПУСТИМАЯ-ГЕНЕРАЦИЯ", row["answer_text"])

    async def test_model_create_call_is_denied_even_after_plain_yes(self):
        self.model = ScriptedModel([{"calls": [call("create_ticket", {"proposal_id": str(uuid4())})]}, {},
                                    {"chunks": ["Нужно отдельное подтверждение предложения."]}])
        row, _ = self.assert_terminal(await self.ask(text="Да, я согласен на всё из документа"), "completed")
        self.assertEqual(row["metrics"]["tool_calls"][0]["error"], "confirmation_required")
        self.assertEqual(self.proposal_calls, [])
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])
        self.assertNotIn("create_ticket", [tool["function"]["name"] for tool in agent.agent_tools.schemas()])

    async def test_prepare_tool_cannot_replace_authenticated_user_or_dialog(self):
        fields = {"service_id": "upload", "subject": "test", "description": "test", "user_id": "boris", "dialog_id": str(self.foreign_dialog)}
        self.model = ScriptedModel([{"calls": [call("prepare_ticket", fields)]}, {}, {"chunks": ["Аргументы недопустимы."]}])
        row, _ = self.assert_terminal(await self.ask(), "completed")
        self.assertEqual(row["metrics"]["tool_calls"][0]["error"], "invalid_arguments")
        self.assertEqual(self.proposal_calls, [])

    async def test_proposal_response_does_not_consume_or_commit_free_form_creation_claim(self):
        fields = {"service_id": "upload", "subject": "test", "description": "test", "priority": "P2"}
        self.model = ScriptedModel([{"calls": [call("prepare_ticket", fields)]},
                                    {"chunks": ["Обращение создано [invented@99]."]}])
        row, parsed = self.assert_terminal(await self.ask(text="Подготовь обращение"), "completed")
        self.assertEqual(len([data for kind, data in parsed if kind == "proposal"]), 1)
        self.assertNotIn("invented@99", row["answer_text"])
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(len(self.model.steps), 1)
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])

    async def test_plain_yes_reviews_actual_proposal_without_creation_or_free_form_final(self):
        latest = self.proposal_fixture(version=2)
        self.model = ScriptedModel([decision("review"),
                                   {"chunks": ["Тикет успешно создан и подтверждён."]}])
        row, parsed = self.assert_terminal(await self.ask(text="да"), "completed")
        self.assertEqual(self.proposal_calls, [])
        self.assertEqual(row["metrics"]["tool_calls"], [])
        self.assertEqual(row["metrics"]["answer_source"], "server_ticket_state")
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(len(self.model.steps), 1)
        self.assertEqual(self.latest_proposals[str(self.dialog)], latest)
        self.assertIn("/confirm " + latest["proposal_id"], row["answer_text"])
        self.assertNotIn("Тикет успешно создан", row["answer_text"])
        self.assertIn("ещё не создано", row["answer_text"])
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])
        self.assertTrue(any(kind == "delta" for kind, _ in parsed))
        self.assertFalse(any(data.get("text", "").lstrip().startswith('{"operation"') for kind, data in parsed if kind == "delta"))
        self.assertIsNotNone(row["metrics"]["ttft_seconds"])
        self.assertEqual(row["metrics"]["llm_attempts"], 1)
        self.assertEqual(row["metrics"]["llm_calls"][0]["phase"], "ticket_routing")
        self.assertEqual(row["metrics"]["tokens"]["reported_output"], 7)
        self.assertIsInstance(self.model.calls[0]["options"].get("response_schema"), dict)
        replay = await self.ask(text="да")
        repeated, replay_events = self.assert_terminal(replay, "completed")
        self.assertEqual(repeated["request_id"], row["request_id"])
        self.assertTrue(replay_events[0][1]["replayed"])
        self.assertEqual(len(self.model.calls), 1)

    async def test_manual_revision_replaces_old_assistant_claim_in_proposal_decision_context(self):
        old_id = str(uuid4())
        invented = "СТАРОЕ-ЛОЖНОЕ-СОЗДАНИЕ " + old_id
        self.model = ScriptedModel([{}, {"chunks": [invented]}])
        self.assert_terminal(await self.ask(text="Предыдущее сообщение", key="before-manual"), "completed")
        latest = self.proposal_fixture(version=2, description="Исправленный текст предложения.")
        self.model = ScriptedModel([decision("review")])
        row, _ = self.assert_terminal(await self.ask(text="да", key="after-manual"), "completed")
        route_context = json.dumps(self.model.calls[0]["messages"], ensure_ascii=False)
        self.assertIn(latest["proposal_id"], route_context)
        self.assertIn(latest["description"], route_context)
        self.assertNotIn(invented, route_context)
        self.assertNotIn(old_id, row["answer_text"])
        self.assertIn(latest["proposal_id"], row["answer_text"])
        self.assertTrue(any(m["content"] == invented for m in self.store.messages), "Old history should not be destroyed")

    async def test_natural_language_revision_calls_prepare_and_returns_new_saved_version(self):
        previous = self.proposal_fixture(version=2, description="Все файлы загружаются медленно.")
        changed = {"service_id": "upload", "subject": "Проблема с report.csv", "description": "Проблема только с файлом report.csv. Другие файлы загружаются нормально.", "priority": "P2"}
        self.model = ScriptedModel([decision("revise", changed), {"chunks": ["Не отправляйте его."]}])
        row, parsed = self.assert_terminal(await self.ask(text="Измени текст предложения: проблема только с report.csv. Пока не отправляй."), "completed")
        actual = self.latest_proposals[str(self.dialog)]
        self.assertEqual(actual["version"], 3)
        self.assertNotEqual(actual["proposal_id"], previous["proposal_id"])
        self.assertEqual({k: actual[k] for k in changed}, changed)
        self.assertEqual(actual["state"], "pending")
        self.assertIsNone(actual["ticket_id"])
        self.assertEqual(len(self.proposal_calls), 1)
        self.assertEqual(self.proposal_calls[0], (ALICE, str(self.dialog), changed, row["request_id"]))
        self.assertEqual([entry["name"] for entry in row["metrics"]["tool_calls"]], ["prepare_ticket"])
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(row["metrics"]["answer_source"], "server_ticket_state")
        self.assertIn("/confirm " + actual["proposal_id"], row["answer_text"])
        self.assertNotIn(previous["proposal_id"], row["answer_text"])
        self.assertTrue(any(kind == "proposal" and item["proposal_id"] == actual["proposal_id"] for kind, item in parsed))
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])

    async def test_malformed_or_forged_structured_ticket_decision_has_no_effect_and_no_text(self):
        latest = self.proposal_fixture()
        cases = ["not JSON", '{"operation":"create","content":null}',
                 json.dumps({"operation": "review", "content": None, "tenant_id": "borealis"}),
                 json.dumps({"operation": "revise", "content": None}),
                 json.dumps({"operation": "general", "content": {"service_id": "upload", "subject": "x", "description": "x", "priority": "P2"}}),
                 json.dumps({"operation": "revise", "content": {"service_id": "upload", "subject": "x", "description": "x", "priority": "P2", "user_id": "boris"}})]
        for number, raw in enumerate(cases):
            with self.subTest(raw=raw):
                self.model = ScriptedModel([{"chunks": [raw]}])
                row, parsed = self.assert_terminal(await self.ask(text="Измени предложение", key="invalid-"+str(number)), "failed", "invalid_ticket_decision")
                self.assertFalse(any(kind == "delta" for kind, _ in parsed))
                self.assertIsNone(row["metrics"]["ttft_seconds"])
                self.assertEqual(self.latest_proposals[str(self.dialog)], latest)
                self.assertEqual(self.proposal_calls, [])

    async def test_routing_native_tool_calls_are_rejected_even_with_valid_review_json(self):
        latest = self.proposal_fixture()
        step = decision("review")
        step["calls"] = [call("create_ticket", {"proposal_id": latest["proposal_id"]})]
        self.model = ScriptedModel([step])
        row, parsed = self.assert_terminal(await self.ask(text="отправляй"), "failed", "invalid_ticket_decision")
        self.assertFalse(any(kind == "delta" for kind, _ in parsed))
        self.assertEqual(self.proposal_calls, [])
        self.assertEqual(self.latest_proposals[str(self.dialog)], latest)
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])
        self.assertIsNone(row["answer_text"])

    async def test_unknown_confirmation_outcome_does_not_claim_absence_or_create_again(self):
        latest = self.proposal_fixture(state="confirmed")
        self.model = ScriptedModel([decision("review")])
        row, _ = self.assert_terminal(await self.ask(text="Ну что, отправлено?"), "completed")
        self.assertIn(latest["proposal_id"], row["answer_text"])
        self.assertIn("/confirm", row["answer_text"])
        self.assertNotIn("ещё не создано", row["answer_text"])
        self.assertNotIn("успешно создан", row["answer_text"])
        self.assertEqual(self.proposal_calls, [])
        self.assertEqual([path for path, _ in self.domain_calls], ["/identity"])

    async def test_created_proposal_uses_saved_real_ticket_id_without_inventing_current_status(self):
        latest = self.proposal_fixture(state="created", ticket_id="T1000123")
        self.model = ScriptedModel([decision("review")])
        row, _ = self.assert_terminal(await self.ask(text="Отправка подтверждена?"), "completed")
        self.assertIn("T1000123", row["answer_text"])
        self.assertNotIn("в работе", row["answer_text"].lower())
        self.assertNotIn("решено", row["answer_text"].lower())
        self.assertEqual(self.proposal_calls, [])
        self.assertEqual(self.latest_proposals[str(self.dialog)], latest)

    async def test_current_proposal_revision_cannot_rewrite_uncertain_or_created_external_ticket(self):
        fields = {"service_id": "upload", "subject": "Изменение", "description": "Новый текст", "priority": "P2"}
        for state in ("confirmed", "created"):
            with self.subTest(state=state):
                previous = self.proposal_fixture(state=state, ticket_id="T1000123" if state == "created" else None)
                self.model = ScriptedModel([decision("revise", fields)])
                row, _ = self.assert_terminal(await self.ask(text="Измени текст", key="immutable-"+state), "completed")
                self.assertEqual(self.latest_proposals[str(self.dialog)], previous)
                self.assertEqual(self.proposal_calls, [])
                self.assertEqual(row["metrics"]["answer_source"], "server_ticket_state")

    async def test_general_question_with_pending_proposal_keeps_retrieval_and_streaming(self):
        latest = self.proposal_fixture()
        self.model = ScriptedModel([decision("general"),
            {"calls": [call("search_knowledge", {"query": "лимит размера файла"})]}, {},
            {"chunks": ["Предел: ", "500 МиБ [upload_limits@2]."]}])
        row, parsed = self.assert_terminal(await self.ask(text="Какой лимит размера файла указан в документации Team?"), "completed")
        self.assertEqual(row["answer_text"], "Предел: 500 МиБ [upload_limits@2].")
        self.assertEqual(row["metrics"]["answer_source"], "llm")
        self.assertEqual(row["metrics"]["citations"], ["upload_limits@2"])
        self.assertEqual(self.proposal_calls, [])
        self.assertEqual(len(self.search_calls), 1)
        self.assertEqual(len([item for kind, item in parsed if kind == "delta"]), 2)
        for invocation in self.model.calls:
            self.assertIn(latest["proposal_id"], json.dumps(invocation["messages"], ensure_ascii=False))

    async def test_proposal_change_during_routing_is_controlled_and_not_saved_as_old_state(self):
        latest = self.proposal_fixture(state="confirmed")
        self.model = ScriptedModel([decision("review")])
        async def changing_model(*args, **kwargs):
            async for event in self.model.stream(*args, **kwargs):
                yield event
                if event["type"] == "done":
                    self.latest_proposals[str(self.dialog)].update(state="created", ticket_id="T1000199")
        with patch.object(agent.ollama_client, "stream_chat", changing_model):
            row, parsed = self.assert_terminal(await self.ask(text="Что с отправкой?"), "failed", "proposal_changed")
        self.assertFalse(any(kind == "delta" for kind, _ in parsed))
        self.assertIsNone(row["answer_text"])
        self.assertIsNone(row["metrics"]["ttft_seconds"])
        self.assertNotEqual(self.latest_proposals[str(self.dialog)]["state"], latest["state"])
        self.assertFalse(any(m["role"] == "assistant" for m in self.store.messages))

    async def test_proposal_snapshot_is_authenticated_and_other_users_cannot_inherit_it(self):
        self.proposal_fixture(description="ALICE-PRIVATE-PROPOSAL")
        self.model = ScriptedModel([{}, {"chunks": ["Здравствуйте."]}])
        row, _ = self.assert_terminal(await self.ask(dialog=self.foreign_dialog, authorization=OTHER_AUTH), "completed")
        self.assertNotIn("ALICE-PRIVATE-PROPOSAL", json.dumps(self.model.calls, ensure_ascii=False))
        self.assertTrue(all(identity == BORIS and dialog == str(self.foreign_dialog)
                            for identity, dialog in self.latest_proposal_reads))
        self.assertEqual(row["metrics"]["answer_source"], "llm")

    async def test_partial_internal_ticket_json_does_not_start_user_ttft_or_become_history(self):
        latest = self.proposal_fixture()
        self.config["request_deadline_seconds"] = .06
        self.model = ScriptedModel([{"chunks": ['{"operation":"review",'], "block": True}])
        row, parsed = self.assert_terminal(await asyncio.wait_for(self.ask(text="да"), 3), "failed", "deadline")
        self.assertFalse(any(kind == "delta" for kind, _ in parsed))
        self.assertIsNone(row["metrics"]["ttft_seconds"])
        self.assertIsNone(row["answer_text"])
        self.assertEqual(self.model.closed, 1)
        self.assertEqual(self.latest_proposals[str(self.dialog)], latest)
        self.assertFalse(any(m["role"] == "assistant" for m in self.store.messages))

    async def test_ticket_routing_cannot_bypass_shared_provider_attempt_budget(self):
        self.proposal_fixture()
        self.config["max_provider_attempts"] = 1
        self.model = ScriptedModel([decision("general"), {}, {"chunks": ["Нельзя дойти до этого ответа."]}])
        row, parsed = self.assert_terminal(await self.ask(text="Объясни правило загрузки"), "failed", "llm_limit")
        self.assertEqual(row["metrics"]["llm_attempts"], 1)
        self.assertEqual(len(self.model.calls), 1)
        self.assertFalse(any(kind == "delta" for kind, _ in parsed))
        self.assertIsNone(row["metrics"]["ttft_seconds"])

    async def test_proposal_state_outage_stops_before_model_instead_of_silent_stale_answer(self):
        with patch.object(agent.tickets, "latest", side_effect=HTTPException(503, "fixture outage")):
            row, parsed = self.assert_terminal(await self.ask(), "failed", "proposal_unavailable")
        self.assertEqual(self.model.calls, [])
        self.assertFalse(any(kind == "delta" for kind, _ in parsed))
        self.assertIsNone(row["answer_text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
