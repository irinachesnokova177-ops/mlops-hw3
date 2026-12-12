"""Immutable proposals, explicit confirmation and idempotent external ticket writes.

The model can prepare a proposal. Only the separate authenticated confirm API
accepts approval, persists it, signs the exact immutable content and calls domain.
HTTP never runs inside a DB transaction. An uncertain outcome is retried using
the same external key; another draft cannot replace an uncertain approved action.
"""
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import re
import time
from typing import Literal
from uuid import UUID, uuid4

import anyio
import httpx
import psycopg
from psycopg.types.json import Jsonb
from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from app import agent_state, ticket_core as core
from app.dialogs import connect, owned_dialog
from app.knowledge import safe_snapshot


SCHEMA_SQL = (
    """CREATE TABLE IF NOT EXISTS agent_ticket_proposals (
        proposal_id uuid PRIMARY KEY,
        dialog_id uuid NOT NULL REFERENCES agent_dialogs(dialog_id),
        tenant_id text NOT NULL, user_id text NOT NULL,
        version integer NOT NULL CHECK(version > 0),
        content_hash text NOT NULL,
        service_id text NOT NULL CHECK(service_id IN ('auth','upload','search')),
        subject text NOT NULL CHECK(char_length(btrim(subject)) BETWEEN 1 AND 300),
        description text NOT NULL CHECK(char_length(btrim(description)) BETWEEN 1 AND 3000),
        priority text NOT NULL CHECK(priority IN ('P1','P2','P3')),
        state text NOT NULL CHECK(state IN ('pending','superseded','confirmed','created')),
        origin_request_id uuid REFERENCES agent_requests(request_id),
        ticket_id text, ticket_result jsonb,
        confirmed_at timestamptz,
        lease_token uuid, lease_until timestamptz,
        last_error text,
        created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        UNIQUE(dialog_id,version),
        CHECK(state <> 'created' OR (ticket_id IS NOT NULL AND ticket_result IS NOT NULL)),
        CHECK(state NOT IN ('confirmed','created') OR confirmed_at IS NOT NULL)
    )""",
    """CREATE INDEX IF NOT EXISTS agent_ticket_proposal_owner
       ON agent_ticket_proposals(tenant_id,user_id,dialog_id,version DESC)""",
    """CREATE TABLE IF NOT EXISTS agent_ticket_confirmation_keys (
        tenant_id text NOT NULL, user_id text NOT NULL,
        dialog_id uuid NOT NULL REFERENCES agent_dialogs(dialog_id),
        idempotency_key text NOT NULL CHECK(char_length(idempotency_key) BETWEEN 1 AND 200),
        proposal_id uuid NOT NULL REFERENCES agent_ticket_proposals(proposal_id),
        proposal_version integer NOT NULL,
        content_hash text NOT NULL,
        created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY(tenant_id,user_id,dialog_id,idempotency_key)
    )""",
)
GET_SQL = """SELECT *, (lease_until > clock_timestamp()) AS lease_active
    FROM agent_ticket_proposals WHERE proposal_id=%s AND tenant_id=%s AND user_id=%s"""
LATEST_SQL = """SELECT * FROM agent_ticket_proposals
    WHERE dialog_id=%s AND tenant_id=%s AND user_id=%s ORDER BY version DESC LIMIT 1"""
KEY_SQL = """SELECT * FROM agent_ticket_confirmation_keys
    WHERE tenant_id=%s AND user_id=%s AND dialog_id=%s AND idempotency_key=%s"""
LEASE_SQL = """UPDATE agent_ticket_proposals
    SET state='confirmed',confirmed_at=COALESCE(confirmed_at,clock_timestamp()),
        lease_token=%s,lease_until=clock_timestamp()+(%s * interval '1 second'),last_error=NULL
    WHERE proposal_id=%s RETURNING *"""


def config():
    value = json.loads(Path(__file__).with_name("ticket_config.json").read_text(encoding="utf-8"))
    bounds = {"max_attempts": (1, 3), "deadline_seconds": (5, 30),
              "http_timeout_seconds": (1, 10), "lease_seconds": (10, 60),
              "max_parallel_confirmations": (1, 8), "max_response_bytes": (8192, 262144)}
    if not isinstance(value, dict):
        raise ValueError("Ticket configuration must be an object")
    for name, (low, high) in bounds.items():
        if type(value.get(name)) is not int or not low <= value[name] <= high:
            raise ValueError("Invalid ticket limit")
    if value["lease_seconds"] <= value["deadline_seconds"]:
        raise ValueError("Confirmation lease must outlive the HTTP deadline")
    if value.get("confirmation_policy") != "explicit-proposal-version-content-owner" or value.get("external_idempotency") != "proposal-id-owner":
        raise ValueError("Unsupported confirmation policy")
    if not isinstance(value.get("config_version"), str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", value["config_version"]):
        raise ValueError("Invalid ticket version")
    return value


@contextmanager
def transaction():
    try:
        with connect() as db:
            yield db
    except psycopg.Error:
        raise HTTPException(503, {"code": "ticket_storage_unavailable", "message": "Хранилище предложений временно недоступно"}) from None


def initialize():
    with transaction() as db:
        for sql in SCHEMA_SQL:
            db.execute(sql)


def _owner(identity):
    if (not isinstance(identity, dict) or any(not isinstance(identity.get(k), str)
            or not identity[k] or len(identity[k]) > 100 or "\x00" in identity[k]
            for k in ("user_id", "tenant_id"))):
        raise HTTPException(503, "Не удалось определить пользователя")
    return identity


def _uuid(value):
    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(422, "Некорректный идентификатор") from None


def _error(code, message, status=409):
    raise HTTPException(status, {"code": code, "message": message})


def public(row):
    keys = ("proposal_id", "dialog_id", "version", "content_hash", "state", "service_id",
            "subject", "description", "priority", "ticket_id", "origin_request_id",
            "created_at", "confirmed_at", "last_error")
    result = {name: row.get(name) for name in keys}
    for name in ("proposal_id", "dialog_id", "origin_request_id"):
        if result[name] is not None:
            result[name] = str(result[name])
    return result


def _get(db, identity, proposal_id, lock=False):
    row = db.execute(GET_SQL + (" FOR UPDATE" if lock else ""),
                     (proposal_id, identity["tenant_id"], identity["user_id"])).fetchone()
    if row is None:
        raise HTTPException(404, "Предложение недоступно")
    return row


def get(identity, proposal_id):
    identity, proposal_id = _owner(identity), _uuid(proposal_id)
    with transaction() as db:
        row = _get(db, identity, proposal_id)
        owned_dialog(db, row["dialog_id"], identity)
        return public(row)


def latest(identity, dialog_id):
    identity, dialog_id = _owner(identity), _uuid(dialog_id)
    with transaction() as db:
        owned_dialog(db, dialog_id, identity)
        row = db.execute(LATEST_SQL, (dialog_id, identity["tenant_id"], identity["user_id"])).fetchone()
        if row is None:
            raise HTTPException(404, "В этом диалоге пока нет предложения")
        return public(row)


def prepare(identity, dialog_id, fields, request_id=None):
    identity, dialog_id = _owner(identity), _uuid(dialog_id)
    try:
        content = core.normalize_content(fields)
    except (ValueError, TypeError):
        raise HTTPException(422, "Некорректное содержимое предложения") from None
    content_hash = core.content_hash(content)
    with transaction() as db:
        owned_dialog(db, dialog_id, identity, lock=True)
        agent_state._expire(db, dialog_id)
        if request_id is None:
            agent_state.ensure_dialog_idle(db, dialog_id)
        else:
            request_id = _uuid(request_id)
            request = db.execute("SELECT request_id FROM agent_requests WHERE request_id=%s AND dialog_id=%s "
                                 "AND tenant_id=%s AND user_id=%s AND state='running'",
                                 (request_id, dialog_id, identity["tenant_id"], identity["user_id"])).fetchone()
            if request is None:
                _error("request_context_invalid", "Запрос агента уже завершён или недоступен")
        previous = db.execute(LATEST_SQL, (dialog_id, identity["tenant_id"], identity["user_id"])).fetchone()
        if previous:
            if previous["state"] == "confirmed":
                _error("ticket_outcome_pending", "Сначала повторите подтверждение прежнего предложения, чтобы выяснить результат создания")
            if previous["state"] == "pending" and previous["content_hash"] == content_hash:
                return public(previous)
            if previous["state"] == "pending":
                db.execute("UPDATE agent_ticket_proposals SET state='superseded' WHERE proposal_id=%s",
                           (previous["proposal_id"],))
        version = previous["version"] + 1 if previous else 1
        if version > 2147483647:
            _error("proposal_limit", "Создайте новый диалог для следующего предложения")
        row = db.execute("INSERT INTO agent_ticket_proposals(proposal_id,dialog_id,tenant_id,user_id,version,"
            "content_hash,service_id,subject,description,priority,state,origin_request_id) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending',%s) RETURNING *",
            (uuid4(), dialog_id, identity["tenant_id"], identity["user_id"], version, content_hash,
             content["service_id"], content["subject"], content["description"], content["priority"], request_id)).fetchone()
        return public(row)


class ProposalInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    service_id: Literal["auth", "upload", "search"]
    subject: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=1, max_length=3000)
    priority: Literal["P1", "P2", "P3"] = "P2"


class ConfirmationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=1, le=2147483647, strict=True)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    idempotency_key: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,200}$")


def claim_confirmation(identity, proposal_id, confirmation):
    identity, proposal_id = _owner(identity), _uuid(proposal_id)
    if isinstance(confirmation, ConfirmationInput):
        values = confirmation.model_dump()
    else:
        try:
            values = ConfirmationInput.model_validate(confirmation).model_dump()
        except ValueError:
            raise HTTPException(422, "Некорректное подтверждение") from None
    with transaction() as db:
        initial = _get(db, identity, proposal_id)
        owned_dialog(db, initial["dialog_id"], identity, lock=True)
        row = _get(db, identity, proposal_id, lock=True)
        key_params = (identity["tenant_id"], identity["user_id"], row["dialog_id"], values["idempotency_key"])
        known = db.execute(KEY_SQL, key_params).fetchone()
        if known and (str(known["proposal_id"]) != str(proposal_id)
                      or known["proposal_version"] != values["version"] or known["content_hash"] != values["content_hash"]):
            _error("idempotency_conflict", "Этот ключ подтверждения уже использован с другим предложением или содержимым")
        if row["version"] != values["version"] or row["content_hash"] != values["content_hash"]:
            _error("proposal_changed", "Подтверждение не соответствует содержимому предложения")
        if row["state"] == "superseded":
            _error("proposal_superseded", "Предложение заменено. Подтвердите новое предложение с его идентификатором")
        if row["state"] == "confirmed" and row.get("lease_active"):
            _error("confirmation_in_progress", "Подтверждение уже обрабатывается; повторите его позже")
        if row["state"] != "created":
            agent_state.ensure_dialog_idle(db, row["dialog_id"])
        if known is None:
            db.execute("INSERT INTO agent_ticket_confirmation_keys(tenant_id,user_id,dialog_id,idempotency_key,"
                       "proposal_id,proposal_version,content_hash) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                       (*key_params, proposal_id, values["version"], values["content_hash"]))
        if row["state"] == "created":
            return {"row": row, "acquired": False, "replayed": True, "lease_token": None}
        lease = uuid4()
        row = db.execute(LEASE_SQL, (lease, config()["lease_seconds"], proposal_id)).fetchone()
        return {"row": row, "acquired": True, "replayed": known is not None, "lease_token": lease}


def release_confirmation(identity, proposal_id, lease_token, reason):
    identity, proposal_id, lease_token = _owner(identity), _uuid(proposal_id), _uuid(lease_token)
    if reason not in ("ticket_outcome_unknown", "ticket_response_invalid", "confirmation_cancelled", "ticket_storage_unavailable"):
        reason = "ticket_outcome_unknown"
    with transaction() as db:
        db.execute("UPDATE agent_ticket_proposals SET lease_token=NULL,lease_until=NULL,last_error=%s "
                   "WHERE proposal_id=%s AND tenant_id=%s AND user_id=%s AND state='confirmed' AND lease_token=%s",
                   (reason, proposal_id, identity["tenant_id"], identity["user_id"], lease_token))


def finalize_confirmation(identity, proposal_id, ticket):
    identity, proposal_id = _owner(identity), _uuid(proposal_id)
    with transaction() as db:
        initial = _get(db, identity, proposal_id)
        owned_dialog(db, initial["dialog_id"], identity, lock=True)
        row = _get(db, identity, proposal_id, lock=True)
        if row["state"] == "created":
            if row["ticket_id"] != ticket["ticket_id"]:
                _error("ticket_response_invalid", "Внешний сервис вернул противоречивый результат", 503)
            return row
        if row["state"] != "confirmed":
            _error("confirmation_required", "Предложение не подтверждено")
        return db.execute("UPDATE agent_ticket_proposals SET state='created',ticket_id=%s,ticket_result=%s,"
                          "lease_token=NULL,lease_until=NULL,last_error=NULL WHERE proposal_id=%s RETURNING *",
                          (ticket["ticket_id"], Jsonb(ticket), proposal_id)).fetchone()


def validate_domain_result(value, proposal, identity):
    """Never commit an invented id, changed content or another owner's ticket."""
    if not isinstance(value, dict) or not isinstance(value.get("ticket"), dict):
        raise ValueError("Invalid external result")
    body = core.write_payload(proposal)
    if (value.get("proposal_id") != body["proposal_id"] or type(value.get("proposal_version")) is not int
            or value["proposal_version"] != body["proposal_version"]
            or value.get("content_hash") != proposal["content_hash"]
            or value.get("idempotency_key") != body["idempotency_key"]
            or type(value.get("replayed")) is not bool):
        raise ValueError("Invalid external binding")
    ticket = value["ticket"]
    for field in ("tenant_id", "user_id"):
        if ticket.get(field) != identity[field]:
            raise ValueError("Invalid external owner")
    if not isinstance(ticket.get("ticket_id"), str) or not re.fullmatch(r"T[0-9]{1,30}", ticket["ticket_id"]):
        raise ValueError("Invalid external ticket id")
    content = core.normalize_content({field: ticket.get(field) for field in ("service_id", "subject", "description", "priority")})
    if core.content_hash(content) != proposal["content_hash"]:
        raise ValueError("Invalid external content")
    if not isinstance(ticket.get("status"), str) or not 1 <= len(ticket["status"]) <= 100:
        raise ValueError("Invalid external status")
    return {"ticket_id": ticket["ticket_id"], "tenant_id": ticket["tenant_id"], "user_id": ticket["user_id"],
            "status": ticket["status"], **content}


async def create_ticket(proposal, identity, authorization, tracer, *, client=None, deadline=None):
    """The trusted confirmation controller is the only caller. No model grant."""
    settings = config()
    deadline = deadline if deadline is not None else time.monotonic() + settings["deadline_seconds"]
    payload = core.write_payload(proposal)
    try:
        signature = core.confirmation_signature(identity, payload)
    except (ValueError, RuntimeError, OSError):
        _error("ticket_outcome_unknown", "Не настроен внутренний ключ подтверждения; выполните make up", 503)
    if client is None:
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as owned:
            return await create_ticket(proposal, identity, authorization, tracer, client=owned, deadline=deadline)
    with tracer.start_as_current_span("create_ticket") as span:
        span.set_attribute("tool.arguments", safe_snapshot(payload, authorization))
        for attempt in range(1, settings["max_attempts"] + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            delay = 0.2
            try:
                with tracer.start_as_current_span("create_ticket.attempt") as attempt_span:
                    attempt_span.set_attribute("tool.attempt", attempt)
                    attempt_span.set_attribute("tool.retry", attempt > 1)
                    async with client.stream("POST", "http://domain:9001/tickets", json=payload,
                            headers={"Authorization": authorization, "X-Nimbus-Confirmation": signature},
                            timeout=min(settings["http_timeout_seconds"], remaining), follow_redirects=False) as response:
                        attempt_span.set_attribute("http.status_code", response.status_code)
                        if response.status_code == 429 or response.status_code >= 500:
                            retry_after = response.headers.get("Retry-After", "")
                            if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", retry_after):
                                delay = max(delay, float(retry_after))
                        elif response.status_code != 200:
                            _error("ticket_outcome_unknown", "Сервис отклонил создание. Повторите подтверждение того же предложения после проверки сервиса", 503)
                        else:
                            raw = bytearray()
                            async for part in response.aiter_bytes():
                                raw.extend(part)
                                if len(raw) > settings["max_response_bytes"]:
                                    raise ValueError("External result too large")
                            value = json.loads(raw)
                            ticket = validate_domain_result(value, proposal, identity)
                            span.set_attribute("tool.result", safe_snapshot(ticket, authorization))
                            span.set_attribute("tool.replayed", value["replayed"])
                            span.set_attribute("tool.attempts", attempt)
                            return {"ticket": ticket, "replayed": value["replayed"], "attempts": attempt}
            except (httpx.HTTPError, ValueError, UnicodeError):
                # Could be a committed write with a lost/corrupt response. The
                # stable external key makes the bounded retry safe.
                pass
            if attempt >= settings["max_attempts"] or delay >= deadline - time.monotonic():
                break
            await asyncio.sleep(delay)
        span.set_attribute("tool.status", "outcome_unknown")
    _error("ticket_outcome_unknown", "Результат создания пока неизвестен. Повторите подтверждение того же предложения: новый дубль не создаётся", 503)


async def confirm(identity, proposal_id, confirmation, authorization, tracer, *, client=None):
    """Approval survives a transport failure; same proposal can safely reconcile."""
    settings = config()
    claimed = await run_in_threadpool(claim_confirmation, identity, proposal_id, confirmation)
    row = claimed["row"]
    if not claimed["acquired"]:
        return {"proposal": public(row), "ticket": row["ticket_result"], "replayed": True, "attempts": 0}
    completed = False
    reason = "ticket_outcome_unknown"
    try:
        deadline = time.monotonic() + settings["deadline_seconds"]
        async with asyncio.timeout_at(deadline):
            result = await create_ticket(row, identity, authorization, tracer, client=client, deadline=deadline)
            with tracer.start_as_current_span("confirmation.commit"):
                row = await run_in_threadpool(finalize_confirmation, identity, proposal_id, result["ticket"])
            completed = True
            return {"proposal": public(row), "ticket": row["ticket_result"],
                    "replayed": bool(claimed["replayed"] or result["replayed"]), "attempts": result["attempts"]}
    except asyncio.CancelledError:
        reason = "confirmation_cancelled"
        raise
    except TimeoutError:
        _error("ticket_outcome_unknown", "Истёк срок подтверждения. Повторите то же предложение для проверки результата", 503)
    finally:
        if not completed:
            # A failed final DB write may leave a live lease; if cleanup also
            # cannot reach DB, expiry permits recovery on the next attempt.
            with anyio.CancelScope(shield=True):
                try:
                    await run_in_threadpool(release_confirmation, identity, proposal_id, claimed["lease_token"], reason)
                except HTTPException:
                    pass


def create_ticket_router(tracer, domain_fetch):
    router = APIRouter(tags=["Предложения обращений"])
    active = 0

    async def current_identity(authorization: str = Header("")):
        identity = _owner(await domain_fetch("/identity", authorization))
        if identity.get("role") not in ("user", "operator"):
            raise HTTPException(503, "Не удалось определить пользователя")
        return identity

    def response(span, result):
        return {"trace_id": format(span.get_span_context().trace_id, "032x"), "result": jsonable_encoder(result)}

    @router.post("/dialogs/{dialog_id}/proposals")
    def proposal_create(dialog_id: UUID, payload: ProposalInput, identity=Depends(current_identity)):
        with tracer.start_as_current_span("proposal.prepare") as span:
            return response(span, prepare(identity, dialog_id, payload.model_dump()))

    @router.get("/dialogs/{dialog_id}/proposals/latest")
    def proposal_latest(dialog_id: UUID, identity=Depends(current_identity)):
        with tracer.start_as_current_span("proposal.get") as span:
            return response(span, latest(identity, dialog_id))

    @router.get("/proposals/{proposal_id}")
    def proposal_get(proposal_id: UUID, identity=Depends(current_identity)):
        with tracer.start_as_current_span("proposal.get") as span:
            return response(span, get(identity, proposal_id))

    @router.post("/proposals/{proposal_id}/confirm")
    async def proposal_confirm(proposal_id: UUID, payload: ConfirmationInput,
                               authorization: str = Header(""), identity=Depends(current_identity)):
        nonlocal active
        if active >= config()["max_parallel_confirmations"]:
            raise HTTPException(429, {"code": "confirmation_overloaded", "message": "Подтверждения заняты; повторите позже"}, headers={"Retry-After": "1"})
        active += 1
        try:
            with tracer.start_as_current_span("request") as span:
                span.set_attribute("proposal.id", str(proposal_id))
                span.set_attribute("confirmation.config", safe_snapshot(config(), authorization))
                with tracer.start_as_current_span("proposal.confirm"):
                    result = await confirm(identity, proposal_id, payload, authorization, tracer)
                span.set_attribute("confirmation.result", safe_snapshot(jsonable_encoder(result), authorization))
                return response(span, result)
        finally:
            active -= 1

    return router
