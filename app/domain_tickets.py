"""External ticket writes: explicit signed confirmation and durable idempotency."""
from contextlib import contextmanager
from typing import Literal
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, Header, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from app import evaluation_faults, store, ticket_core as core


SCHEMA_SQL = (
    """CREATE TABLE IF NOT EXISTS domain_ticket_write_owners (
        tenant_id text NOT NULL, user_id text NOT NULL,
        PRIMARY KEY(tenant_id,user_id)
    )""",
    "CREATE SEQUENCE IF NOT EXISTS domain_ticket_number AS bigint START WITH 1000000",
    """CREATE TABLE IF NOT EXISTS domain_ticket_operations (
        tenant_id text NOT NULL, user_id text NOT NULL,
        proposal_id uuid NOT NULL, proposal_version integer NOT NULL CHECK(proposal_version > 0),
        content_hash text NOT NULL, request_hash text NOT NULL,
        idempotency_key text NOT NULL, ticket_id text NOT NULL UNIQUE,
        created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        PRIMARY KEY(tenant_id,user_id,proposal_id),
        UNIQUE(tenant_id,user_id,idempotency_key)
    )""",
)

GET_OPERATION_SQL = """SELECT * FROM domain_ticket_operations
    WHERE tenant_id=%s AND user_id=%s AND proposal_id=%s"""
INSERT_TICKET_SQL = """INSERT INTO domain_state(kind,id,body) VALUES ('tickets',%s,%s)
    ON CONFLICT(kind,id) DO NOTHING RETURNING body"""
INSERT_OPERATION_SQL = """INSERT INTO domain_ticket_operations
    (tenant_id,user_id,proposal_id,proposal_version,content_hash,request_hash,idempotency_key,ticket_id)
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s)"""


@contextmanager
def transaction():
    try:
        with store.connect() as db:
            db.row_factory = dict_row
            db.execute("SET LOCAL statement_timeout='5000ms'")
            db.execute("SET LOCAL lock_timeout='2000ms'")
            yield db
    except psycopg.Error:
        raise HTTPException(503, {"code": "ticket_storage_unavailable",
            "message": "Хранилище обращений временно недоступно"}) from None


def initialize():
    with transaction() as db:
        for statement in SCHEMA_SQL:
            db.execute(statement)
    evaluation_faults.initialize()


def _owner_lock(db, identity):
    params = (identity["tenant_id"], identity["user_id"])
    db.execute("INSERT INTO domain_ticket_write_owners(tenant_id,user_id) VALUES (%s,%s) ON CONFLICT DO NOTHING", params)
    db.execute("SELECT * FROM domain_ticket_write_owners WHERE tenant_id=%s AND user_id=%s FOR UPDATE", params).fetchone()


def _response(ticket, payload, replayed):
    return {"ticket": ticket, "proposal_id": payload["proposal_id"],
            "proposal_version": payload["proposal_version"], "content_hash": core.content_hash(payload),
            "idempotency_key": payload["idempotency_key"], "replayed": replayed}


def create(identity, payload, signature):
    """A repeat after losing HTTP response returns the previously committed ticket."""
    try:
        owner = core.owner(identity)
        payload = core.normalize_write(payload)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    try:
        authorized = core.verify_confirmation(owner, payload, signature)
    except RuntimeError:
        raise HTTPException(503, {"code": "confirmation_not_configured",
            "message": "Не настроено подтверждение обращений"}) from None
    if not authorized:
        raise HTTPException(403, {"code": "confirmation_required",
            "message": "Нужно отдельное подтверждение конкретного предложения"})
    request_hash = core.request_hash(owner, payload)
    with transaction() as db:
        _owner_lock(db, owner)
        previous = db.execute(GET_OPERATION_SQL,
            (owner["tenant_id"], owner["user_id"], UUID(payload["proposal_id"]))).fetchone()
        if previous:
            if previous["request_hash"] != request_hash:
                raise HTTPException(409, {"code": "idempotency_conflict",
                    "message": "Этот ключ создания уже связан с другим содержимым"})
            stored = db.execute("SELECT body FROM domain_state WHERE kind='tickets' AND id=%s",
                                (previous["ticket_id"],)).fetchone()
            if stored is None:
                raise HTTPException(503, {"code": "ticket_result_missing",
                    "message": "Не удалось прочитать сохранённый результат создания"})
            return _response(stored["body"], payload, True)

        ticket = None
        # A supplied seed corpus may already use a generated-range identifier.
        # Conflicts consume another sequence value, but never overwrite a ticket.
        for _ in range(8):
            number = db.execute("SELECT nextval('domain_ticket_number') AS number").fetchone()["number"]
            candidate = {**core.normalize_content(payload), **owner, "ticket_id": "T" + str(number), "status": "open"}
            inserted = db.execute(INSERT_TICKET_SQL, (candidate["ticket_id"], Jsonb(candidate))).fetchone()
            if inserted:
                ticket = inserted["body"]
                break
        if ticket is None:
            raise HTTPException(503, {"code": "ticket_id_exhausted",
                "message": "Не удалось выделить идентификатор обращения"})
        db.execute(INSERT_OPERATION_SQL, (owner["tenant_id"], owner["user_id"], UUID(payload["proposal_id"]),
            payload["proposal_version"], core.content_hash(payload), request_hash,
            payload["idempotency_key"], ticket["ticket_id"]))
        return _response(ticket, payload, False)


class CreateTicket(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    proposal_id: UUID
    proposal_version: int = Field(ge=1, le=2147483647, strict=True)
    service_id: Literal["auth", "upload", "search"]
    subject: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=1, max_length=3000)
    priority: Literal["P1", "P2", "P3"] = "P2"
    idempotency_key: str = Field(min_length=1, max_length=100)


def create_domain_ticket_router(current_user):
    router = APIRouter(tags=["Создание обращений"])

    @router.post("/tickets")
    def create_ticket(payload: CreateTicket, user=Depends(current_user),
                      confirmation: str = Header("", alias="X-Nimbus-Confirmation")):
        result = create(user, payload.model_dump(mode="json"), confirmation)
        evaluation_faults.after_ticket_commit(result)
        return result

    return router
