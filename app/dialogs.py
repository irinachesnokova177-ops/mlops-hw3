"""Шаг 9: постоянные диалоги и пользовательские сообщения.

Таблицы agent_* принадлежат приложению. domain_state остаётся данными
предметного HTTP-сервиса. Этот модуль не вызывает LLM.
"""
from contextlib import asynccontextmanager, contextmanager
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app.database_config import database_name


SCHEMA_SQL = (
    """
    CREATE TABLE IF NOT EXISTS agent_dialogs (
        dialog_id uuid PRIMARY KEY,
        user_id text NOT NULL,
        tenant_id text NOT NULL,
        title text NOT NULL CHECK (length(btrim(title)) BETWEEN 1 AND 200),
        created_at timestamptz NOT NULL DEFAULT clock_timestamp()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS agent_dialogs_owner_idx
        ON agent_dialogs (tenant_id, user_id, created_at DESC, dialog_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_messages (
        message_id uuid PRIMARY KEY,
        dialog_id uuid NOT NULL REFERENCES agent_dialogs(dialog_id),
        sequence bigint GENERATED ALWAYS AS IDENTITY,
        role text NOT NULL CHECK (role IN ('user', 'assistant')),
        content text NOT NULL CHECK (length(btrim(content)) BETWEEN 1 AND 4000),
        created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        UNIQUE (dialog_id, sequence)
    )
    """,
)

DIALOG_COLUMNS = "dialog_id, user_id, tenant_id, title, created_at"
MESSAGE_COLUMNS = (
    "message_id, dialog_id, sequence, role, content AS text, created_at"
)


def connect():
    # PGPASSWORD передаётся контейнеру app через Compose; libpq читает его сам.
    return psycopg.connect(
        host="db",
        user="student",
        dbname=database_name(),
        connect_timeout=3,
        options="-c statement_timeout=5000 -c lock_timeout=2000",
        application_name="nimbus-dialogs",
        row_factory=dict_row,
    )


def initialize():
    with connect() as db:
        for statement in SCHEMA_SQL:
            db.execute(statement)


@asynccontextmanager
async def dialog_lifespan(_):
    # Инициализация при старте приложения, а не при импорте в тестах.
    initialize()
    yield


@contextmanager
def transaction():
    try:
        with connect() as db:
            yield db
    except psycopg.Error:
        # Данные подключения и внутренний текст SQL не отправляем клиенту.
        raise HTTPException(503, "Хранилище диалогов временно недоступно") from None


class DialogCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(default="Новый диалог", min_length=1, max_length=200)


class MessageCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=4000)


def owned_dialog(db, dialog_id, identity, *, lock=False):
    statement = (
        f"SELECT {DIALOG_COLUMNS} FROM agent_dialogs "
        "WHERE dialog_id=%s AND user_id=%s AND tenant_id=%s"
    )
    if lock:
        statement += " FOR UPDATE"
    row = db.execute(
        statement,
        (dialog_id, identity["user_id"], identity["tenant_id"]),
    ).fetchone()
    if row is None:
        # Один ответ для отсутствующего и чужого диалога.
        raise HTTPException(404, "Диалог недоступен")
    return row


def create_dialog_router(tracer, domain_fetch):
    router = APIRouter(prefix="/dialogs", tags=["Диалоги"])

    async def current_identity(authorization: str = Header("")):
        identity = await domain_fetch("/identity", authorization)
        if not isinstance(identity, dict) or not all(
            isinstance(identity.get(key), str) and identity[key]
            for key in ("user_id", "tenant_id", "role")
        ):
            raise HTTPException(503, "Не удалось определить пользователя")
        return identity

    def response(span, result):
        return {
            "trace_id": format(span.get_span_context().trace_id, "032x"),
            "result": result,
        }

    # Синхронные обработчики исполняются FastAPI в пуле потоков.
    # Проверка токена выше остаётся асинхронным обращением к domain.
    @router.post("", status_code=201)
    def create_dialog(
        payload: DialogCreate,
        identity: dict = Depends(current_identity),
    ):
        with tracer.start_as_current_span("dialog.create") as span:
            with transaction() as db:
                row = db.execute(
                    "INSERT INTO agent_dialogs "
                    "(dialog_id, user_id, tenant_id, title) "
                    f"VALUES (%s,%s,%s,%s) RETURNING {DIALOG_COLUMNS}",
                    (
                        uuid4(), identity["user_id"],
                        identity["tenant_id"], payload.title,
                    ),
                ).fetchone()
            return response(span, row)

    @router.get("")
    def list_dialogs(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        identity: dict = Depends(current_identity),
    ):
        with tracer.start_as_current_span("dialog.list") as span:
            with transaction() as db:
                rows = db.execute(
                    f"SELECT {DIALOG_COLUMNS} FROM agent_dialogs "
                    "WHERE user_id=%s AND tenant_id=%s "
                    "ORDER BY created_at DESC, dialog_id DESC LIMIT %s OFFSET %s",
                    (identity["user_id"], identity["tenant_id"], limit, offset),
                ).fetchall()
            return response(span, {"dialogs": rows})

    @router.get("/{dialog_id}")
    def get_dialog(
        dialog_id: UUID,
        identity: dict = Depends(current_identity),
    ):
        with tracer.start_as_current_span("dialog.get") as span:
            with transaction() as db:
                row = owned_dialog(db, dialog_id, identity)
            return response(span, row)

    @router.post("/{dialog_id}/messages", status_code=201)
    def append_message(
        dialog_id: UUID,
        payload: MessageCreate,
        identity: dict = Depends(current_identity),
    ):
        from app.agent_state import ensure_dialog_idle

        with tracer.start_as_current_span("message.append") as span:
            with transaction() as db:
                # Блокировка сериализует записи сообщений в один диалог.
                owned_dialog(db, dialog_id, identity, lock=True)
                ensure_dialog_idle(db, dialog_id)
                row = db.execute(
                    "INSERT INTO agent_messages "
                    "(message_id, dialog_id, role, content) "
                    f"VALUES (%s,%s,'user',%s) RETURNING {MESSAGE_COLUMNS}",
                    (uuid4(), dialog_id, payload.text),
                ).fetchone()
            return response(span, row)

    @router.get("/{dialog_id}/messages")
    def list_messages(
        dialog_id: UUID,
        after: int = Query(default=0, ge=0),
        limit: int = Query(default=200, ge=1, le=500),
        identity: dict = Depends(current_identity),
    ):
        with tracer.start_as_current_span("message.list") as span:
            with transaction() as db:
                owned_dialog(db, dialog_id, identity)
                rows = db.execute(
                    f"SELECT {MESSAGE_COLUMNS} FROM agent_messages "
                    "WHERE dialog_id=%s AND sequence>%s "
                    "ORDER BY sequence LIMIT %s",
                    (dialog_id, after, limit),
                ).fetchall()
            return response(span, {"messages": rows})

    return router
