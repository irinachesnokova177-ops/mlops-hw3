"""Короткие транзакции состояния агента; HTTP/LLM выполняются вне соединений БД."""
import hashlib
import json
import re
from datetime import datetime
from uuid import UUID, uuid4

from fastapi import HTTPException
from psycopg.types.json import Jsonb

from app.dialogs import connect, owned_dialog, transaction


SCHEMA_SQL = (
    """CREATE TABLE IF NOT EXISTS agent_requests (
        request_id uuid PRIMARY KEY,
        dialog_id uuid NOT NULL REFERENCES agent_dialogs(dialog_id),
        user_id text NOT NULL,
        tenant_id text NOT NULL,
        idempotency_key text NOT NULL CHECK (char_length(idempotency_key) BETWEEN 1 AND 200),
        input_hash text NOT NULL,
        input_text text NOT NULL CHECK (char_length(input_text) BETWEEN 1 AND 4000),
        state text NOT NULL CHECK (state IN ('running', 'completed', 'cancelled', 'failed')),
        terminal_reason text,
        config_version text NOT NULL,
        config_snapshot jsonb NOT NULL,
        trace_id text NOT NULL,
        user_message_id uuid REFERENCES agent_messages(message_id),
        assistant_message_id uuid REFERENCES agent_messages(message_id),
        answer_text text CHECK (answer_text IS NULL OR char_length(answer_text) BETWEEN 1 AND 4000),
        metrics jsonb NOT NULL DEFAULT '{}'::jsonb,
        started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        deadline_at timestamptz NOT NULL,
        finished_at timestamptz,
        UNIQUE (tenant_id, user_id, dialog_id, idempotency_key),
        CHECK ((state = 'running' AND finished_at IS NULL)
            OR (state <> 'running' AND finished_at IS NOT NULL)),
        CHECK (state <> 'completed' OR (answer_text IS NOT NULL AND assistant_message_id IS NOT NULL))
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS agent_one_running_request
        ON agent_requests(dialog_id) WHERE state = 'running'""",
    """CREATE INDEX IF NOT EXISTS agent_request_owner
        ON agent_requests(tenant_id, user_id, dialog_id, started_at DESC)""",
    """ALTER TABLE agent_messages ADD COLUMN IF NOT EXISTS request_id uuid
        REFERENCES agent_requests(request_id)""",
    """CREATE INDEX IF NOT EXISTS agent_message_request
        ON agent_messages(request_id, sequence) WHERE request_id IS NOT NULL""",
)

EXPIRE_SQL = """
    UPDATE agent_requests
    SET state='failed', terminal_reason='deadline', finished_at=clock_timestamp()
    WHERE state='running' AND deadline_at <= clock_timestamp()
"""

HISTORY_SQL = """
    SELECT role, content FROM (
        SELECT m.role, m.content, m.sequence
        FROM agent_messages AS m
        JOIN agent_requests AS current_request ON current_request.dialog_id=m.dialog_id
        JOIN agent_messages AS current_message ON current_message.message_id=current_request.user_message_id
        LEFT JOIN agent_requests AS previous_request ON previous_request.request_id=m.request_id
        WHERE current_request.request_id=%s AND current_request.user_id=%s AND current_request.tenant_id=%s
          AND m.sequence < current_message.sequence
          AND (%s::timestamptz IS NULL OR
               (m.created_at > %s AND (previous_request.request_id IS NULL OR previous_request.started_at > %s)))
          AND (m.request_id IS NULL OR
               (previous_request.state='completed' AND previous_request.dialog_id=m.dialog_id))
        ORDER BY m.sequence DESC LIMIT %s
    ) AS recent ORDER BY sequence
"""


def initialize():
    with connect() as db:
        for statement in SCHEMA_SQL:
            db.execute(statement)
        _expire(db)


def _uuid(value, label):
    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(422, "Некорректный " + label) from None


def _identity(identity):
    if not isinstance(identity, dict) or not all(
        isinstance(identity.get(key), str) and identity[key]
        for key in ("user_id", "tenant_id")
    ):
        raise HTTPException(503, "Не удалось определить пользователя")
    return identity


def _json_copy(value, label):
    if not isinstance(value, dict):
        raise ValueError(label + " должен быть объектом")
    # Бюджеты max_tokens допустимы; значения ключей доступа в снимок не входят.
    forbidden = {"api_key", "llm_api_key", "password", "pgpassword", "authorization", "access_token", "refresh_token"}
    def inspect(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str) or key.lower() in forbidden or key.lower().startswith("token_"):
                    raise ValueError("Секреты недопустимы в " + label)
                inspect(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                inspect(child)
    inspect(value)
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > 65536:
        raise ValueError(label + " превышает допустимый размер")
    return json.loads(encoded)


def _expire(db, dialog_id=None):
    if dialog_id is None:
        rows = db.execute(EXPIRE_SQL + " RETURNING request_id").fetchall()
    else:
        rows = db.execute(EXPIRE_SQL + " AND dialog_id=%s RETURNING request_id", (dialog_id,)).fetchall()
    return len(rows)


def expire_stale():
    """Восстановление истёкших запросов при старте; только короткая транзакция."""
    with transaction() as db:
        return _expire(db)


def _request(db, request_id, identity, *, lock=False):
    query = "SELECT * FROM agent_requests WHERE request_id=%s AND user_id=%s AND tenant_id=%s"
    if lock:
        query += " FOR UPDATE"
    row = db.execute(query, (request_id, identity["user_id"], identity["tenant_id"])).fetchone()
    if row is None:
        raise HTTPException(404, "Запрос недоступен")
    return row


def _busy(request_id):
    return HTTPException(409, {
        "code": "dialog_busy", "request_id": str(request_id),
        "message": "В этом диалоге уже выполняется запрос. Дождитесь его завершения.",
    })


def ensure_dialog_idle(db, dialog_id):
    """Вызывать после owned_dialog(..., lock=True), внутри той же транзакции."""
    _expire(db, dialog_id)
    row = db.execute(
        "SELECT request_id FROM agent_requests WHERE dialog_id=%s AND state='running' LIMIT 1",
        (dialog_id,),
    ).fetchone()
    if row is not None:
        raise _busy(row["request_id"])


def claim(dialog_id, identity, text, idempotency_key, config_snapshot, trace_id, lease_seconds=90):
    """Зарезервировать запрос либо вернуть прежний терминальный результат.

    Область ключа: tenant/user/dialog. Ключ и нормализованное содержание
    сравниваются до проверки занятости другими запросами. Конфигурация
    не входит в input_hash: повтор после переключения возвращает старый ответ.
    """
    identity = _identity(identity)
    dialog_id = _uuid(dialog_id, "идентификатор диалога")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 4000 or "\x00" in text:
        raise HTTPException(422, "Сообщение должно содержать от 1 до 4000 символов")
    text = text.strip()
    if not isinstance(idempotency_key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", idempotency_key):
        raise HTTPException(422, "Некорректный idempotency_key")
    if type(lease_seconds) not in (int, float) or not 1 <= lease_seconds <= 900:
        raise ValueError("Срок запроса должен быть от 1 до 900 секунд")
    if not isinstance(trace_id, str) or not re.fullmatch(r"[0-9a-f]{32}", trace_id):
        raise ValueError("Некорректный trace_id")
    config = _json_copy(config_snapshot, "config_snapshot")
    if not isinstance(config.get("config_version"), str) or not 1 <= len(config["config_version"]) <= 200:
        raise ValueError("В config_snapshot требуется config_version")
    input_hash = hashlib.sha256(json.dumps(
        {"dialog_id": str(dialog_id), "text": text}, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()

    with transaction() as db:
        owned_dialog(db, dialog_id, identity, lock=True)
        _expire(db, dialog_id)
        previous = db.execute(
            "SELECT * FROM agent_requests WHERE tenant_id=%s AND user_id=%s AND dialog_id=%s AND idempotency_key=%s",
            (identity["tenant_id"], identity["user_id"], dialog_id, idempotency_key),
        ).fetchone()
        if previous is not None:
            if previous["input_hash"] != input_hash:
                raise HTTPException(409, {"code": "idempotency_conflict", "message": "Этот ключ уже использован с другим содержимым."})
            if previous["state"] == "running":
                raise _busy(previous["request_id"])
            return {"created": False, "request": previous}
        ensure_dialog_idle(db, dialog_id)
        request_id = uuid4()
        db.execute(
            "INSERT INTO agent_requests(request_id,dialog_id,user_id,tenant_id,idempotency_key,input_hash,input_text,"
            "state,config_version,config_snapshot,trace_id,deadline_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,'running',%s,%s,%s,clock_timestamp()+(%s * interval '1 second'))",
            (request_id, dialog_id, identity["user_id"], identity["tenant_id"], idempotency_key, input_hash, text,
             config["config_version"], Jsonb(config), trace_id, lease_seconds),
        )
        user_message_id = uuid4()
        db.execute(
            "INSERT INTO agent_messages(message_id,dialog_id,role,content,request_id) VALUES (%s,%s,'user',%s,%s)",
            (user_message_id, dialog_id, text, request_id),
        )
        row = db.execute(
            "UPDATE agent_requests SET user_message_id=%s WHERE request_id=%s RETURNING *",
            (user_message_id, request_id),
        ).fetchone()
        return {"created": True, "request": row}


def history(request_id, identity, limit=20, since=None):
    identity = _identity(identity)
    request_id = _uuid(request_id, "идентификатор запроса")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Предел истории должен быть от 1 до 100 сообщений")
    if since is not None and (not isinstance(since, datetime) or since.tzinfo is None):
        raise ValueError("Граница истории должна содержать дату и часовой пояс")
    with transaction() as db:
        request = _request(db, request_id, identity)
        owned_dialog(db, request["dialog_id"], identity)
        return db.execute(HISTORY_SQL, (request_id, identity["user_id"], identity["tenant_id"], since, since, since, limit)).fetchall()


def get_request(request_id, identity):
    identity = _identity(identity)
    request_id = _uuid(request_id, "идентификатор запроса")
    with transaction() as db:
        request = _request(db, request_id, identity)
        # Не касаемся чужих запросов и не раскрываем, существуют ли они.
        owned_dialog(db, request["dialog_id"], identity)
        db.execute(EXPIRE_SQL + " AND request_id=%s", (request_id,))
        return _request(db, request_id, identity)


def _merge_metrics(db, request, metrics):
    if metrics is None:
        return request
    return db.execute(
        "UPDATE agent_requests SET metrics=metrics || %s WHERE request_id=%s RETURNING *",
        (Jsonb(metrics), request["request_id"]),
    ).fetchone()


def complete(request_id, identity, answer, metrics=None):
    """Ответ и completed фиксируются вместе; поздний ответ не оживляет запрос."""
    identity = _identity(identity)
    request_id = _uuid(request_id, "идентификатор запроса")
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 4000 or "\x00" in answer:
        raise ValueError("Завершённый ответ должен содержать от 1 до 4000 символов")
    metrics = None if metrics is None else _json_copy(metrics, "metrics")
    with transaction() as db:
        initial = _request(db, request_id, identity)
        # Общий порядок блокировок с claim/ручной записью: сначала диалог, затем запрос.
        owned_dialog(db, initial["dialog_id"], identity, lock=True)
        db.execute(EXPIRE_SQL + " AND request_id=%s", (request_id,))
        request = _request(db, request_id, identity, lock=True)
        request = _merge_metrics(db, request, metrics)
        if request["state"] != "running":
            return request
        message_id = uuid4()
        db.execute(
            "INSERT INTO agent_messages(message_id,dialog_id,role,content,request_id) VALUES (%s,%s,'assistant',%s,%s)",
            (message_id, request["dialog_id"], answer, request_id),
        )
        completed = db.execute(
            "UPDATE agent_requests SET state='completed', terminal_reason=NULL, answer_text=%s, assistant_message_id=%s, "
            "finished_at=clock_timestamp() WHERE request_id=%s AND state='running' AND deadline_at>clock_timestamp() RETURNING *",
            (answer, message_id, request_id),
        ).fetchone()
        if completed is not None:
            return completed
        # Deadline мог наступить между предыдущей проверкой и вставкой сообщения.
        db.execute("DELETE FROM agent_messages WHERE message_id=%s AND request_id=%s", (message_id, request_id))
        db.execute(EXPIRE_SQL + " AND request_id=%s", (request_id,))
        return _request(db, request_id, identity)


def fail(request_id, identity, reason, *, cancelled=False, metrics=None):
    """Терминальное состояние не меняется; поздние сведения о usage можно дополнить."""
    identity = _identity(identity)
    request_id = _uuid(request_id, "идентификатор запроса")
    if not isinstance(reason, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,99}", reason):
        raise ValueError("Для ошибки требуется короткий код причины")
    metrics = None if metrics is None else _json_copy(metrics, "metrics")
    with transaction() as db:
        request = _request(db, request_id, identity, lock=True)
        owned_dialog(db, request["dialog_id"], identity)
        request = _merge_metrics(db, request, metrics)
        if request["state"] != "running":
            return request
        return db.execute(
            "UPDATE agent_requests SET state=%s, terminal_reason=%s, finished_at=clock_timestamp() "
            "WHERE request_id=%s AND state='running' RETURNING *",
            ("cancelled" if cancelled else "failed", reason, request_id),
        ).fetchone()
