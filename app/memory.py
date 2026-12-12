"""Explicit persistent user memory; local E5 search, owner/version checks, tombstones.

Source of truth: agent_memories. agent_memory_vectors can be rebuilt. A stale
vector is harmless because search joins the current nondeleted source version.
All normal APIs derive the owner from the authenticated domain identity.
"""
import argparse
from contextlib import contextmanager
import json
import sys
from uuid import uuid4

import psycopg
from fastapi import APIRouter, Depends, Header, HTTPException, Path
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict, Field

from app import embeddings, memory_core as core
from app.dialogs import connect
from app.knowledge import safe_snapshot, vector_literal


config = core.config
SCHEMA_SQL = (
    """CREATE TABLE IF NOT EXISTS agent_memory_owners (
        tenant_id text NOT NULL, user_id text NOT NULL,
        epoch bigint NOT NULL DEFAULT 0 CHECK(epoch >= 0),
        changed_at timestamptz,
        PRIMARY KEY(tenant_id,user_id)
    )""",
    """CREATE TABLE IF NOT EXISTS agent_memories (
        memory_id uuid PRIMARY KEY,
        tenant_id text NOT NULL, user_id text NOT NULL,
        memory_key text NOT NULL CHECK(memory_key ~ '^[A-Za-z0-9_.:-]{1,80}$'),
        value text,
        version integer NOT NULL CHECK(version > 0),
        deleted boolean NOT NULL DEFAULT false,
        created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
        FOREIGN KEY(tenant_id,user_id) REFERENCES agent_memory_owners(tenant_id,user_id),
        UNIQUE(tenant_id,user_id,memory_key),
        CHECK((deleted AND value IS NULL) OR
              (NOT deleted AND value IS NOT NULL AND char_length(btrim(value)) BETWEEN 1 AND 500))
    )""",
    """CREATE TABLE IF NOT EXISTS agent_memory_vectors (
        memory_id uuid PRIMARY KEY REFERENCES agent_memories(memory_id),
        version integer NOT NULL CHECK(version > 0),
        model_fingerprint text NOT NULL,
        embedding vector(384) NOT NULL
    )""",
    """CREATE INDEX IF NOT EXISTS agent_memory_owner_current
        ON agent_memories(tenant_id,user_id,memory_key) WHERE NOT deleted""",
)

GET_SQL = "SELECT * FROM agent_memories WHERE tenant_id=%s AND user_id=%s AND memory_key=%s"
OWNER_SQL = """SELECT o.epoch,o.changed_at,
    (SELECT count(*) FROM agent_memories AS m
     WHERE m.tenant_id=o.tenant_id AND m.user_id=o.user_id AND NOT m.deleted) AS active_count
    FROM agent_memory_owners AS o WHERE o.tenant_id=%s AND o.user_id=%s"""
SEARCH_SQL = """SELECT m.*,v.version AS vector_version,v.model_fingerprint,
       1 - (v.embedding <=> %s::vector) AS score
    FROM agent_memory_vectors AS v
    JOIN agent_memories AS m ON m.memory_id=v.memory_id AND m.version=v.version
    WHERE m.tenant_id=%s AND m.user_id=%s AND NOT m.deleted
      AND v.model_fingerprint=%s
    ORDER BY v.embedding <=> %s::vector,m.memory_key,m.memory_id LIMIT %s"""
VECTOR_UPSERT_SQL = """INSERT INTO agent_memory_vectors(memory_id,version,model_fingerprint,embedding)
    VALUES (%s,%s,%s,%s::vector)
    ON CONFLICT(memory_id) DO UPDATE SET version=EXCLUDED.version,
        model_fingerprint=EXCLUDED.model_fingerprint,embedding=EXCLUDED.embedding"""
PURGE_STALE_SQL = """DELETE FROM agent_memory_vectors AS v
    WHERE NOT EXISTS (SELECT 1 FROM agent_memories AS m
        WHERE m.memory_id=v.memory_id AND NOT m.deleted AND m.version=v.version)
       OR v.model_fingerprint<>%s"""


@contextmanager
def transaction():
    try:
        with connect() as db:
            yield db
    except psycopg.Error:
        raise HTTPException(503, {"code": "memory_unavailable", "message": "Хранилище памяти временно недоступно"}) from None


def initialize():
    with transaction() as db:
        for statement in SCHEMA_SQL:
            db.execute(statement)


def _owner(identity):
    try:
        return core.identity(identity)
    except ValueError:
        raise HTTPException(503, "Не удалось определить владельца памяти") from None


def _parameters(identity):
    owner = _owner(identity)
    return owner["tenant_id"], owner["user_id"]


def _validation(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


def _conflict():
    raise HTTPException(409, {"code": "memory_version_conflict",
        "message": "Память уже изменена. Сначала прочитайте её текущую версию."})


def _locked_owner(db, identity):
    params = _parameters(identity)
    db.execute("INSERT INTO agent_memory_owners(tenant_id,user_id) VALUES (%s,%s) ON CONFLICT DO NOTHING", params)
    # Locks all changes of this owner's keys, including the first create.
    return db.execute("SELECT * FROM agent_memory_owners WHERE tenant_id=%s AND user_id=%s FOR UPDATE", params).fetchone()


def _bump(db, identity):
    db.execute("UPDATE agent_memory_owners SET epoch=epoch+1,changed_at=clock_timestamp() "
               "WHERE tenant_id=%s AND user_id=%s", _parameters(identity))


def _get(db, identity, key, *, lock=False):
    return db.execute(GET_SQL + (" FOR UPDATE" if lock else ""), (*_parameters(identity), key)).fetchone()


def owner_state(identity):
    with transaction() as db:
        row = db.execute(OWNER_SQL, _parameters(identity)).fetchone()
    return row or {"epoch": 0, "changed_at": None, "active_count": 0}


def assert_epoch(identity, epoch):
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Invalid memory epoch")
    if owner_state(identity)["epoch"] != epoch:
        raise HTTPException(409, {"code": "memory_changed",
            "message": "Память изменилась во время ответа. Отправьте вопрос заново."})


def get(identity, key, include_deleted=False):
    key = _validation(core.key, key)
    with transaction() as db:
        row = _get(db, identity, key)
    if row is None or (row["deleted"] and not include_deleted):
        raise HTTPException(404, "Запись памяти недоступна")
    return core.record(row)


def list_memories(identity):
    with transaction() as db:
        rows = db.execute("SELECT * FROM agent_memories WHERE tenant_id=%s AND user_id=%s "
                          "AND NOT deleted ORDER BY memory_key LIMIT %s",
                          (*_parameters(identity), config()["max_active_memories"])).fetchall()
    return [core.record(row) for row in rows]


def _embedding_error(error):
    if isinstance(error, embeddings.InputTooLong):
        raise HTTPException(422, "Текст превышает 512 токенов модели памяти; сократите его") from None
    if isinstance(error, embeddings.EmbeddingBusy):
        raise HTTPException(429, "Модель памяти занята; повторите позже", headers={"Retry-After": "2"}) from None
    raise HTTPException(503, {"code": "memory_unavailable", "message": "Модель памяти недоступна; проверьте make model"}) from None


def _passage(key, value):
    return key + ": " + value


def _embed_value(key, value):
    try:
        return vector_literal(embeddings.get_encoder().embed_passages([_passage(key, value)])[0])
    except embeddings.EmbeddingError as error:
        _embedding_error(error)


def save(identity, key, value, expected_version):
    owner = _owner(identity)
    key, value = _validation(core.key, key), _validation(core.text, value)
    expected_version = _validation(core.expected_version, expected_version)
    # Encoding before the transaction keeps an owner lock short. An embedding
    # failure leaves the authoritative record and owner epoch untouched.
    vector = _embed_value(key, value)
    fingerprint = embeddings.fingerprint()
    with transaction() as db:
        _locked_owner(db, owner)
        existing = _get(db, owner, key, lock=True)
        if existing is not None:
            if (not existing["deleted"] and existing["value"] == value
                    and existing["version"] in (expected_version, expected_version + 1)):
                return core.record(existing)
            if existing["version"] != expected_version:
                _conflict()
        elif expected_version != 0:
            _conflict()
        if existing is None or existing["deleted"]:
            active = db.execute("SELECT count(*) AS count FROM agent_memories WHERE tenant_id=%s "
                                "AND user_id=%s AND NOT deleted", _parameters(owner)).fetchone()["count"]
            if active >= config()["max_active_memories"]:
                raise HTTPException(409, {"code": "memory_limit", "message": "Достигнут предел сохранённых фактов"})
        if existing is None:
            row = db.execute("INSERT INTO agent_memories(memory_id,tenant_id,user_id,memory_key,value,version) "
                             "VALUES (%s,%s,%s,%s,%s,1) RETURNING *",
                             (uuid4(), *_parameters(owner), key, value)).fetchone()
        else:
            row = db.execute("UPDATE agent_memories SET value=%s,version=version+1,deleted=false," 
                             "updated_at=clock_timestamp() WHERE memory_id=%s RETURNING *",
                             (value, existing["memory_id"])).fetchone()
        db.execute(VECTOR_UPSERT_SQL, (row["memory_id"], row["version"], fingerprint, vector))
        _bump(db, owner)
        return core.record(row)


def delete(identity, key, expected_version):
    owner = _owner(identity)
    key, expected_version = _validation(core.key, key), _validation(core.expected_version, expected_version)
    with transaction() as db:
        _locked_owner(db, owner)
        existing = _get(db, owner, key, lock=True)
        if existing is None:
            raise HTTPException(404, "Запись памяти недоступна")
        if existing["deleted"]:
            if existing["version"] in (expected_version, expected_version + 1):
                return core.record(existing)
            _conflict()
        if existing["version"] != expected_version:
            _conflict()
        row = db.execute("UPDATE agent_memories SET value=NULL,version=version+1,deleted=true," 
                         "updated_at=clock_timestamp() WHERE memory_id=%s RETURNING *",
                         (existing["memory_id"],)).fetchone()
        # Intentionally keep the old vector: reads must reject tombstones even
        # while the disposable index lags. rebuild later removes stale rows.
        _bump(db, owner)
        return core.record(row)


def bounded_query(value):
    """A deterministic prefix for automatic retrieval; never silently truncate facts."""
    value = _validation(core.text, value, query=True)
    try:
        encoder = embeddings.get_encoder()
        if encoder.token_count(value, "query") <= 512:
            return value
        low, high = 1, len(value)
        best = ""
        while low <= high:
            middle = (low + high) // 2
            candidate = value[:middle].strip()
            if encoder.token_count(candidate, "query") <= 512:
                best, low = candidate, middle + 1
            else:
                high = middle - 1
        if not best:
            raise embeddings.InputTooLong("Не удалось ограничить запрос памяти")
        return best
    except embeddings.EmbeddingError as error:
        _embedding_error(error)


def search(query, top_k, identity, tracer, authorization=""):
    owner = _owner(identity)
    query = _validation(core.text, query, query=True)
    settings = config()
    if type(top_k) is not int or not 1 <= top_k <= settings["max_top_k"]:
        raise HTTPException(422, "Недопустимое число результатов памяти")
    fingerprint = embeddings.fingerprint()
    filters = {**owner, "deleted": False, "version": "source_equals_vector", "model_fingerprint": fingerprint}
    with tracer.start_as_current_span("memory.search") as span:
        span.set_attribute("memory.filters", safe_snapshot(filters, authorization))
        span.set_attribute("memory.model_fingerprint", fingerprint)
        span.set_attribute("memory.config_version", settings["config_version"])
        span.set_attribute("memory.query", safe_snapshot(query, authorization))
        state = owner_state(owner)
        rows = []
        if state["active_count"]:
            try:
                with tracer.start_as_current_span("memory.embed_query"):
                    vector = vector_literal(embeddings.get_encoder().embed_query(query))
            except embeddings.EmbeddingError as error:
                _embedding_error(error)
            with transaction() as db:
                # Both epoch and authoritative rows belong to one MVCC snapshot.
                db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                state = db.execute(OWNER_SQL, _parameters(owner)).fetchone() or {"epoch": 0, "changed_at": None, "active_count": 0}
                rows = db.execute(SEARCH_SQL, (vector, *_parameters(owner), fingerprint, vector, top_k)).fetchall()
        memories = core.context_memories(rows, owner, fingerprint)
        result = {"memories": memories, "epoch": state["epoch"], "changed_at": state["changed_at"],
                  "model_fingerprint": fingerprint, "config_version": settings["config_version"],
                  "filters": filters, "top_k": top_k, "query_truncated": False,
                  "source_of_truth": settings["source_of_truth"]}
        span.set_attribute("memory.epoch", state["epoch"])
        span.set_attribute("memory.candidates", len(rows))
        span.set_attribute("memory.rejected", len(rows)-len(memories))
        span.set_attribute("memory.context", safe_snapshot(jsonable_encoder(memories), authorization))
        return result


def rebuild():
    """Maintenance CLI: vectors are recomputed from current source rows only.

    Each conditional write checks the source version again under a row lock.
    A deletion/update while encoding therefore cannot resurrect the old fact.
    """
    fingerprint = embeddings.fingerprint()
    with transaction() as db:
        rows = db.execute("SELECT * FROM agent_memories WHERE NOT deleted ORDER BY memory_id").fetchall()
    updated, skipped = 0, 0
    for candidate in rows:
        vector = _embed_value(candidate["memory_key"], candidate["value"])
        with transaction() as db:
            row = db.execute("SELECT * FROM agent_memories WHERE memory_id=%s FOR UPDATE", (candidate["memory_id"],)).fetchone()
            if row is None or row["deleted"] or row["version"] != candidate["version"]:
                skipped += 1
                continue
            db.execute(VECTOR_UPSERT_SQL, (row["memory_id"], row["version"], fingerprint, vector))
            updated += 1
    with transaction() as db:
        db.execute(PURGE_STALE_SQL, (fingerprint,))
    return {"updated": updated, "skipped_changed": skipped, "model_fingerprint": fingerprint,
            "source_of_truth": config()["source_of_truth"]}


def memory_health():
    with transaction() as db:
        db.execute("SELECT 1 FROM agent_memory_owners LIMIT 1").fetchone()
    return {"status": "ready", "source_of_truth": config()["source_of_truth"],
            "config_version": config()["config_version"], "model_fingerprint": embeddings.fingerprint()}


class SaveMemory(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    value: str = Field(min_length=1, max_length=config()["max_value_chars"])
    expected_version: int = Field(ge=0, le=2147483646, strict=True)


class DeleteMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int = Field(ge=0, le=2147483646, strict=True)


class SearchMemory(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=config()["max_query_chars"])
    top_k: int = Field(default=config()["default_top_k"], ge=1, le=config()["max_top_k"], strict=True)


def create_memory_router(tracer, domain_fetch):
    router = APIRouter(prefix="/memories", tags=["Память пользователя"])

    async def current_identity(authorization: str = Header("")):
        identity = await domain_fetch("/identity", authorization)
        _owner(identity)
        if identity.get("role") not in ("user", "operator"):
            raise HTTPException(503, "Не удалось определить пользователя")
        return {"identity": identity, "authorization": authorization}

    def response(span, result):
        return {"trace_id": format(span.get_span_context().trace_id, "032x"), "result": result}

    @router.get("")
    def all_memories(auth=Depends(current_identity)):
        with tracer.start_as_current_span("memory.list") as span:
            return response(span, {"memories": list_memories(auth["identity"])})

    @router.post("/search")
    def find_memories(payload: SearchMemory, auth=Depends(current_identity)):
        with tracer.start_as_current_span("request") as span:
            return response(span, search(payload.query, payload.top_k, auth["identity"], tracer, auth["authorization"]))

    @router.get("/{memory_key}")
    def read_memory(memory_key: str = Path(pattern=core.KEY_PATTERN), auth=Depends(current_identity)):
        with tracer.start_as_current_span("memory.get") as span:
            return response(span, get(auth["identity"], memory_key, include_deleted=True))

    @router.put("/{memory_key}")
    def write_memory(payload: SaveMemory, memory_key: str = Path(pattern=core.KEY_PATTERN), auth=Depends(current_identity)):
        with tracer.start_as_current_span("memory.save") as span:
            result = save(auth["identity"], memory_key, payload.value, payload.expected_version)
            span.set_attribute("memory.id", result["memory_id"])
            span.set_attribute("memory.version", result["version"])
            return response(span, result)

    @router.delete("/{memory_key}")
    def remove_memory(payload: DeleteMemory, memory_key: str = Path(pattern=core.KEY_PATTERN), auth=Depends(current_identity)):
        with tracer.start_as_current_span("memory.delete") as span:
            result = delete(auth["identity"], memory_key, payload.expected_version)
            span.set_attribute("memory.id", result["memory_id"])
            span.set_attribute("memory.version", result["version"])
            return response(span, result)

    return router


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("rebuild", "status"))
    args = parser.parse_args()
    try:
        result = rebuild() if args.command == "rebuild" else memory_health()
        print(json.dumps(jsonable_encoder(result), ensure_ascii=False, indent=2))
    except HTTPException as error:
        print(json.dumps(error.detail, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
