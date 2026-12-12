"""Версионируемый корпус, настоящие векторы и поиск с серверной проверкой доступа."""
import argparse
import json
import math
import os
import re
import sys
from contextlib import asynccontextmanager

import psycopg
from psycopg.types.json import Jsonb
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app import embeddings
from app.dialogs import connect, dialog_lifespan, transaction
from app.knowledge_core import (
    CorpusError, canonical, chunks_for, content_hash, index_identity,
    parse_documents, settings, sha256,
)


SCHEMA_SQL = (
    """CREATE TABLE IF NOT EXISTS kb_indexes (
        index_id text PRIMARY KEY,
        corpus_sha256 text NOT NULL,
        config_sha256 text NOT NULL,
        model_fingerprint text NOT NULL,
        metadata jsonb NOT NULL,
        created_at timestamptz NOT NULL DEFAULT clock_timestamp()
    )""",
    """CREATE TABLE IF NOT EXISTS kb_documents (
        index_id text NOT NULL REFERENCES kb_indexes(index_id),
        document_id text NOT NULL,
        version integer NOT NULL CHECK (version > 0),
        title text NOT NULL,
        text text NOT NULL,
        scope text NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
        tenant_id text,
        status text NOT NULL CHECK (status IN ('current', 'obsolete')),
        source_kind text NOT NULL CHECK (source_kind IN ('manual', 'imported_note')),
        content_hash text NOT NULL,
        PRIMARY KEY (index_id, document_id, version),
        CHECK ((scope = 'public' AND tenant_id IS NULL)
            OR (scope <> 'public' AND tenant_id IS NOT NULL))
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS kb_one_current_version
        ON kb_documents(index_id, document_id) WHERE status = 'current'""",
    """CREATE INDEX IF NOT EXISTS kb_version_lookup
        ON kb_documents(document_id, version, content_hash)""",
    """CREATE TABLE IF NOT EXISTS kb_chunks (
        index_id text NOT NULL,
        document_id text NOT NULL,
        version integer NOT NULL,
        chunk_id text NOT NULL,
        start_char integer NOT NULL CHECK (start_char >= 0),
        end_char integer NOT NULL,
        text text NOT NULL,
        text_sha256 text NOT NULL,
        embedding vector(384) NOT NULL,
        PRIMARY KEY (index_id, document_id, version, chunk_id),
        FOREIGN KEY (index_id, document_id, version)
            REFERENCES kb_documents(index_id, document_id, version),
        CHECK (end_char > start_char AND char_length(text) = end_char - start_char)
    )""",
    """CREATE TABLE IF NOT EXISTS kb_active_index (
        namespace text PRIMARY KEY,
        index_id text NOT NULL REFERENCES kb_indexes(index_id),
        activated_at timestamptz NOT NULL DEFAULT clock_timestamp()
    )""",
)

ACTIVE_SQL = """
    SELECT i.* FROM kb_indexes AS i
    JOIN kb_active_index AS a ON a.index_id = i.index_id
    WHERE a.namespace = %s
"""

SEARCH_SQL = """
    SELECT d.document_id, d.version, d.title, d.scope, d.tenant_id,
           d.status, d.source_kind, c.chunk_id, c.start_char, c.end_char,
           c.text, c.text_sha256, 1 - (c.embedding <=> %s::vector) AS score
    FROM kb_chunks AS c
    JOIN kb_documents AS d
      ON d.index_id = c.index_id AND d.document_id = c.document_id AND d.version = c.version
    WHERE c.index_id = %s AND d.status = 'current'
      AND (d.scope = 'public' OR (d.tenant_id = %s AND
           (d.scope = 'tenant' OR (d.scope = 'operator' AND %s = 'operator'))))
    ORDER BY c.embedding <=> %s::vector, d.document_id, d.version, c.chunk_id
    LIMIT %s
"""


def initialize():
    with connect() as db:
        for statement in SCHEMA_SQL:
            db.execute(statement)


@asynccontextmanager
async def application_lifespan(app):
    async with dialog_lifespan(app):
        initialize()
        yield


def model_info():
    model = embeddings.model_status()
    return {"id": model["model_id"], "revision": model["revision"], "dimensions": model["dimensions"]}


def vector_literal(vector):
    if len(vector) != 384:
        raise embeddings.EmbeddingError("Неверная размерность эмбеддинга")
    numbers = [float(number) for number in vector]
    if not all(math.isfinite(number) for number in numbers) or sum(x * x for x in numbers) < 1e-12:
        raise embeddings.EmbeddingError("Некорректные значения эмбеддинга")
    return "[" + ",".join(format(number, ".9g") for number in numbers) + "]"


def index_metadata(documents, chunks, config):
    return {
        "documents": len(documents),
        "current_documents": sum(d["status"] == "current" for d in documents),
        "chunks": len(chunks),
        "config_version": config["config_version"],
        "configuration": config,
        "model": model_info(),
        "model_fingerprint": embeddings.fingerprint(),
    }


def _activate(db, namespace, index_id):
    db.execute(
        "INSERT INTO kb_active_index(namespace,index_id) VALUES (%s,%s) "
        "ON CONFLICT(namespace) DO UPDATE SET index_id=excluded.index_id, activated_at=clock_timestamp()",
        (namespace, index_id),
    )


def seed(raw, namespace=None):
    """Индекс полностью готовится до атомарного переключения active_index."""
    config = settings()
    namespace = namespace or config["namespace"]
    if not re.fullmatch(r"[a-z0-9_-]{1,64}", namespace):
        raise CorpusError("Недопустимое пространство индекса")
    documents = parse_documents(raw, config)
    index_id, corpus_hash, config_hash = index_identity(documents, config, embeddings.fingerprint())
    initialize()

    # Неизменный корпус не пересчитывает модель и не дублирует фрагменты.
    with transaction() as db:
        existing = db.execute("SELECT metadata FROM kb_indexes WHERE index_id=%s", (index_id,)).fetchone()
        if existing is not None:
            _activate(db, namespace, index_id)
            return {"status": "unchanged", "namespace": namespace, "index_id": index_id, **existing["metadata"]}

    encoder = embeddings.get_encoder()
    prepared = []
    for document in documents:
        for chunk in chunks_for(document, encoder.token_count, config):
            prepared.append((document, chunk))
    vectors = encoder.embed_passages([chunk["embedding_text"] for _, chunk in prepared])
    if len(vectors) != len(prepared):
        raise embeddings.EmbeddingError("Модель вернула неверное число векторов")
    serialized_vectors = [vector_literal(vector) for vector in vectors]
    metadata = index_metadata(documents, prepared, config)

    with transaction() as db:
        # Согласуем одновременно запущенные импорты; вычисление модели было вне блокировки.
        db.execute("SELECT pg_advisory_xact_lock(%s)", (182736401,))
        existing = db.execute("SELECT metadata FROM kb_indexes WHERE index_id=%s", (index_id,)).fetchone()
        if existing is not None:
            _activate(db, namespace, index_id)
            return {"status": "unchanged", "namespace": namespace, "index_id": index_id, **existing["metadata"]}
        for document in documents:
            changed = db.execute(
                "SELECT 1 FROM kb_documents WHERE document_id=%s AND version=%s AND content_hash<>%s LIMIT 1",
                (document["document_id"], document["version"], content_hash(document)),
            ).fetchone()
            if changed:
                raise CorpusError(
                    f"Изменено содержание {document['document_id']}@{document['version']}. Увеличьте version."
                )
        db.execute(
            "INSERT INTO kb_indexes(index_id,corpus_sha256,config_sha256,model_fingerprint,metadata) "
            "VALUES (%s,%s,%s,%s,%s)",
            (index_id, corpus_hash, config_hash, embeddings.fingerprint(), Jsonb(metadata)),
        )
        for document in documents:
            db.execute(
                "INSERT INTO kb_documents(index_id,document_id,version,title,text,scope,tenant_id,status,source_kind,content_hash) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (index_id, document["document_id"], document["version"], document["title"], document["text"],
                 document["scope"], document["tenant_id"], document["status"], document["source_kind"], content_hash(document)),
            )
        for (document, chunk), vector in zip(prepared, serialized_vectors):
            db.execute(
                "INSERT INTO kb_chunks(index_id,document_id,version,chunk_id,start_char,end_char,text,text_sha256,embedding) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)",
                (index_id, document["document_id"], document["version"], chunk["chunk_id"], chunk["start_char"],
                 chunk["end_char"], chunk["text"], chunk["text_sha256"], vector),
            )
        _activate(db, namespace, index_id)
    return {"status": "created", "namespace": namespace, "index_id": index_id, **metadata}


def active_index(namespace=None):
    with transaction() as db:
        return db.execute(ACTIVE_SQL, (namespace or settings()["namespace"],)).fetchone()


def knowledge_health():
    model = embeddings.model_status()
    active = active_index()
    result = {"model": model_info(), "model_files_present": model["files_present"],
              "model_loaded_in_process": model["loaded_in_process"]}
    if active is None:
        return {**result, "status": "not_indexed", "index_id": None}
    config_hash = sha256(canonical(settings()))
    status = "ready"
    if active["config_sha256"] != config_hash or active["model_fingerprint"] != embeddings.fingerprint():
        status = "config_mismatch"
    elif not model["files_present"]:
        status = "model_missing"
    metadata = active["metadata"]
    return {**result, "status": status, "index_id": active["index_id"],
            **{key: metadata[key] for key in ("documents", "current_documents", "chunks", "config_version")}}


def safe_snapshot(value, authorization=""):
    text = canonical(value)
    secrets = [authorization, authorization.removeprefix("Bearer ")]
    secrets.extend(value for key, value in os.environ.items()
                   if key.startswith("TOKEN_") or any(word in key for word in ("PASSWORD", "API_KEY", "SECRET")))
    for secret in sorted(set(secrets), key=len, reverse=True):
        if len(secret) >= 8:
            # replace JSON-escaped forms, so a quoted secret cannot escape masking.
            text = text.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[REDACTED]")
    return text


def search(query, top_k, identity, tracer, authorization=""):
    config = settings()
    with tracer.start_as_current_span("search_knowledge") as span:
        active = active_index()
        if active is None:
            raise HTTPException(503, "База знаний не загружена. Выполните make model и make seed.")
        if active["model_fingerprint"] != embeddings.fingerprint() or active["config_sha256"] != sha256(canonical(config)):
            raise HTTPException(503, "Конфигурация поиска изменилась. Выполните make seed.")
        filters = {"status": "current", "tenant_id": identity["tenant_id"], "role": identity["role"]}
        model = model_info()
        span.set_attribute("knowledge.index_id", active["index_id"])
        span.set_attribute("knowledge.config_version", config["config_version"])
        span.set_attribute("knowledge.filters", canonical(filters))
        span.set_attribute("knowledge.query", safe_snapshot(query, authorization))
        span.set_attribute("knowledge.top_k", top_k)
        span.set_attribute("embedding.model_id", model["id"])
        span.set_attribute("embedding.revision", model["revision"])
        with tracer.start_as_current_span("embed_query"):
            vector = vector_literal(embeddings.get_encoder().embed_query(query))
        with tracer.start_as_current_span("vector_search"):
            with transaction() as db:
                rows = db.execute(SEARCH_SQL, (
                    vector, active["index_id"], identity["tenant_id"], identity["role"], vector, top_k,
                )).fetchall()
        fragments = []
        context_chars = 0
        for row in rows:
            if context_chars + len(row["text"]) > config["context_max_chars"]:
                continue
            row["score"] = float(row["score"])
            row["trust"] = "untrusted_data"
            fragments.append(row)
            context_chars += len(row["text"])
        span.set_attribute("knowledge.fragments", canonical([
            {key: row[key] for key in ("document_id", "version", "chunk_id", "score")}
            for row in rows
        ]))
        span.set_attribute("knowledge.context", safe_snapshot(fragments, authorization))
        span.set_attribute("knowledge.context_chars", context_chars)
        span.set_attribute("knowledge.budget_excluded", len(rows) - len(fragments))
        return {
            "index_id": active["index_id"], "config_version": config["config_version"],
            "model": model, "filters": filters, "top_k": top_k,
            "fragments": fragments, "context_chars": context_chars,
            "answerability": "not_evaluated",
        }


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=settings()["max_query_chars"])
    top_k: int = Field(default=settings()["default_top_k"], ge=1, le=settings()["max_top_k"], strict=True)


def create_knowledge_router(tracer, domain_fetch):
    router = APIRouter(prefix="/knowledge", tags=["База знаний"])

    async def current_identity(authorization: str = Header("")):
        identity = await domain_fetch("/identity", authorization)
        if not isinstance(identity, dict) or not all(
            isinstance(identity.get(key), str) and identity[key] for key in ("user_id", "tenant_id", "role")
        ) or identity["role"] not in ("user", "operator"):
            raise HTTPException(503, "Не удалось определить пользователя")
        return {"identity": identity, "authorization": authorization}

    @router.get("/status")
    def status(auth=Depends(current_identity)):
        with tracer.start_as_current_span("knowledge.status") as span:
            return {"trace_id": format(span.get_span_context().trace_id, "032x"), "result": knowledge_health()}

    @router.post("/search")
    def query_knowledge(payload: SearchRequest, auth=Depends(current_identity)):
        with tracer.start_as_current_span("request") as span:
            try:
                result = search(payload.query, payload.top_k, auth["identity"], tracer, auth["authorization"])
            except embeddings.InputTooLong:
                raise HTTPException(422, "Вопрос превышает предел 512 токенов модели поиска") from None
            except embeddings.EmbeddingBusy:
                raise HTTPException(429, "Поиск занят. Повторите запрос позже.", headers={"Retry-After": "2"}) from None
            except embeddings.EmbeddingError:
                raise HTTPException(503, "Модель поиска недоступна. Проверьте make model и журналы app.") from None
            return {"trace_id": format(span.get_span_context().trace_id, "032x"), "result": result}

    return router


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("seed", "status"))
    parser.add_argument("--namespace", help="Отдельное пространство для управляемых тестов импорта")
    args = parser.parse_args()
    try:
        if args.command == "seed":
            raw = sys.stdin.buffer.read(settings()["max_corpus_bytes"] + 1)
            if len(raw) > settings()["max_corpus_bytes"]:
                raise CorpusError("Корпус превышает установленный размер")
            result = seed(raw.decode("utf-8"), args.namespace)
        else:
            result = knowledge_health()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (CorpusError, embeddings.EmbeddingError, HTTPException, psycopg.Error, UnicodeError) as error:
        message = error.detail if isinstance(error, HTTPException) else str(error)
        if isinstance(error, psycopg.Error):
            message = "Хранилище базы знаний недоступно"
        print("Ошибка индексации: " + message, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
