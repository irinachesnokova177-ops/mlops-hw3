"""Проверка корпуса и разбиение текста; только стандартная библиотека Python."""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path


class CorpusError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def settings():
    config = json.loads(Path(__file__).with_name("search_config.json").read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-z0-9_-]{1,64}", config["namespace"]):
        raise CorpusError("Неверное пространство индекса")
    if not 100 <= config["chunk_size_chars"] <= 2000:
        raise CorpusError("Неверный размер фрагмента")
    if not 0 <= config["chunk_overlap_chars"] < config["chunk_size_chars"]:
        raise CorpusError("Неверное перекрытие фрагментов")
    if not 1 <= config["default_top_k"] <= config["max_top_k"] <= 30:
        raise CorpusError("Неверный предел поиска")
    if config["max_embedding_tokens"] != 512:
        raise CorpusError("Предел токенов должен соответствовать модели")
    if not 400 <= config["context_max_chars"] <= 20000:
        raise CorpusError("Неверный предел контекста")
    return config


def parse_documents(raw, config=None):
    config = config or settings()
    if len(raw.encode("utf-8")) > config["max_corpus_bytes"]:
        raise CorpusError("Корпус превышает установленный размер")
    required = {"document_id", "version", "title", "text", "scope", "tenant_id", "status", "source_kind"}
    documents = []
    keys = set()
    current = set()
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if not isinstance(item, dict) or set(item) != required:
                raise ValueError("поля документа")
            if not isinstance(item["document_id"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", item["document_id"]):
                raise ValueError("document_id")
            if type(item["version"]) is not int or not 1 <= item["version"] <= 2147483647:
                raise ValueError("version")
            if not isinstance(item["title"], str) or not 1 <= len(item["title"].strip()) <= 200:
                raise ValueError("title")
            if not isinstance(item["text"], str) or not 1 <= len(item["text"].strip()) <= 100000:
                raise ValueError("text")
            if any("\x00" in item[field] for field in ("document_id", "title", "text")):
                raise ValueError("нулевой символ")
            if item["scope"] not in ("public", "tenant", "operator"):
                raise ValueError("scope")
            if item["scope"] == "public":
                if item["tenant_id"] is not None:
                    raise ValueError("tenant_id публичного документа")
            elif not isinstance(item["tenant_id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", item["tenant_id"]):
                raise ValueError("tenant_id закрытого документа")
            if item["status"] not in ("current", "obsolete"):
                raise ValueError("status")
            if item["source_kind"] not in ("manual", "imported_note"):
                raise ValueError("source_kind")
            key = (item["document_id"], item["version"])
            if key in keys:
                raise ValueError("повтор document_id и version")
            keys.add(key)
            if item["status"] == "current":
                if item["document_id"] in current:
                    raise ValueError("две действующие версии документа")
                current.add(item["document_id"])
        except (ValueError, TypeError, KeyError) as error:
            raise CorpusError(f"Строка {line_number}: {error}") from None
        documents.append(item)
        if len(documents) > config["max_documents"]:
            raise CorpusError("Слишком много документов")
    if not documents:
        raise CorpusError("Пустой корпус не активируется")
    return sorted(documents, key=lambda item: (item["document_id"], item["version"]))


def content_hash(document):
    # current -> obsolete меняет актуальность, но не содержание этой версии.
    return sha256(canonical({key: value for key, value in document.items() if key != "status"}))


def index_identity(documents, config, model_fingerprint):
    corpus_hash = sha256(canonical(documents))
    config_hash = sha256(canonical(config))
    index_id = sha256(canonical({
        "corpus": corpus_hash,
        "configuration": config_hash,
        "embedding": model_fingerprint,
    }))
    return index_id, corpus_hash, config_hash


def chunks_for(document, count_tokens, config=None):
    """Срезы исходного текста, с перекрытием и проверкой реального токенизатора."""
    config = config or settings()
    source = document["text"]
    chunks = []
    start = 0
    while start < len(source):
        end = min(len(source), start + config["chunk_size_chars"])
        # По возможности оставляем границу между словами; offsets всегда в исходном тексте.
        if end < len(source):
            boundary = max(source.rfind(" ", start + (end - start) // 2, end),
                           source.rfind("\n", start + (end - start) // 2, end))
            if boundary > start:
                end = boundary + 1
        while end > start and count_tokens(document["title"] + "\n" + source[start:end]) > config["max_embedding_tokens"]:
            end = start + (end - start) // 2
        if end <= start:
            raise CorpusError("Заголовок и фрагмент не помещаются в контекст модели эмбеддингов")
        text = source[start:end]
        chunks.append({
            "chunk_id": f"{document['document_id']}@{document['version']}:{start}-{end}",
            "start_char": start,
            "end_char": end,
            "text": text,
            "text_sha256": sha256(text),
            "embedding_text": document["title"] + "\n" + text,
        })
        if end == len(source):
            break
        overlap = min(config["chunk_overlap_chars"], (end - start) // 2)
        start = end - overlap
    return chunks


def visible_to(document, identity):
    """Та же политика, что и в SQL; используется в независимых проверках."""
    return document["status"] == "current" and (
        document["scope"] == "public"
        or document["tenant_id"] == identity["tenant_id"] and (
            document["scope"] == "tenant"
            or document["scope"] == "operator" and identity["role"] == "operator"
        )
    )
