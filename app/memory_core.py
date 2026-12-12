"""Pure user-memory contracts; PostgreSQL is authoritative, vectors are disposable."""
import json
import math
from pathlib import Path
import re
from uuid import UUID


KEY_PATTERN = r"^[A-Za-z0-9_.:-]{1,80}$"


def config():
    value = json.loads(Path(__file__).with_name("memory_config.json").read_text(encoding="utf-8"))
    limits = {"max_active_memories": (1, 100), "max_key_chars": (1, 80),
              "max_value_chars": (1, 500), "max_query_chars": (1, 4000),
              "default_top_k": (1, 10), "max_top_k": (1, 10), "context_max_bytes": (128, 4000)}
    if not isinstance(value, dict):
        raise ValueError("Memory configuration must be an object")
    for key, (low, high) in limits.items():
        if type(value.get(key)) is not int or not low <= value[key] <= high:
            raise ValueError("Invalid memory bound: " + key)
    if value["default_top_k"] > value["max_top_k"]:
        raise ValueError("Invalid memory top_k")
    if not isinstance(value.get("config_version"), str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", value["config_version"]):
        raise ValueError("Invalid memory version")
    if value.get("source_of_truth") != "postgresql.agent_memories":
        raise ValueError("Unsupported source of truth")
    if value.get("index_policy") != "current-owner-version-model-only":
        raise ValueError("Unsupported memory index policy")
    return value


def identity(value):
    if not isinstance(value, dict) or any(not isinstance(value.get(key), str) or not value[key]
            or len(value[key]) > 200 or "\x00" in value[key] for key in ("user_id", "tenant_id")):
        raise ValueError("Invalid trusted memory owner")
    return {"user_id": value["user_id"], "tenant_id": value["tenant_id"]}


def key(value):
    if not isinstance(value, str) or not re.fullmatch(KEY_PATTERN, value) or len(value) > config()["max_key_chars"]:
        raise ValueError("Ключ памяти: от 1 до 80 латинских букв, цифр и символов _ . : -")
    return value


def text(value, *, query=False):
    maximum = config()["max_query_chars" if query else "max_value_chars"]
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > maximum or "\x00" in value:
        raise ValueError("Недопустимый текст памяти или поискового запроса")
    return value.strip()


def expected_version(value):
    if type(value) is not int or not 0 <= value < 2147483647:
        raise ValueError("Ожидаемая версия должна быть целым числом от 0 до 2147483646")
    return value


def record(row):
    """Public records omit owner identifiers; deleted values are never exposed."""
    result = {name: row[name] for name in
              ("memory_id", "memory_key", "version", "deleted", "created_at", "updated_at")}
    result["memory_id"] = str(UUID(str(result["memory_id"])))
    result["value"] = None if result["deleted"] else row["value"]
    return result


def valid_match(row, owner, model_fingerprint):
    """Defense after SQL join: stale vector metadata can never authorize a fact."""
    try:
        identity(owner)
        UUID(str(row["memory_id"]))
        score = row["score"]
        return (
            row["user_id"] == owner["user_id"] and row["tenant_id"] == owner["tenant_id"]
            and row["deleted"] is False
            and type(row["version"]) is int and row["version"] > 0
            and type(row["vector_version"]) is int and row["version"] == row["vector_version"]
            and row["model_fingerprint"] == model_fingerprint
            and isinstance(row["memory_key"], str) and bool(re.fullmatch(KEY_PATTERN, row["memory_key"]))
            and isinstance(row["value"], str) and bool(row["value"].strip())
            and "\x00" not in row["value"]
            and type(score) in (int, float) and math.isfinite(score)
            and -1.000001 <= score <= 1.000001
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def context_memories(rows, owner, model_fingerprint):
    result = []
    for row in rows:
        if valid_match(row, owner, model_fingerprint):
            result.append({"memory_id": str(row["memory_id"]), "memory_key": row["memory_key"],
                           "value": row["value"], "version": row["version"], "score": float(row["score"])})
    return result
