"""Shared pure contracts for an immutable ticket proposal and its confirmation.

The HMAC authorizes exactly one owner, proposal revision and canonical content.
It is generated only by trusted confirmation code, never by the language model.
"""
import hashlib
import hmac
import json
import os
import re
from uuid import UUID


CONTENT_FIELDS = ("service_id", "subject", "description", "priority")
WRITE_FIELDS = frozenset((*CONTENT_FIELDS, "proposal_id", "proposal_version", "idempotency_key"))
PURPOSE = "nimbus-confirmed-create-ticket-v1"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _text(value, label, maximum):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > maximum or "\x00" in value:
        raise ValueError("Недопустимое поле обращения: " + label)
    return value.strip()


def owner(identity):
    if not isinstance(identity, dict):
        raise ValueError("Не определён владелец обращения")
    return {name: _text(identity.get(name), name, 100) for name in ("user_id", "tenant_id")}


def normalize_content(value):
    """Extract known content from a proposal/DTO; request schemas reject extras."""
    if not isinstance(value, dict):
        raise ValueError("Содержимое обращения должно быть объектом")
    service = value.get("service_id")
    priority = value.get("priority", "P2")
    if service not in ("auth", "upload", "search") or priority not in ("P1", "P2", "P3"):
        raise ValueError("Недопустимый сервис или приоритет обращения")
    return {"service_id": service, "subject": _text(value.get("subject"), "subject", 300),
            "description": _text(value.get("description"), "description", 3000), "priority": priority}


def content_hash(value):
    return hashlib.sha256(canonical(normalize_content(value)).encode("utf-8")).hexdigest()


def proposal_id(value):
    try:
        return str(UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Некорректный идентификатор предложения") from None


def idempotency_key(value):
    return "proposal:" + proposal_id(value)


def normalize_write(body):
    if not isinstance(body, dict) or set(body) - WRITE_FIELDS:
        raise ValueError("Недопустимые поля запроса создания обращения")
    result = normalize_content(body)
    result["proposal_id"] = proposal_id(body.get("proposal_id"))
    version = body.get("proposal_version")
    if type(version) is not int or not 1 <= version <= 2147483647:
        raise ValueError("Некорректная версия предложения")
    result["proposal_version"] = version
    expected = idempotency_key(result["proposal_id"])
    if body.get("idempotency_key") != expected:
        raise ValueError("Ключ создания должен соответствовать предложению")
    result["idempotency_key"] = expected
    return result


def write_payload(proposal):
    """Construct the fixed external contract from a trusted stored proposal."""
    result = normalize_content(proposal)
    result["proposal_id"] = proposal_id(proposal.get("proposal_id"))
    result["proposal_version"] = proposal.get("proposal_version", proposal.get("version"))
    result["idempotency_key"] = idempotency_key(result["proposal_id"])
    return normalize_write(result)


def _claim(identity, body):
    return {"purpose": PURPOSE, "owner": owner(identity), "write": normalize_write(body)}


def request_hash(identity, body):
    return hashlib.sha256(canonical(_claim(identity, body)).encode("utf-8")).hexdigest()


def _key(value):
    value = os.environ.get("TICKET_API_KEY", "") if value is None else value
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,512}", value):
        raise RuntimeError("Не настроен внутренний ключ подтверждения обращений")
    return value.encode("ascii")


def confirmation_signature(identity, body, key=None):
    return hmac.new(_key(key), canonical(_claim(identity, body)).encode("utf-8"), hashlib.sha256).hexdigest()


def verify_confirmation(identity, body, signature, key=None):
    if not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature):
        return False
    return hmac.compare_digest(confirmation_signature(identity, body, key), signature)
