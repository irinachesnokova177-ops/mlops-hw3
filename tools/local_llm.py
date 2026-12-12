"""Pin an already downloaded local Ollama model without generating any text.

Run this file on the Mac, not in Docker. Only /api/version, /api/tags and
/api/show are read. The CLI never installs software, downloads models, changes
.env, authenticates, or calls a cloud/generation endpoint. Python stdlib only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4


DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_CONTEXT = 16384
DEFAULT_SEED = 42
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_PROFILE_BYTES = 256 * 1024
REQUEST_TIMEOUT_SECONDS = 3.0
TOTAL_TIMEOUT_SECONDS = 12.0
REQUIRED_CAPABILITIES = {"completion", "tools"}


class ProfileError(Exception):
    """A controlled error whose message is safe to print to the student."""


def _invalid_constant(_value):
    raise ValueError("Non-finite number")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _json_loads(raw):
    try:
        return json.loads(raw, parse_constant=_invalid_constant, object_pairs_hook=_unique_object)
    except (UnicodeError, ValueError, RecursionError):
        raise ProfileError("Получен некорректный JSON; профиль не изменён.") from None


def _canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def normalize_host(value):
    """Accept a plain local HTTP origin; never follow user-supplied URLs out."""
    if not isinstance(value, str) or len(value) > 128:
        raise ProfileError("Адрес Ollama должен быть локальным HTTP-адресом.")
    try:
        parsed = urlsplit(value)
        host, port = parsed.hostname, parsed.port
        allowed = host == "localhost"
        if not allowed and host:
            allowed = ipaddress.ip_address(host).is_loopback
    except ValueError:
        allowed = False
        parsed = None
        port = None
    if (not allowed or parsed is None or parsed.scheme != "http"
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or (port is not None and not 1 <= port <= 65535)):
        raise ProfileError(
            "Разрешён только локальный HTTP-адрес Ollama, например " + DEFAULT_HOST
            + ". Логины, пароли, пути, облачные адреса и перенаправления не используются."
        )
    shown_host = "[" + host + "]" if ":" in host else host
    return "http://" + shown_host + (":" + str(port) if port is not None else "")


def validate_model(model):
    if (not isinstance(model, str) or len(model) > 256
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*:[A-Za-z0-9][A-Za-z0-9._-]*", model)
            or ".." in model or "//" in model):
        raise ProfileError(
            "Укажите имя модели с явным тегом, например qwen3:4b-instruct-2507-q4_K_M."
        )
    tag = model.rsplit(":", 1)[1].lower()
    if tag == "cloud" or tag.endswith("-cloud"):
        raise ProfileError("Облачная модель не подходит для бесплатного локального профиля.")
    return model


def normalize_digest(value):
    if isinstance(value, str):
        value = value.removeprefix("sha256:")
        if re.fullmatch(r"[0-9a-fA-F]{64}", value):
            return value.lower()
    raise ProfileError("Ollama не вернул полный SHA-256 digest модели. Короткого ID недостаточно.")


def validate_context(value):
    if type(value) is not int or not 4096 <= value <= 32768:
        raise ProfileError("Для этого учебного профиля --context должен быть целым числом от 4096 до 32768.")
    return value


def validate_seed(value):
    if type(value) is not int or not 0 <= value <= 2147483647:
        raise ProfileError("Seed должен быть целым числом от 0 до 2147483647.")
    return value


def _version(value):
    if not isinstance(value, str) or not re.fullmatch(r"v?\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?", value):
        raise ProfileError("Локальный сервер вернул некорректную версию Ollama.")
    return value


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProfileError("Локальный Ollama ответил перенаправлением; оно заблокировано.")


def fetch_json(host, endpoint, *, payload=None, deadline=None):
    """Read bounded metadata from the loopback server, bypassing proxy env."""
    if endpoint not in ("/api/version", "/api/tags", "/api/show"):
        raise ProfileError("Этот инструмент обращается только к метаданным Ollama.")
    host = normalize_host(host)
    if deadline is None:
        deadline = time.monotonic() + TOTAL_TIMEOUT_SECONDS
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ProfileError("Истекло время проверки локального Ollama.")
    data = _canonical_bytes(payload) if payload is not None else None
    request = Request(host + endpoint, data=data, headers={"Accept": "application/json"})
    if data is not None:
        request.add_header("Content-Type", "application/json")
    # No API key is read, even if the shell has LLM_API_KEY set.
    opener = build_opener(ProxyHandler({}), _NoRedirects())
    try:
        with opener.open(request, timeout=min(REQUEST_TIMEOUT_SECONDS, remaining)) as response:
            if response.status != 200:
                raise ProfileError("Локальный Ollama вернул HTTP " + str(response.status) + ".")
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                raise ProfileError("Локальный адрес вернул не JSON API Ollama.")
            size = response.headers.get("Content-Length")
            if size is not None:
                try:
                    declared = int(size)
                except ValueError:
                    raise ProfileError("Некорректный размер ответа Ollama.") from None
                if declared < 0 or declared > MAX_RESPONSE_BYTES:
                    raise ProfileError("Ответ с метаданными Ollama превышает установленный размер.")
            reader = getattr(response, "read1", response.read)
            chunks, received = [], 0
            while True:
                if time.monotonic() >= deadline:
                    raise ProfileError("Истекло время проверки локального Ollama.")
                block = reader(min(16384, MAX_RESPONSE_BYTES + 1 - received))
                if not block:
                    break
                received += len(block)
                if received > MAX_RESPONSE_BYTES:
                    raise ProfileError("Ответ с метаданными Ollama превышает установленный размер.")
                chunks.append(block)
            document = _json_loads(b"".join(chunks))
    except HTTPError as error:
        error.close()
        raise ProfileError("Локальный Ollama вернул HTTP " + str(error.code) + ".") from None
    except (URLError, socket.timeout, TimeoutError, OSError):
        raise ProfileError(
            "Не удалось прочитать локальный Ollama. Откройте приложение Ollama и проверьте его адрес."
        ) from None
    if not isinstance(document, dict) or "error" in document:
        raise ProfileError("Ollama вернул ошибку или неожиданный формат метаданных.")
    return document


def _reject_remote(document):
    if any(document.get(name) for name in ("remote_model", "remote_host", "remote_url")):
        raise ProfileError("Эта модель перенаправляет запросы в облако; нужен локально загруженный вариант.")


def _safe_show_metadata(show):
    """Keep technical fields only; exclude templates, prompts and local paths."""
    raw_details = show.get("details")
    if not isinstance(raw_details, dict):
        raise ProfileError("В метаданных Ollama отсутствуют сведения о формате модели.")
    details = {}
    for key in ("format", "family", "parameter_size", "quantization_level"):
        value = raw_details.get(key)
        if value is not None:
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9 ._-]{1,80}", value):
                raise ProfileError("Некорректное описание формата модели Ollama.")
            details[key] = value
    capabilities = show.get("capabilities")
    if (not isinstance(capabilities, list) or len(capabilities) > 32
            or any(not isinstance(item, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", item)
                   for item in capabilities)):
        raise ProfileError("Ollama не сообщил поддерживаемые возможности модели.")
    if not REQUIRED_CAPABILITIES.issubset(capabilities):
        raise ProfileError("Модель должна поддерживать completion и tools. Выберите модель с вызовом функций.")
    info = show.get("model_info")
    if not isinstance(info, dict):
        raise ProfileError("Ollama не сообщил размер контекста модели.")
    architecture = info.get("general.architecture")
    if not isinstance(architecture, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", architecture):
        raise ProfileError("Ollama не сообщил архитектуру модели.")
    context = info.get(architecture + ".context_length")
    if type(context) is not int or context < 1:
        raise ProfileError("Ollama не сообщил корректный максимальный контекст модели.")
    safe_info = {"general.architecture": architecture, architecture + ".context_length": context}
    for suffix in ("block_count", "embedding_length", "attention.head_count", "attention.head_count_kv"):
        value = info.get(architecture + "." + suffix)
        if type(value) is int and value >= 0:
            safe_info[architecture + "." + suffix] = value
    metadata = {"capabilities": sorted(set(capabilities)), "details": details, "model_info": safe_info}
    thinking = show.get("thinking")
    if isinstance(thinking, dict):
        values = thinking.get("values")
        default = thinking.get("default")
        valid_value = lambda value: type(value) is bool or (
            isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,19}", value))
        if (isinstance(values, list) and len(values) <= 16 and all(valid_value(value) for value in values)
                and valid_value(default)):
            metadata["thinking"] = {"values": values, "default": default}
    return metadata, context


def _select_model(tags, model):
    if not isinstance(tags, list) or len(tags) > 10000:
        raise ProfileError("Локальный Ollama вернул некорректный список моделей.")
    matches = [item for item in tags if isinstance(item, dict)
               and (item.get("name") == model or item.get("model") == model)]
    if not matches:
        raise ProfileError(
            "Модель ещё не загружена в этот Ollama. Сначала выполните в терминале: ollama pull " + model
        )
    if len(matches) != 1:
        raise ProfileError("Ollama вернул неоднозначный список моделей; профиль не создан.")
    selected = matches[0]
    _reject_remote(selected)
    digest = normalize_digest(selected.get("digest"))
    size = selected.get("size")
    if type(size) is not int or size <= 0:
        raise ProfileError("Ollama не подтвердил размер локально загруженной модели.")
    return digest, size


def inspect_model(host, model, num_ctx):
    host, model = normalize_host(host), validate_model(model)
    validate_context(num_ctx)
    deadline = time.monotonic() + TOTAL_TIMEOUT_SECONDS
    version = _version(fetch_json(host, "/api/version", deadline=deadline).get("version"))
    tags = fetch_json(host, "/api/tags", deadline=deadline).get("models")
    digest, size = _select_model(tags, model)
    show = fetch_json(host, "/api/show", payload={"model": model, "verbose": False}, deadline=deadline)
    _reject_remote(show)
    show_metadata, model_context = _safe_show_metadata(show)
    if num_ctx > model_context:
        raise ProfileError("Запрошенный контекст превышает максимальный контекст выбранной модели.")
    # A separate terminal could finish a pull during /api/show. Do not pin
    # metadata from one model version together with the digest of another.
    confirmation = fetch_json(host, "/api/tags", deadline=deadline).get("models")
    if _select_model(confirmation, model) != (digest, size):
        raise ProfileError("Модель изменилась во время проверки. Дождитесь завершения загрузки и повторите команду.")
    return {
        "model": model,
        "digest": digest,
        "server_version": version,
        "metadata": {
            "size_bytes": size,
            "capabilities": show_metadata["capabilities"],
            "details": show_metadata["details"],
            "model_context_length": model_context,
            "show_sha256": hashlib.sha256(_canonical_bytes(show)).hexdigest(),
            "show_metadata": show_metadata,
        },
    }


def hardware_metadata():
    """Record capacity, never usernames, hostnames, serial numbers or paths."""
    system = platform.system()
    result = {"system": system, "machine": platform.machine(), "os_version": None,
              "memory_bytes": None, "chip": None}
    if system == "Darwin":
        result["os_version"] = platform.mac_ver()[0] or None
        for name, key in (("hw.memsize", "memory_bytes"), ("machdep.cpu.brand_string", "chip")):
            try:
                value = subprocess.run(["/usr/sbin/sysctl", "-n", name], check=True,
                                       capture_output=True, text=True, timeout=2).stdout.strip()
                if key == "memory_bytes":
                    result[key] = int(value) if value.isdecimal() and int(value) > 0 else None
                elif re.fullmatch(r"[A-Za-z0-9 ()@.+_-]{1,120}", value):
                    result[key] = value
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return result


def _ensure_directory(root, relative):
    current = root
    for component in Path(relative).parts:
        current = current / component
        if current.is_symlink():
            raise ProfileError("Папка профиля или отчёта является символической ссылкой; запись остановлена.")
        current.mkdir(exist_ok=True)
        if not current.is_dir():
            raise ProfileError("На месте папки профиля находится файл.")
    return current


def _atomic_json(path, document):
    if path.is_symlink():
        raise ProfileError("Файл профиля является символической ссылкой; запись остановлена.")
    raw = (json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    if len(raw) > MAX_PROFILE_BYTES:
        raise ProfileError("Профиль превышает допустимый размер.")
    fd, temporary_name = tempfile.mkstemp(prefix=".ollama-profile-", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        # This profile deliberately contains no secrets; Docker's user 10001
        # must be able to read it through a read-only bind mount.
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def configure(root, *, model, num_ctx=DEFAULT_CONTEXT, seed=DEFAULT_SEED, host=DEFAULT_HOST):
    root = Path(root).resolve()
    validate_seed(seed)
    observed = inspect_model(host, model, num_ctx)
    timestamp = datetime.now(timezone.utc)
    profile = {
        "schema_version": 1,
        "source": "ollama_local",
        "model": observed["model"],
        "digest": observed["digest"],
        "num_ctx": num_ctx,
        "seed": seed,
        "server_version": observed["server_version"],
        "configured_at": timestamp.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "host_base_url": normalize_host(host),
        "metadata": observed["metadata"],
        "hardware": hardware_metadata(),
    }
    config_dir = _ensure_directory(root, "config")
    report_dir = _ensure_directory(root, "reports/step11")
    snapshot = report_dir / ("model-profile-" + timestamp.strftime("%Y%m%dT%H%M%S%fZ")
                             + "-" + uuid4().hex[:8] + ".json")
    # Save evidence before activating the profile. A failed snapshot write
    # leaves the previously active configuration intact.
    _atomic_json(snapshot, profile)
    _atomic_json(config_dir / "ollama.json", profile)
    return profile, snapshot


def load_profile(root):
    path = Path(root) / "config/ollama.json"
    if path.is_symlink() or path.parent.is_symlink():
        raise ProfileError("Профиль или его папка является символической ссылкой; чтение остановлено.")
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_PROFILE_BYTES + 1)
    except FileNotFoundError:
        raise ProfileError("Профиль config/ollama.json ещё не создан. Сначала выполните configure.") from None
    if len(raw) > MAX_PROFILE_BYTES:
        raise ProfileError("Файл config/ollama.json превышает допустимый размер.")
    profile = _json_loads(raw)
    if (not isinstance(profile, dict) or type(profile.get("schema_version")) is not int
            or profile["schema_version"] != 1 or profile.get("source") != "ollama_local"):
        raise ProfileError("Файл config/ollama.json не является локальным профилем этого этапа.")
    validate_model(profile.get("model"))
    normalize_digest(profile.get("digest"))
    validate_context(profile.get("num_ctx"))
    validate_seed(profile.get("seed"))
    _version(profile.get("server_version"))
    normalize_host(profile.get("host_base_url"))
    return profile


def check(root, *, host=None):
    profile = load_profile(root)
    observed = inspect_model(host or profile["host_base_url"], profile["model"], profile["num_ctx"])
    if observed["digest"] != normalize_digest(profile["digest"]):
        raise ProfileError(
            "Digest модели изменился. Текущая модель отличается от зафиксированной; "
            "не запускайте сравнение версий до восстановления модели или осознанного нового configure."
        )
    if observed["server_version"] != profile["server_version"]:
        raise ProfileError(
            "Версия Ollama изменилась. Перед новым экспериментом зафиксируйте окружение через configure "
            "и повторите обе сравниваемые версии в одинаковом окружении."
        )
    return profile, observed


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description="Настройка настоящей локальной LLM без платных API и генерации.")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("configure", help="Зафиксировать уже загруженную локальную модель")
    create.add_argument("--model", required=True, help="Полное имя с тегом; модель нужно скачать заранее")
    create.add_argument("--context", type=int, default=DEFAULT_CONTEXT, help="Контекст на вызов, по умолчанию 16384")
    create.add_argument("--seed", type=int, default=DEFAULT_SEED)
    create.add_argument("--host", default=DEFAULT_HOST, help="Локальный адрес Ollama на Mac")
    verify = commands.add_parser("check", help="Проверить digest и версию без генерации")
    verify.add_argument("--host", default=None, help="Локальный адрес; по умолчанию берётся из профиля")
    args = parser.parse_args(argv)
    project_root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        if args.command == "configure":
            profile, snapshot = configure(project_root, model=args.model, num_ctx=args.context,
                                          seed=args.seed, host=args.host)
            print("Профиль сохранён: config/ollama.json")
            print("Снимок окружения: " + str(snapshot.relative_to(project_root.resolve())))
        else:
            profile, _observed = check(project_root, host=args.host)
            print("OK: локальная модель, полный digest, capabilities и версия Ollama совпадают с профилем.")
        print("Модель: " + profile["model"])
        print("Digest: " + profile["digest"])
        print("Ollama: " + profile["server_version"])
        print("Контекст: " + str(profile["num_ctx"]) + "; seed: " + str(profile["seed"]))
        if profile["num_ctx"] < 8192:
            print("Контекст меньше 8192: проверьте, что настройки агента оставляют место для истории, поиска и ответа.")
        print("Генерация и загрузка модели не запускались; проверены только локальные метаданные.")
        return 0
    except ProfileError as error:
        print("Ошибка: " + str(error), file=sys.stderr)
        return 1
    except OSError:
        print("Ошибка: не удалось прочитать или сохранить локальные файлы профиля.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
