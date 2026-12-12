"""Shared experiment evidence: no paid APIs, inferred scores or hidden resets."""
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException as HTTPTransportError
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request
from uuid import uuid4
import zipfile

from chat import Client, ClientError, redact, sse_events, uuid_text


PROFILES = ("baseline", "candidate")
TERMINAL = ("completed", "failed", "cancelled")
LOCK_PATH = "config/experiment.lock.json"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def new_run_dir(root, kind, profile):
    if any(not isinstance(v, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", v) for v in (kind, profile)):
        raise ClientError("Недопустимый тип или профиль запуска.", code="configuration")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = Path(root) / "reports" / kind / (profile + "-" + stamp + "-" + uuid4().hex[:8])
    target.mkdir(parents=True, exist_ok=False)
    return target


def hardware_metadata():
    info = {"platform": platform.system(), "os_version": platform.mac_ver()[0] or platform.release(),
            "architecture": platform.machine(), "cpu": None, "memory_bytes": None,
            "gpu_peak_utilization": None, "process_peak_memory": None,
            "resource_limits": "Peak CPU/GPU/RAM use is not measured by this host client."}
    if platform.system() == "Darwin":
        for key, name in (("cpu", "machdep.cpu.brand_string"), ("memory_bytes", "hw.memsize")):
            try:
                result = subprocess.run(["sysctl", "-n", name], check=True, capture_output=True, text=True, timeout=5)
                value = result.stdout.strip()
                info[key] = int(value) if key == "memory_bytes" else value[:200]
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
    return info


def _source_paths(root):
    root = Path(root)
    paths = set()
    for directory in ("app", "tools", "tests", "tests_agent", "experiments"):
        base = root / directory
        if base.is_dir():
            for path in base.rglob("*"):
                if path.suffix in (".py", ".json", ".txt", ".md") and path.is_file() and "__pycache__" not in path.parts:
                    if path.name.endswith("install_manifest.json"):
                        continue
                    paths.add(path)
    for name in ("Makefile", "Dockerfile", ".dockerignore", "requirements.in", "requirements.txt", "requirements.search.txt",
                 "compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml", "compose.eval.yaml",
                 "config/ollama.json", "data/knowledge.jsonl", "data/service_state.json",
                 "data/cases_dev.jsonl", "data/cases_eval.jsonl", "data/cases_own.jsonl"):
        path = root / name
        if path.is_file():
            paths.add(path)
    for path in root.glob("*.md"):
        if path.is_file():
            paths.add(path)
    template = root / "reports/REPORT_TEMPLATE.md"
    if template.is_file():
        paths.add(template)
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ClientError("Исходники эксперимента должны быть обычными файлами проекта.", code="source_layout")
    return sorted(paths, key=lambda p: p.relative_to(root).as_posix())


def source_hashes(root):
    root = Path(root)
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in _source_paths(root)}


def _command(root, args, *, input_text=None):
    try:
        completed = subprocess.run(args, cwd=root, input=input_text, capture_output=True, text=True, check=True, timeout=30)
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        raise ClientError("Не удалось проверить образ работающего приложения. Выполните make up.", code="runtime_image") from None


def runtime_identity(root, hashes):
    container = _command(root, ["docker", "compose", "ps", "-q", "app"])
    if not re.fullmatch(r"[0-9a-f]{12,64}", container):
        raise ClientError("Приложение основного стенда не запущено. Выполните make up.", code="runtime_image")
    image = _command(root, ["docker", "inspect", "--format", "{{.Image}}", container])
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ClientError("Не определён точный образ приложения.", code="runtime_image")
    # Read only package files, never environment/config secrets. Explicit list
    # comes from the safe source inventory, not model/user arguments.
    script = """import hashlib,json,sys
from pathlib import Path
names=json.load(sys.stdin)
result={}
for name in names:
 p=Path('/srv')/name
 result[name]=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
print(json.dumps(result))
"""
    expected = {k: v for k, v in hashes.items() if k.startswith("app/")}
    raw = _command(root, ["docker", "compose", "exec", "-T", "app", "python", "-c", script],
                   input_text=json.dumps(list(expected)))
    try:
        actual = json.loads(raw)
    except ValueError:
        raise ClientError("Не удалось сверить исходники контейнера.", code="runtime_image") from None
    if actual != expected:
        raise ClientError("Исходники в контейнере отличаются от файлов проекта. Выполните make up перед фиксацией.", code="runtime_image")
    return {"image_id": image, "application_files_verified": len(expected)}


def freeze_protocol(root, *, new=False):
    root = Path(root).resolve()
    pointer = root / LOCK_PATH
    if pointer.exists() and not new:
        existing = require_protocol(root)
        print("Протокол уже зафиксирован: " + existing["protocol_id"])
        return existing
    hypothesis = json.loads((root / "experiments/hypothesis.json").read_text(encoding="utf-8"))
    if hypothesis.get("schema_version") != 1:
        raise ClientError("Неизвестный формат гипотезы.", code="protocol")
    hashes = source_hashes(root)
    required = ("data/cases_dev.jsonl", "data/cases_eval.jsonl", "data/cases_own.jsonl", "config/ollama.json",
                "experiments/SCORING.md", "experiments/load_mix.json", "compose.eval.yaml")
    if any(name not in hashes for name in required):
        raise ClientError("Не хватает файлов эксперимента или профиля модели.", code="protocol")
    client = Client(root, "alice")
    profiles = {}
    for name in PROFILES:
        result = client.json_request("/agent/config?profile=" + name)["result"]
        if result.get("profile") != name:
            raise ClientError("Приложение вернуло другой профиль.", code="protocol")
        profiles[name] = result
    if profiles["baseline"]["model_profile"] != profiles["candidate"]["model_profile"]:
        raise ClientError("Для сравнения требуется одинаковый профиль модели.", code="protocol")
    ignored = {"release_profile", "config_version", "prompt_version", "profile_spec_sha256", "prompt_sha256", "configuration_sha256"}
    left = {k: v for k, v in profiles["baseline"]["configuration"].items() if k not in ignored}
    right = {k: v for k, v in profiles["candidate"]["configuration"].items() if k not in ignored}
    if left != right:
        raise ClientError("Между профилями изменились параметры помимо объявленного изменения подсказки.", code="protocol")
    local = json.loads((root / "config/ollama.json").read_text(encoding="utf-8"))
    if local != profiles["baseline"]["model_profile"]:
        raise ClientError("Файл модели отличается от реально прочитанного контейнером.", code="protocol")
    image = runtime_identity(root, hashes)
    directory = new_run_dir(root, "experiment", "protocol")
    commit = None
    dirty = None
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        value = result.stdout.strip()
        if result.returncode == 0 and re.fullmatch(r"[0-9a-f]{40,64}", value):
            commit = value
            state = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"],
                                   cwd=root, capture_output=True, text=True, timeout=5)
            dirty = bool(state.stdout.strip()) if state.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    protocol = {"format": "nimbus-experiment-protocol-v1", "protocol_id": directory.name,
                "created_at": utc_now(), "hypothesis": hypothesis["hypothesis"],
                "single_change": hypothesis["single_change"], "development_sources": hypothesis["development_sources"],
                "evaluation_policy": hypothesis["evaluation_policy"], "protocol": hypothesis["protocol"],
                "criteria": hypothesis["criteria"], "decision_policy": hypothesis["decision_policy"],
                "source_hashes": hashes, "profiles": profiles, "model": local, "runtime": image,
                "hardware": hardware_metadata(), "git": {"commit": commit, "dirty": dirty},
                "source_archive": "source.zip"}
    archive = directory / "source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for relative in hashes:
            output.write(root / relative, arcname=relative)
    with zipfile.ZipFile(archive) as saved:
        if any(hashlib.sha256(saved.read(name)).hexdigest() != digest for name, digest in hashes.items()):
            raise ClientError("Исходники изменились во время фиксации. Повторите фиксацию после завершения изменений.", code="source_changed")
    protocol["source_archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    protocol["protocol_sha256"] = fingerprint(protocol)
    atomic_json(directory / "protocol.json", protocol)
    atomic_json(pointer, {"protocol_path": (directory / "protocol.json").relative_to(root).as_posix(),
                          "protocol_sha256": protocol["protocol_sha256"]})
    print("Гипотеза и критерии зафиксированы до итогового прогона.")
    print("Протокол: " + str((directory / "protocol.json").relative_to(root)))
    print("Исходники: " + str(archive.relative_to(root)))
    print("Настоящая модель при фиксации не вызывалась.")
    return protocol


def require_protocol(root):
    root = Path(root).resolve()
    try:
        pointer = json.loads((root / LOCK_PATH).read_text(encoding="utf-8"))
        relative = pointer["protocol_path"]
        if not isinstance(relative, str) or not re.fullmatch(r"reports/experiment/protocol-[A-Za-z0-9_-]+/protocol\.json", relative):
            raise ValueError("unsafe protocol path")
        path = root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("unsafe protocol file")
        protocol = json.loads(path.read_text(encoding="utf-8"))
        saved = protocol.get("protocol_sha256")
        if (protocol.get("format") != "nimbus-experiment-protocol-v1" or saved != pointer.get("protocol_sha256")
                or saved != fingerprint({k: v for k, v in protocol.items() if k != "protocol_sha256"})):
            raise ValueError("protocol checksum mismatch")
        if source_hashes(root) != protocol.get("source_hashes"):
            raise ClientError("После фиксации изменились исходники, данные или конфигурация. "
                              "Сохраните прежние результаты; для нового эксперимента выполните make experiment-freeze NEW=1.",
                              code="protocol_changed")
        return protocol
    except ClientError:
        raise
    except (OSError, ValueError, KeyError, TypeError):
        raise ClientError("Не найден проверяемый протокол. Сначала выполните make experiment-freeze.", code="protocol") from None


def verify_stack(protocol, metadata):
    if metadata.get("image_id") != protocol.get("runtime", {}).get("image_id"):
        raise ClientError("Образ оценочного стенда отличается от зафиксированного.", code="protocol_changed")
    if any(protocol.get("source_hashes", {}).get(name) != digest
           for name, digest in metadata.get("source_files", {}).items()):
        raise ClientError("Исходные данные шаблона отличаются от протокола.", code="protocol_changed")
    expected = protocol.get("model", {})
    actual = metadata.get("model_profile", {})
    keys = ("schema_version", "source", "model", "digest", "server_version", "num_ctx", "seed")
    if any(actual.get(key) != expected.get(key) for key in keys):
        raise ClientError("Модель оценочного стенда отличается от протокола.", code="protocol_changed")
    return True


def verify_server_profile(client, protocol, profile):
    if profile not in PROFILES:
        raise ClientError("Выберите baseline или candidate.", code="configuration")
    actual = client.json_request("/agent/config")["result"]
    expected = protocol["profiles"][profile]
    if (actual.get("profile") != profile or actual.get("config_version") != expected.get("config_version")
            or actual.get("configuration_sha256") != expected.get("configuration_sha256")
            or actual.get("model_profile") != expected.get("model_profile")):
        raise ClientError("Фактическая конфигурация приложения не совпадает с выбранной версией протокола.",
                          code="protocol_changed")
    return actual


def observe_ask(client, dialog_id, text, key):
    dialog_id = uuid_text(dialog_id)
    record = {"started_at_utc": utc_now(), "dialog_id": dialog_id, "text": text, "idempotency_key": key,
              "events": [], "done": None, "stored_request": None, "error": None, "http_status": None,
              "request_id": None, "trace_id": None, "state": "unknown", "terminal_reason": None,
              "answer_text": None, "config_version": None, "server_metrics": {},
              "client_ttft_seconds": None, "client_elapsed_seconds": None, "outcome_known": False,
              "delivery_complete": False, "success": False, "replayed": False}
    started = time.monotonic()
    try:
        with client.request("/dialogs/" + dialog_id + "/ask", {"text": text, "idempotency_key": key},
                            stream=True, timeout=900) as response:
            record["http_status"] = response.status
            if "text/event-stream" not in response.headers.get("Content-Type", ""):
                raise ClientError("Ожидался поток SSE.", code="protocol")
            for event, data in sse_events(response):
                elapsed = time.monotonic() - started
                record["events"].append({"event": event, "data": data, "client_seconds": elapsed})
                if event == "accepted":
                    record.update(request_id=data.get("request_id"), trace_id=data.get("trace_id"),
                                  config_version=data.get("config_version"), replayed=data.get("replayed", False))
                elif event == "delta":
                    fragment = data.get("text")
                    if not isinstance(fragment, str):
                        raise ClientError("Некорректный фрагмент ответа.", code="protocol")
                    if fragment.strip() and record["client_ttft_seconds"] is None:
                        record["client_ttft_seconds"] = elapsed
                elif event == "done":
                    record["done"] = data
                    record["delivery_complete"] = True
                elif event == "error":
                    record["error"] = data
                    record["request_id"] = record["request_id"] or data.get("request_id")
                elif event not in ("status", "proposal"):
                    raise ClientError("Неизвестное событие SSE.", code="protocol")
    except ClientError as error:
        record["error"] = {"code": error.code, "message": client.safe(str(error)), "http_status": error.status}
        record["http_status"] = error.status or record["http_status"]
        record["request_id"] = record["request_id"] or error.request_id
    except (OSError, URLError, TimeoutError, ValueError, HTTPTransportError) as error:
        record["error"] = {"code": "transport_error", "message": type(error).__name__}
    finally:
        record["client_elapsed_seconds"] = time.monotonic() - started
    if record["request_id"]:
        try:
            request_id = uuid_text(record["request_id"])
            for _ in range(5):
                stored = client.json_request("/requests/" + request_id)["result"]
                record["stored_request"] = stored
                if stored.get("state") in TERMINAL:
                    break
                time.sleep(0.1)
        except (ClientError, OSError, KeyError, TypeError) as error:
            record["state_read_error"] = type(error).__name__
    row = record["stored_request"] or record["done"]
    if isinstance(row, dict):
        record.update(state=row.get("state", "unknown"), terminal_reason=row.get("terminal_reason"),
                      trace_id=record["trace_id"] or row.get("trace_id"), config_version=row.get("config_version"),
                      answer_text=row.get("answer_text"), server_metrics=row.get("metrics") or {})
        record["outcome_known"] = record["state"] in TERMINAL
    elif record["http_status"] in (400, 401, 403, 404, 409, 422):
        record.update(state="rejected", terminal_reason=(record["error"] or {}).get("code"), outcome_known=True)
    record["success"] = record["state"] == "completed" and record["delivery_complete"] and record["error"] is None
    return redact(record, client.secrets)


def export_trace(client, trace_id, destination, jaeger_url):
    result = {"ok": False, "path": None, "document": None, "error": None}
    if not isinstance(trace_id, str) or not re.fullmatch(r"[0-9a-f]{32}", trace_id):
        result["error"] = "missing_trace_id"
        return result
    address = urlsplit(jaeger_url)
    if (address.scheme != "http" or address.hostname not in ("localhost", "127.0.0.1")
            or address.username or address.password or address.query or address.fragment
            or address.path not in ("", "/")):
        raise ClientError("Допустим только локальный Jaeger.", code="configuration")
    for _ in range(12):
        try:
            with client.opener.open(Request(jaeger_url.rstrip("/") + "/api/traces/" + trace_id), timeout=3) as response:
                raw = response.read(4 * 1024 * 1024 + 1)
            if len(raw) > 4 * 1024 * 1024:
                result["error"] = "trace_too_large"
                return result
            document = json.loads(raw)
            if document.get("data"):
                text = json.dumps(document, ensure_ascii=False)
                if any(secret in text for secret in client.secrets):
                    result["error"] = "secret_in_trace"
                    return result
                destination = Path(destination)
                # Accept either a filename or a directory, consistently for callers.
                path = destination if destination.suffix == ".json" else destination / ("trace-" + trace_id + ".json")
                atomic_json(path, document)
                return {"ok": True, "path": str(path), "document": document, "error": None}
        except HTTPError as error:
            if error.code != 404:
                break
        except (OSError, ValueError, URLError):
            break
        time.sleep(0.25)
    result["error"] = "trace_unavailable"
    return result
