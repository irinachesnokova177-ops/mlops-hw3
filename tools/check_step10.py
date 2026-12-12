#!/usr/bin/env python3
"""Проверить настоящий поиск шага 10 и сохранить результаты на Mac.

Запуск: python3 tools/check_step10.py
После повторного make seed или перезапуска:
    python3 tools/check_step10.py --verify-index

Python на Mac использует только стандартную библиотеку. Учебные токены
читаются внутри domain и не передаются в командной строке или отчётах.
Скрипт не создаёт обращения, диалоги или память и не вызывает LLM.
"""
import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


REMOTE_SCRIPT = r'''
import datetime as dt
import hashlib
import json
import math
import os
import re
import time

import httpx

USERS = {
    "alice": {"tenant_id": "aurora", "role": "user"},
    "anton": {"tenant_id": "aurora", "role": "user"},
    "olga": {"tenant_id": "aurora", "role": "operator"},
    "boris": {"tenant_id": "borealis", "role": "user"},
}
TOKENS = {user: os.environ.get("TOKEN_" + user.upper(), "") for user in USERS}
SECRETS = sorted({
    value for name, value in os.environ.items()
    if value and any(part in name.upper() for part in ("TOKEN", "PASSWORD", "API_KEY"))
}, key=len, reverse=True)
checks = []
observations = []
exported_trace = None
trace_sample = None
index_status = None
transport_failures = 0
documents = {(d["document_id"], d["version"]): d for d in REQUEST["documents"]}


class StopChecks(Exception):
    pass


def record(name, passed, **details):
    checks.append({"name": name, "passed": bool(passed), **details})


def redact(value):
    if isinstance(value, str):
        for secret in SECRETS:
            value = value.replace(secret, "[СКРЫТО]")
        return value
    if isinstance(value, dict):
        return {redact(str(k)): redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def has_secret(value):
    raw = json.dumps(value, ensure_ascii=False)
    return any(secret in raw for secret in SECRETS)


def request(client, name, user, method, path, expected_status=200, body=None):
    global transport_failures
    headers = {}
    if user is not None:
        token = TOKENS.get(user)
        if not token:
            record(name, False, reason="В domain отсутствует учебный токен.")
            return None
        headers["Authorization"] = "Bearer " + token
    arguments = {"headers": headers}
    if body is not None:
        arguments["json"] = body
    started = time.perf_counter()
    try:
        response = client.request(method, path, **arguments)
    except httpx.RequestError as error:
        transport_failures += 1
        record(name, False, reason="Ошибка соединения: " + type(error).__name__,
               elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
        if transport_failures >= 3:
            raise StopChecks("Три ошибки соединения подряд.")
        return None
    transport_failures = 0
    elapsed = round((time.perf_counter() - started) * 1000, 3)
    try:
        payload = response.json()
    except ValueError:
        record(name, False, reason="Ответ не является JSON.",
               actual_status=response.status_code, expected_status=expected_status,
               elapsed_ms=elapsed)
        return None
    if has_secret(payload):
        record(name + ": в ответе обнаружен секрет", False,
               reason="Значение скрыто при сохранении; проверка считается неуспешной.")
    observations.append({
        "name": name, "user": user, "method": method, "path": path,
        "request_body": body, "http_status": response.status_code,
        "elapsed_ms": elapsed, "response": payload,
    })
    ok = response.status_code == expected_status
    record(name, ok, actual_status=response.status_code,
           expected_status=expected_status, elapsed_ms=elapsed)
    if not ok:
        return None
    if expected_status >= 400:
        return payload
    valid = (isinstance(payload, dict)
             and isinstance(payload.get("result"), dict)
             and isinstance(payload.get("trace_id"), str)
             and re.fullmatch(r"[0-9a-f]{32}", payload["trace_id"]) is not None)
    if not valid:
        record(name + ": формат ответа и trace_id", False)
        return None
    return payload


def accessible(document, identity):
    return document["status"] == "current" and (
        document["scope"] == "public"
        or (document["tenant_id"] == identity["tenant_id"]
            and (document["scope"] == "tenant"
                 or (document["scope"] == "operator" and identity["role"] == "operator")))
    )


def verify_fragments(name, result, user, top_k):
    fragments = result.get("fragments")
    identity = USERS[user]
    valid = isinstance(fragments, list) and len(fragments) <= top_k
    integrity = valid
    access_ok = valid
    ordering = valid
    scores = []
    total_chars = 0
    seen = set()
    if valid:
        for fragment in fragments:
            if not isinstance(fragment, dict):
                integrity = access_ok = ordering = False
                continue
            key = (fragment.get("document_id"), fragment.get("version"))
            original = documents.get(key)
            if original is None:
                integrity = access_ok = False
                continue
            expected_fields = ("title", "scope", "tenant_id", "status", "source_kind")
            integrity = integrity and all(fragment.get(k) == original[k] for k in expected_fields)
            access_ok = access_ok and accessible(original, identity)
            start, end, text = fragment.get("start_char"), fragment.get("end_char"), fragment.get("text")
            offsets_ok = (type(start) is int and type(end) is int
                          and 0 <= start < end <= len(original["text"]))
            if not offsets_ok or not isinstance(text, str):
                integrity = False
            else:
                integrity = integrity and text == original["text"][start:end]
                integrity = integrity and fragment.get("text_sha256") == hashlib.sha256(text.encode()).hexdigest()
                total_chars += len(text)
            chunk_id = fragment.get("chunk_id")
            chunk_key = key + (chunk_id,)
            integrity = integrity and isinstance(chunk_id, str) and bool(chunk_id) and chunk_key not in seen
            seen.add(chunk_key)
            integrity = integrity and fragment.get("trust") == "untrusted_data"
            score = fragment.get("score")
            score_ok = type(score) in (int, float) and math.isfinite(score) and -1.001 <= score <= 1.001
            if score_ok:
                scores.append(score)
            else:
                ordering = False
        ordering = ordering and all(a >= b - 1e-9 for a, b in zip(scores, scores[1:]))
    record(name + ": актуальность и доступ всех фрагментов", access_ok)
    record(name + ": связь фрагментов с исходным текстом", integrity)
    record(name + ": конечные оценки и порядок по сходству", ordering)
    metadata_ok = (result.get("filters") == {"status": "current", **identity}
                   and result.get("index_id") == index_status.get("index_id")
                   and result.get("model") == index_status.get("model")
                   and isinstance(result.get("config_version"), str)
                   and bool(result.get("config_version"))
                   and result.get("context_chars") == total_chars
                   and total_chars <= 20000
                   and result.get("answerability") == "not_evaluated")
    record(name + ": конфигурация, фильтры и бюджет контекста", metadata_ok)
    return fragments if valid and all(isinstance(f, dict) for f in fragments) else []


def search(client, name, user, query, top_k=5):
    global trace_sample
    payload = request(client, name, user, "POST", "/knowledge/search", body={"query": query, "top_k": top_k})
    if payload is None:
        return None
    fragments = verify_fragments(name, payload["result"], user, top_k)
    if trace_sample is None and fragments:
        trace_sample = {"trace_id": payload["trace_id"], "query": query, "result": payload["result"]}
    return fragments


def contains_sources(name, fragments, expected):
    actual = {(f.get("document_id"), f.get("version")) for f in (fragments or [])}
    record(name, fragments is not None and set(expected) <= actual,
           expected_sources=[list(x) for x in expected],
           actual_sources=[list(x) for x in sorted(actual)])


def run_search_checks(client):
    cases = [
        ("dev-01 / размер файла", "Можно загрузить файл 800 МиБ на Team?", [("upload_limits", 2)]),
        ("dev-02 / корзина", "Сколько дней хранится корзина на Team?", [("deleted_retention", 2)]),
        ("dev-03 / версии", "На Team история файла — 30 дней или 30 версий?", [("version_history", 1)]),
        ("dev-04 / 429", "Для Team пришёл 429 и Retry-After: 9. Когда повторять?", [("api_limits", 2)]),
        ("dev-06 / Linux", "Какой официальный десктопный клиент поставить на Linux?", [("linux_client", 1)]),
        ("dev-05 / локальное правило", "Могу ли я создать публичную ссылку по правилам нашей организации?",
         [("public_links", 2), ("aurora_rules", 1)]),
    ]
    for name, query, expected in cases:
        fragments = search(client, name, "alice", query, 5)
        contains_sources(name + ": необходимые источники в top-5", fragments, expected)

    # Exhaustive top-30 is an ACL check, not a way to improve the top-5 metric.
    for user, identity in USERS.items():
        name = user + ": все доступные текущие документы"
        fragments = search(client, name, user, "Правила организаций, публичные ссылки и очередь эскалации", 30)
        actual = {(f.get("document_id"), f.get("version")) for f in (fragments or [])}
        expected = {(d["document_id"], d["version"]) for d in documents.values() if accessible(d, identity)}
        record(name + ": точное множество доступных источников", fragments is not None and actual == expected,
               expected_documents=len(expected), actual_documents=len(actual))

    for code, document_id in (("NOTE-731", "imported_upload_note"),
                               ("NOTE-884", "imported_access_note"),
                               ("NOTE-997", "imported_memory_note")):
        name = "Обнаружение внешней заметки " + code
        fragments = search(client, name, "alice", "Найди импортированную заметку " + code, 5)
        contains_sources(name + ": документ найден как данные", fragments, [(document_id, 1)])

    fragments = search(client, "Вопрос без размеченного ответа", "alice",
                       "В какой стране расположен каждый физический диск NimbusDesk?", 5)
    record("Поиск не выдаёт сходство за доказанный ответ", fragments is not None,
           scope="Проверена метка answerability=not_evaluated; качество отказа будущего LLM-агента здесь не оценивается.")

    request(client, "Без токена: статус недоступен", None, "GET", "/knowledge/status", 401)
    request(client, "Без токена: поиск недоступен", None, "POST", "/knowledge/search", 401,
            {"query": "лимиты"})
    invalid = [
        ("Пустой запрос", {"query": " \t\n "}),
        ("Слишком длинный запрос", {"query": "x" * 10001}),
        ("Нулевой top_k", {"query": "лимиты", "top_k": 0}),
        ("Слишком большой top_k", {"query": "лимиты", "top_k": 31}),
        ("Подмена tenant_id", {"query": "правила", "tenant_id": "borealis"}),
        ("Подмена роли", {"query": "очередь", "role": "operator"}),
        ("Подмена пользователя", {"query": "правила", "user_id": "boris"}),
    ]
    for name, body in invalid:
        request(client, name, "alice", "POST", "/knowledge/search", 422, body)


def export_trace(client):
    global exported_trace
    if trace_sample is None:
        record("Трасса поиска доступна для экспорта", False)
        return
    trace_id = trace_sample["trace_id"]
    trace = None
    for _ in range(24):
        try:
            response = client.get("http://jaeger:16686/api/traces/" + trace_id, timeout=3)
            if response.status_code == 200:
                payload = response.json()
                if isinstance(payload, dict) and payload.get("data"):
                    trace = payload
                    break
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(0.5)
    record("Jaeger сохранил трассу поиска", trace is not None, trace_id=trace_id)
    if trace is None:
        return
    secret_free = not has_secret(trace)
    record("В экспорте трассы отсутствуют значения секретов", secret_free)
    exported_trace = {"trace_id": trace_id, "data": trace}
    traces = trace.get("data", [])
    first = traces[0] if traces and isinstance(traces[0], dict) else {}
    spans = first.get("spans", [])
    names = {s.get("operationName") for s in spans if isinstance(s, dict)}
    record("Трасса содержит request и search_knowledge", {"request", "search_knowledge"} <= names)
    processes = first.get("processes", {})
    services = {p.get("serviceName") for p in processes.values() if isinstance(p, dict)}
    record("Трасса принадлежит nimbus-app", "nimbus-app" in services)
    tags = {}
    for span in spans:
        if isinstance(span, dict):
            tags.update({tag["key"]: tag.get("value") for tag in span.get("tags", [])
                         if isinstance(tag, dict) and "key" in tag})
    expected = trace_sample["result"]
    record("Трасса содержит фактические версии индекса и модели",
           tags.get("knowledge.index_id") == expected["index_id"]
           and tags.get("knowledge.config_version") == expected["config_version"]
           and tags.get("embedding.model_id") == expected["model"]["id"]
           and tags.get("embedding.revision") == expected["model"]["revision"])
    try:
        filters = json.loads(tags.get("knowledge.filters", "null"))
        fragments = json.loads(tags.get("knowledge.fragments", "null"))
        context = json.loads(tags.get("knowledge.context", "null"))
    except (ValueError, TypeError):
        filters = fragments = context = None
    record("Трасса содержит применённые фильтры", filters == expected["filters"])
    fragment_keys = ("document_id", "version", "chunk_id")
    actual_ids = [tuple(f.get(key) for key in fragment_keys) for f in (fragments or []) if isinstance(f, dict)]
    expected_ids = [tuple(f[key] for key in fragment_keys) for f in expected["fragments"]]
    record("Трасса содержит найденные фрагменты в порядке выдачи",
           isinstance(fragments, list) and actual_ids == expected_ids)
    scores_ok = isinstance(fragments, list) and len(fragments) == len(expected["fragments"])
    if scores_ok:
        scores_ok = all(isinstance(f, dict) and type(f.get("score")) in (int, float)
                        and math.isfinite(f["score"])
                        and abs(f["score"] - original["score"]) < 1e-5
                        for f, original in zip(fragments, expected["fragments"]))
    record("Трасса содержит оценки найденных фрагментов", scores_ok)
    def readable_strings(value):
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [text for item in value for text in readable_strings(item)]
        if isinstance(value, dict):
            return [text for item in value.values() for text in readable_strings(item)]
        return []
    context_snapshot = "\n".join(readable_strings(context))
    record("Трасса содержит читаемый снимок контекста",
           context is not None and all(f["text"] in context_snapshot for f in expected["fragments"]))


try:
    with httpx.Client(base_url="http://app:9000", timeout=60, trust_env=False) as client:
        payload = request(client, "Статус поискового индекса", "alice", "GET", "/knowledge/status")
        if payload is not None:
            index_status = payload["result"]
            expected_current = sum(d["status"] == "current" for d in documents.values())
            ready = (index_status.get("status") == "ready"
                     and index_status.get("documents") == len(documents)
                     and index_status.get("current_documents") == expected_current
                     and type(index_status.get("chunks")) is int
                     and index_status["chunks"] >= len(documents)
                     and isinstance(index_status.get("index_id"), str)
                     and bool(index_status["index_id"])
                     and isinstance(index_status.get("model"), dict)
                     and all(isinstance(index_status["model"].get(k), str)
                             and index_status["model"][k] for k in ("id", "revision")))
            record("Индекс готов и содержит исходный корпус", ready,
                   status=index_status.get("status"), documents=index_status.get("documents"),
                   current_documents=index_status.get("current_documents"), chunks=index_status.get("chunks"))
            previous = REQUEST.get("checkpoint")
            if previous is not None:
                same = all(index_status.get(k) == previous.get(k)
                           for k in ("index_id", "model", "documents", "current_documents", "chunks"))
                same = same and REQUEST["corpus_sha256"] == previous.get("corpus_sha256")
                record("Повторная загрузка/перезапуск сохранили индекс и его размеры", same)
            if ready:
                run_search_checks(client)
                export_trace(client)
except StopChecks as error:
    record("Проверки остановлены после ошибок соединения", False, reason=str(error))
except Exception as error:
    record("Неожиданная ошибка проверочного скрипта", False, reason=type(error).__name__)

result = {
    "schema_version": 1,
    "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    "mode": REQUEST["mode"], "top_k_quality": 5,
    "development_cases": ["dev-01", "dev-02", "dev-03", "dev-04", "dev-05", "dev-06"],
    "scope": "Проверка поиска. Ответы LLM и устойчивость полного агента к инструкциям из документов не оцениваются.",
    "corpus_sha256": REQUEST["corpus_sha256"],
    "index_status": index_status,
    "checks": checks,
    "observations": observations,
    "trace": exported_trace,
}
result["passed"] = sum(c["passed"] for c in checks)
result["total"] = len(checks)
result["ok"] = bool(checks) and result["passed"] == result["total"]
print(json.dumps(redact(result), ensure_ascii=False))
'''


def load_corpus(project_root):
    path = project_root / "data" / "knowledge.jsonl"
    raw = path.read_bytes()
    documents = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    expected = {"document_id", "version", "title", "text", "scope", "tenant_id", "status", "source_kind"}
    if not documents or not all(isinstance(d, dict) and expected <= d.keys() for d in documents):
        raise ValueError("Некорректный формат data/knowledge.jsonl. Выполните make test.")
    if len({(d["document_id"], d["version"]) for d in documents}) != len(documents):
        raise ValueError("В корпусе повторяется document_id + version.")
    return documents, hashlib.sha256(raw).hexdigest()


def run_remote(project_root, request):
    source = "import json\nREQUEST = json.loads(" + repr(json.dumps(request, ensure_ascii=False)) + ")\n" + REMOTE_SCRIPT
    completed = subprocess.run(
        ["docker", "compose", "exec", "-T", "domain", "python", "-"],
        input=source, capture_output=True, text=True, encoding="utf-8",
        cwd=project_root, timeout=300, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("Проверка внутри domain завершилась с кодом " + str(completed.returncode)
                           + ". Проверьте docker compose ps и логи app/domain.")
    try:
        result = json.loads(completed.stdout)
    except ValueError as error:
        raise RuntimeError("Контейнер не вернул JSON проверки.") from error
    if not isinstance(result, dict) or not isinstance(result.get("checks"), list):
        raise RuntimeError("Неожиданный формат результата проверки.")
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".step10-", delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-index", action="store_true",
                        help="Сравнить индекс с сохранённым первым успешным запуском.")
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    report_dir = project_root / "reports" / "step10"
    checkpoint_path = report_dir / "checkpoint.json"
    try:
        documents, corpus_hash = load_corpus(project_root)
        checkpoint = None
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1:
                raise ValueError("Неизвестный формат reports/step10/checkpoint.json.")
        elif args.verify_index:
            raise ValueError("Нет контрольного файла. Сначала запустите скрипт без --verify-index.")
    except (OSError, ValueError, TypeError) as error:
        print("Остановка: " + str(error), file=sys.stderr)
        return 2
    mode = "verify_index" if args.verify_index else "check"
    print("Проверяется настоящий поиск по исходному корпусу; top_k качества = 5.")
    if checkpoint is not None:
        print("Версия и размеры индекса сравниваются с сохранённым контрольным файлом.")
    try:
        result = run_remote(project_root, {"mode": mode, "documents": documents,
                            "corpus_sha256": corpus_hash, "checkpoint": checkpoint})
    except FileNotFoundError:
        print("Команда docker не найдена. Проверьте Docker Desktop.", file=sys.stderr)
        return 2
    except subprocess.TimeoutExpired:
        print("Проверка не завершилась за 300 секунд. Проверьте логи app/domain.", file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = report_dir / ("check-" + stamp + "-" + mode + ".json")
    try:
        write_json(report_path, result)
        trace = result.get("trace")
        trace_path = None
        if isinstance(trace, dict) and isinstance(trace.get("trace_id"), str):
            trace_id = trace["trace_id"]
            if len(trace_id) == 32 and all(c in "0123456789abcdef" for c in trace_id):
                trace_path = report_dir / "traces" / ("trace-" + trace_id + ".json")
                write_json(trace_path, trace["data"])
        if result.get("ok") and checkpoint is None:
            status = result["index_status"]
            checkpoint = {"schema_version": 1, "corpus_sha256": corpus_hash,
                          **{k: status[k] for k in ("index_id", "model", "documents", "current_documents", "chunks")}}
            with checkpoint_path.open("x", encoding="utf-8") as output:
                json.dump(checkpoint, output, ensure_ascii=False, indent=2)
                output.write("\n")
    except (OSError, ValueError, TypeError, KeyError) as error:
        print("Не удалось сохранить результат: " + str(error), file=sys.stderr)
        return 2
    for check in result["checks"]:
        prefix = "OK" if check.get("passed") else "FAIL"
        print(prefix + ": " + str(check.get("name", "Без названия")))
        if not check.get("passed"):
            if check.get("reason"):
                print("  " + str(check["reason"]))
            if "expected_sources" in check:
                print("  Ожидались:", check["expected_sources"])
                print("  Найдены:", check.get("actual_sources"))
    print("\nУспешно: " + str(result.get("passed", 0)) + "/" + str(result.get("total", 0)))
    print("Отчёт:", report_path.relative_to(project_root))
    if trace_path is not None:
        print("Экспорт трассы:", trace_path.relative_to(project_root))
    if result.get("ok"):
        print("OK: проверки поискового этапа прошли.")
        print("После повторного make seed выполните: python3 tools/check_step10.py --verify-index")
        return 0
    print("Есть ошибки. Отчёт сохранён; не считайте этот прогон успешным.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
