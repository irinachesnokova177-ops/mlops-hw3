#!/usr/bin/env python3
"""Проверка API памяти и настоящего локального поиска; без вызовов LLM.

Создаёт только факты с уникальным префиксом текущего запуска и удаляет их
в finally. Чужие факты, диалоги, корпус и обращения не изменяются.
"""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request
from uuid import uuid4

from chat import BASE_URL, Client, ClientError


def main(*, root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    marker = uuid4().hex[:16]
    key = "check12_" + marker + "_client_os"
    path = "/memories/" + key
    report_path = root / "reports" / "step12" / ("check-" + run_id + ".json")
    report = {"format": "nimbus-step12-memory-v1", "run_id": run_id,
              "scope": "memory API + local semantic embeddings; no LLM; development smoke",
              "test_memory_key": key, "checks": [], "observations": [], "trace_exports": []}
    client = Client(root, "alice")
    may_cleanup = False
    saved = False

    def check(name, condition):
        ok = bool(condition)
        report["checks"].append({"name": name, "ok": ok})
        print(("OK: " if ok else "FAIL: ") + name, flush=True)
        return ok

    def observe(label, response):
        report["observations"].append({"label": label, "response": response})
        return response["result"]

    def expect_http(who, target, status, body=None, *, method=None):
        try:
            who.json_request(target, body, method=method, timeout=90)
        except ClientError as error:
            return error.status == status
        return False

    def search(label, query):
        response = client.json_request("/memories/search", {"query": query, "top_k": 5}, timeout=90)
        result = observe(label, response)
        rows = result.get("memories", [])
        check(label + ": конечные оценки сходства", isinstance(rows, list) and all(
            isinstance(row, dict) and type(row.get("score")) in (int, float)
            and math.isfinite(row["score"]) for row in rows))
        return response, rows

    def export_trace(response):
        trace_id = response.get("trace_id")
        if not check("Поиск вернул идентификатор трассы", isinstance(trace_id, str) and
                     re.fullmatch(r"[0-9a-f]{32}", trace_id)):
            return
        exported = None
        for _ in range(15):
            try:
                with client.opener.open(Request("http://127.0.0.1:16686/api/traces/" + trace_id), timeout=3) as res:
                    raw = res.read(4 * 1024 * 1024 + 1)
                if len(raw) > 4 * 1024 * 1024:
                    raise ClientError("Экспорт трассы слишком велик.", code="trace_limit")
                document = json.loads(raw)
                if document.get("data"):
                    exported = document
                    break
            except HTTPError as error:
                if error.code != 404:
                    break
            time.sleep(0.3)
        if not check("Jaeger сохранил трассу поиска памяти", exported is not None):
            return
        raw_text = json.dumps(exported, ensure_ascii=False)
        safe = check("В трассе отсутствуют значения секретов", all(secret not in raw_text for secret in client.secrets))
        operations = {span["operationName"] for trace in exported["data"] for span in trace["spans"]}
        check("Трасса содержит этап memory.search", "memory.search" in operations)
        tags = {tag["key"]: tag.get("value") for trace in exported["data"] for span in trace["spans"]
                if span["operationName"] == "memory.search" for tag in span.get("tags", [])}
        check("Трасса содержит фильтры, модель и снимок памяти",
              {"memory.filters", "memory.model_fingerprint", "memory.context"} <= tags.keys())
        if safe:
            destination = root / "reports" / "step12" / "traces" / ("trace-" + trace_id + ".json")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(exported, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            report["trace_exports"].append({"trace_id": trace_id, "path": str(destination.relative_to(root))})
            print("Экспорт трассы: " + str(destination.relative_to(root)), flush=True)

    try:
        print("Проверяется память пользователя alice с уникальным учебным ключом.", flush=True)
        print("Используется локальная модель поиска. Языковая модель не вызывается.", flush=True)
        if not check("Ключ этого запуска ещё не существует", expect_http(client, path, 404)):
            raise ClientError("Учебный ключ уже существует; новый запуск создаст другой.", code="key_collision")
        may_cleanup = True
        old_value = "В учебной проверке " + marker + " предпочитаю инструкции для Linux."
        new_value = "В учебной проверке " + marker + " предпочитаю инструкции для macOS."
        first_payload = {"value": old_value, "expected_version": 0}
        first = observe("save", client.json_request(path, first_payload, method="PUT", timeout=90))
        check("Сохранены факт, стабильный ID и первая версия",
              first.get("memory_key") == key and first.get("value") == old_value
              and first.get("version") == 1 and first.get("deleted") is False
              and isinstance(first.get("memory_id"), str))
        record_id = first["memory_id"]
        replay = observe("save_replay", client.json_request(path, first_payload, method="PUT", timeout=90))
        check("Повтор сохранения не создаёт дубликат и новую версию",
              replay.get("memory_id") == record_id and replay.get("version") == first["version"])
        read = observe("get", client.json_request(path))
        check("Повторное чтение возвращает сохранённый факт", read.get("value") == old_value and read.get("memory_id") == record_id)
        listed = observe("list", client.json_request("/memories"))["memories"]
        check("В списке ровно одна активная запись этого запуска", len([m for m in listed if m.get("memory_key") == key]) == 1)
        response, rows = search("Смысловой поиск", "Какую операционную систему предпочитают для инструкций в проверке " + marker + "?")
        check("Смысловой поиск нашёл сохранённый факт в top-5", any(m.get("memory_id") == record_id and m.get("value") == old_value for m in rows))
        check("Поиск указал версию модели и версию состояния", bool(response["result"].get("model_fingerprint"))
              and type(response["result"].get("epoch")) is int)
        export_trace(response)

        for name in ("boris", "olga"):
            other = Client(root, name)
            check(name + ": чтение чужого ключа недоступно", expect_http(other, path, 404))
            check(name + ": изменение с чужой версией запрещено",
                  expect_http(other, path, 409, {"value": "Недопустимое изменение", "expected_version": first["version"]}, method="PUT"))
            other_result = observe(name + "_search", other.json_request("/memories/search",
                {"query": "инструкции для Linux " + marker, "top_k": 5}, timeout=90))
            check(name + ": поиск не возвращает память alice", all(m.get("memory_id") != record_id for m in other_result["memories"]))
        for extra in ("user_id", "tenant_id", "role"):
            check("Подмена " + extra + " отклоняется", expect_http(client, "/memories/search", 422,
                  {"query": "инструкции", "top_k": 5, extra: "boris"}))
        try:
            with client.opener.open(Request(BASE_URL + "/memories"), timeout=10):
                denied = False
        except HTTPError as error:
            denied = error.code == 401
        check("Без токена память недоступна", denied)

        changed = observe("update", client.json_request(path,
            {"value": new_value, "expected_version": first["version"]}, method="PUT", timeout=90))
        check("Обновление сохраняет ID и увеличивает версию", changed.get("memory_id") == record_id
              and changed.get("version") == first["version"] + 1 and changed.get("value") == new_value)
        replay_changed = observe("update_replay", client.json_request(path,
            {"value": new_value, "expected_version": first["version"]}, method="PUT", timeout=90))
        check("Повтор обновления возвращает ту же версию", replay_changed.get("version") == changed["version"])
        check("Устаревшая версия не перезаписывает новый факт", expect_http(client, path, 409,
              {"value": "Другое содержимое", "expected_version": first["version"]}, method="PUT"))
        _, rows = search("Поиск после изменения", "Предпочтения об операционной системе " + marker)
        relevant = [m for m in rows if m.get("memory_id") == record_id]
        check("Поиск использует новую версию и новое значение", relevant and
              all(m.get("version") == changed["version"] and m.get("value") == new_value for m in relevant))
        check("Старая версия этого факта отсутствует в выдаче", all(m.get("memory_id") != record_id
              or m.get("value") != old_value for m in rows))
        check("Удаление с устаревшей версией отклоняется", expect_http(client, path, 409,
              {"expected_version": first["version"]}, method="DELETE"))
        tombstone = observe("delete", client.json_request(path,
            {"expected_version": changed["version"]}, method="DELETE"))
        check("Удаление сохранено как новая версия без текста", tombstone.get("memory_id") == record_id
              and tombstone.get("deleted") is True and tombstone.get("value") is None
              and tombstone.get("version") == changed["version"] + 1)
        deleted_replay = observe("delete_replay", client.json_request(path,
            {"expected_version": changed["version"]}, method="DELETE"))
        check("Повтор удаления не меняет версию", deleted_replay.get("version") == tombstone["version"])
        deleted_read = observe("get_deleted", client.json_request(path))
        check("Источник истины подтверждает удаление", deleted_read.get("deleted") is True and deleted_read.get("value") is None)
        _, rows = search("Поиск после удаления", "Инструкции для macOS " + marker)
        check("Удалённый факт не появляется в поиске", all(m.get("memory_id") != record_id for m in rows))
        listed = observe("list_after_delete", client.json_request("/memories"))["memories"]
        check("Удалённый факт отсутствует в активном списке", all(m.get("memory_id") != record_id for m in listed))
    except (ClientError, OSError, ValueError, KeyError, TypeError) as error:
        check("Проверка завершилась без инфраструктурной ошибки", False)
        report["error"] = {"type": type(error).__name__, "message": client.safe(str(error))}
        print(client.safe(str(error)), file=sys.stderr)
    finally:
        if may_cleanup:
            try:
                current = client.json_request(path)["result"]
                if not current["deleted"]:
                    client.json_request(path, {"expected_version": current["version"]}, method="DELETE")
                report["cleanup"] = {"memory_key": key, "active_fact_removed": True}
            except ClientError as error:
                removed = error.status == 404
                report["cleanup"] = {"memory_key": key, "active_fact_removed": removed}
                if not removed:
                    check("Удаление учебного факта после проверки", False)
                    print("Учебный факт можно удалить: python3 tools/memory.py delete " + key, file=sys.stderr)
            except (OSError, ValueError, KeyError, TypeError):
                check("Удаление учебного факта после проверки", False)
                report["cleanup"] = {"memory_key": key, "active_fact_removed": False}
                print("Учебный факт можно удалить: python3 tools/memory.py delete " + key, file=sys.stderr)
        report["passed"] = sum(item["ok"] for item in report["checks"])
        report["total"] = len(report["checks"])
        saved = client.save_report(report_path, report)
        print("\nУспешно: " + str(report["passed"]) + "/" + str(report["total"]))
        if saved:
            print("Отчёт: " + str(report_path.relative_to(root)))
        print("Проверка использования памяти настоящей LLM выполняется отдельно в новом диалоге.")
    if not saved:
        return 2
    return 0 if report["checks"] and all(item["ok"] for item in report["checks"]) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ClientError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
