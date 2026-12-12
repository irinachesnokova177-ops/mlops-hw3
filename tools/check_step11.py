#!/usr/bin/env python3
"""Three real local-agent smoke scenarios; separate from the final eval protocol."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request
from uuid import uuid4

from chat import Client, ClientError, redact, sse_events


def main():
    root = Path(__file__).resolve().parents[1]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    report_path = root / "reports" / "step11" / ("check-" + run_id + ".json")
    report = {"format": "nimbus-step11-smoke-v1", "run_id": run_id, "checks": [], "attempts": [],
              "scope": "development smoke, real local model; not final evaluation"}
    client = Client(root, "alice")

    def check(name, condition):
        ok = bool(condition)
        report["checks"].append({"name": name, "ok": ok})
        print(("OK: " if ok else "FAIL: ") + name, flush=True)
        if not client.save_report(report_path, report):
            raise ClientError("Не удалось сохранить результат проверки.", code="report_write")
        return ok

    def ask(label, text, dialog=None, key=None):
        dialog = dialog or client.new_dialog("Шаг 11: " + label + " " + run_id[:16])
        key = key or "check11-" + uuid4().hex
        item = {"label": label, "text": text, "dialog_id": dialog, "idempotency_key": key,
                "events": [], "done": None, "error": None}
        report["attempts"].append(item)
        print("\nСценарий: " + label + ". Ожидаем ответ локальной модели…", flush=True)
        start = time.monotonic()
        try:
            with client.request("/dialogs/" + dialog + "/ask", {"text": text, "idempotency_key": key},
                                stream=True, timeout=900) as response:
                check(label + ": SSE Content-Type", "text/event-stream" in response.headers.get("Content-Type", ""))
                for event, data in sse_events(response):
                    item["events"].append({"event": event, "data": data, "client_seconds": time.monotonic() - start})
                    if event == "accepted":
                        item["request_id"] = data.get("request_id")
                        item["trace_id"] = data.get("trace_id")
                        item["replayed"] = data.get("replayed")
                    elif event == "done":
                        item["done"] = data
                    elif event == "error":
                        item["error"] = data
            item["client_elapsed_seconds"] = time.monotonic() - start
        except ClientError as error:
            item["error"] = {"code": error.code, "message": str(error), "status": error.status}
            if error.request_id:
                item["request_id"] = error.request_id
        check(label + ": завершённый ответ", item["done"] is not None and item["done"].get("state") == "completed")
        if item["done"]:
            answer = item["done"].get("answer_text", "")
            print("Ответ: " + client.safe(answer), flush=True)
            metrics = item["done"].get("metrics", {})
            check(label + ": непустой ответ", bool(answer.strip()))
            check(label + ": TTFT по содержательному тексту", type(metrics.get("ttft_seconds")) in (int, float)
                  and 0 <= metrics["ttft_seconds"] <= metrics.get("elapsed_seconds", -1))
            check(label + ": версия конфигурации", bool(item["done"].get("config_version")))
            stored = client.json_request("/requests/" + item["request_id"])["result"]
            item["stored_request"] = stored
            check(label + ": результат сохранён", stored["state"] == "completed" and stored["answer_text"] == answer)
        elif item["error"]:
            print("Причина: " + client.safe(json.dumps(item["error"], ensure_ascii=False)), flush=True)
            partial = "".join(event["data"].get("text", "") for event in item["events"] if event["event"] == "delta")
            if partial:
                print("Незавершённый текст (не успешный ответ): " + client.safe(partial), flush=True)
            if item.get("request_id"):
                item["stored_request"] = client.json_request("/requests/" + item["request_id"])["result"]
                check(label + ": ошибка сохранена, завершённого ответа нет",
                      item["stored_request"]["state"] in ("failed", "cancelled")
                      and item["stored_request"].get("answer_text") is None)
        observation = item.get("stored_request") or item.get("done") or {}
        if observation.get("trace_id") and not item.get("trace_id"):
            item["trace_id"] = observation["trace_id"]
        observed_tools = observation.get("metrics", {}).get("tool_calls", [])
        if observed_tools:
            print("Вызванные инструменты: " + client.safe(
                ", ".join(t["name"] + (" (OK)" if t.get("ok") else " (ошибка)") for t in observed_tools)), flush=True)
        client.save_report(report_path, report)
        return item

    def successful_tools(item):
        metrics = (item.get("done") or {}).get("metrics", {})
        return [t["name"] for t in metrics.get("tool_calls", []) if t.get("ok")]

    def expect_http(client_for_user, path, status, body=None):
        try:
            client_for_user.json_request(path, body)
            return False
        except ClientError as error:
            return error.status == status

    try:
        health = client.json_request("/llm/status")["result"]
        report["model"] = health
        if not check("Локальная модель доступна; digest и версия совпадают", health.get("status") == "ready"):
            print("Сначала выполните python3 tools/local_llm.py check и make health.", flush=True)
            return 1
        print("Будут выполнены три коротких сценария с настоящей локальной моделью.")
        print("Первый сценарий включает холодную загрузку, если модель ещё не находится в памяти.")
        greeting = ask("приветствие", "Здравствуйте!")
        if greeting["done"]:
            check("Приветствие: нет лишних инструментов", not greeting["done"]["metrics"].get("tool_calls"))
            replay = ask("повтор приветствия", greeting["text"], greeting["dialog_id"], greeting["idempotency_key"])
            check("Повтор: прежний request_id", replay.get("request_id") == greeting.get("request_id"))
            check("Повтор: признак replay", replay.get("replayed") is True)
            check("Повтор: прежний ответ и число обращений к модели", replay.get("done") is not None
                  and replay["done"].get("answer_text") == greeting["done"].get("answer_text")
                  and replay["done"].get("metrics") == greeting["done"].get("metrics"))
            check("Тот же ключ с другим текстом: HTTP 409", expect_http(client,
                "/dialogs/" + greeting["dialog_id"] + "/ask", 409,
                {"text": "Другой текст", "idempotency_key": greeting["idempotency_key"]}))
            for other in ("boris", "olga"):
                foreign = Client(root, other)
                check(other + ": чужой запрос недоступен", expect_http(foreign, "/requests/" + greeting["request_id"], 404))
                check(other + ": чужой диалог недоступен", expect_http(foreign, "/dialogs/" + greeting["dialog_id"], 404))

        limits = ask("тариф и документ", "Наша команда работает на Team и не может загрузить файл 800 МиБ. Проверьте наш фактический тариф и объясните лимит по действующим правилам.")
        if limits["done"]:
            check("Тариф: get_account и search_knowledge действительно выполнены",
                  {"get_account", "search_knowledge"} <= set(successful_tools(limits)))
            check("Тариф: указан действующий источник upload_limits@2",
                  "[upload_limits@2]" in limits["done"]["answer_text"])

        outage = ask("текущее состояние", "Есть ли сейчас массовая проблема с загрузкой файлов в нашем регионе? Проверьте текущее состояние сервиса загрузки.")
        if outage["done"]:
            calls = outage["done"]["metrics"].get("tool_calls", [])
            check("Статус: выполнен get_service_status для upload", any(t.get("ok") and
                  t.get("name") == "get_service_status" and t.get("arguments") == {"service_id": "upload"} for t in calls))

        report["trace_exports"] = []
        seen_traces = set()
        for candidate in report["attempts"]:
            trace_id = candidate.get("trace_id")
            if (not isinstance(trace_id, str) or not re.fullmatch(r"[0-9a-f]{32}", trace_id)
                    or trace_id in seen_traces):
                continue
            seen_traces.add(trace_id)
            label = candidate["label"]
            exported = None
            for attempt in range(12):
                try:
                    request = Request("http://127.0.0.1:16686/api/traces/" + trace_id)
                    with client.opener.open(request, timeout=3) as response:
                        raw = response.read(4 * 1024 * 1024 + 1)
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
            if check(label + ": Jaeger сохранил трассу агента", exported is not None):
                text = json.dumps(exported, ensure_ascii=False)
                safe = check(label + ": трасса не содержит значения секретов", all(secret not in text for secret in client.secrets))
                operations = {span["operationName"] for t in exported["data"] for span in t["spans"]}
                if candidate.get("done"):
                    check(label + ": трасса связывает историю, модель и фиксацию",
                          {"request", "history", "llm.planning", "llm.final", "result.commit"} <= operations)
                else:
                    check(label + ": сохранена трасса неуспешного запроса", "request" in operations)
                if safe:
                    destination = root / "reports" / "step11" / "traces" / ("trace-" + trace_id + ".json")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(json.dumps(exported, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    report["trace_exports"].append({"label": label, "trace_id": trace_id,
                        "request_id": candidate.get("request_id"),
                        "state": (candidate.get("stored_request") or candidate.get("done") or {}).get("state"),
                        "path": str(destination.relative_to(root))})
                    print("Трасса: http://127.0.0.1:16686/trace/" + trace_id)
                    print("Экспорт: " + str(destination.relative_to(root)))
    except (ClientError, OSError, ValueError, KeyError) as error:
        check("Проверка завершилась без инфраструктурной ошибки", False)
        report["error"] = {"type": type(error).__name__, "message": client.safe(str(error))}
        print(client.safe(str(error)), file=sys.stderr)
    finally:
        report["passed"] = sum(item["ok"] for item in report["checks"])
        report["total"] = len(report["checks"])
        client.save_report(report_path, report)
        print("\nУспешно: " + str(report["passed"]) + "/" + str(report["total"]))
        print("Отчёт: " + str(report_path.relative_to(root)))
        print("Смысловую полноту ответов нужно оценить отдельно; это не итоговый cases_eval.")
    return 0 if report["checks"] and all(item["ok"] for item in report["checks"]) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ClientError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
