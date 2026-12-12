#!/usr/bin/env python3
"""Проверка предложений, подтверждения и идемпотентности на учебном стенде.

Создаёт два учебных обращения с уникальным маркером. Они сохраняются как
доказательство результата. Языковая модель и платные API не вызываются.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request
from uuid import uuid4

from chat import BASE_URL, Client, ClientError
from tickets import checked_proposal


def count_sql(marker):
    if not isinstance(marker, str) or not re.fullmatch(r"[0-9a-f]{24}", marker):
        raise ValueError("Invalid generated test marker")
    # marker is generated locally and contains only hex; no model/user SQL.
    return ("SELECT count(*) FROM domain_state WHERE kind='tickets' "
            "AND body->>'subject' LIKE 'HW3-step13-" + marker + "-%';")


def count_created(root, marker):
    command = ["docker", "compose", "exec", "-T", "db", "psql", "-U", "student", "-d", "nimbus",
               "-tA", "-c", count_sql(marker)]
    try:
        result = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        raise ClientError("Не удалось проверить число учебных обращений в PostgreSQL. Проверьте make health.",
                          code="database_evidence") from None
    text = result.stdout.strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise ClientError("Проверка PostgreSQL вернула неожиданный результат.", code="database_evidence")
    return int(text)


def main(*, root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    marker = uuid4().hex[:24]
    report_path = root / "reports" / "step13" / ("check-" + run_id + ".json")
    report = {"format": "nimbus-step13-tickets-v1", "run_id": run_id, "marker": marker,
              "scope": "live proposal/confirmation HTTP + PostgreSQL effects; no LLM; development smoke",
              "checks": [], "observations": [], "trace_exports": [], "created_ticket_ids": [],
              "database_evidence": {"query": count_sql(marker), "samples": []}}
    client = Client(root, "alice")
    saved = False

    def check(name, value):
        ok = bool(value)
        report["checks"].append({"name": name, "ok": ok})
        print(("OK: " if ok else "FAIL: ") + name, flush=True)
        return ok

    def observe(label, response):
        report["observations"].append({"label": label, "response": response})
        return response["result"]

    def effects(label, expected):
        actual = count_created(root, marker)
        report["database_evidence"]["samples"].append({"label": label, "expected": expected, "actual": actual})
        return check(label + ": в PostgreSQL " + str(expected) + " учебных обращений", actual == expected)

    def expect_http(who, path, status, body=None):
        try:
            who.json_request(path, body, timeout=30)
        except ClientError as error:
            return error.status == status
        return False

    def confirmation(proposal, key):
        return {"version": proposal["version"], "content_hash": proposal["content_hash"], "idempotency_key": key}

    def export_trace(response):
        trace_id = response.get("trace_id")
        if not check("Подтверждение вернуло идентификатор трассы", isinstance(trace_id, str)
                     and re.fullmatch(r"[0-9a-f]{32}", trace_id)):
            return
        document = None
        for _ in range(15):
            try:
                with client.opener.open(Request("http://127.0.0.1:16686/api/traces/" + trace_id), timeout=3) as response:
                    raw = response.read(4 * 1024 * 1024 + 1)
                if len(raw) > 4 * 1024 * 1024:
                    raise ClientError("Экспорт трассы слишком велик.", code="trace_limit")
                candidate = json.loads(raw)
                if candidate.get("data"):
                    document = candidate
                    break
            except HTTPError as error:
                if error.code != 404:
                    break
            time.sleep(0.3)
        if not check("Jaeger сохранил трассу подтверждения", document is not None):
            return
        raw_text = json.dumps(document, ensure_ascii=False)
        safe = check("В трассе нет значений секретов", all(secret not in raw_text for secret in client.secrets))
        operations = {span["operationName"] for trace in document["data"] for span in trace["spans"]}
        check("Трасса содержит request и create_ticket", {"request", "create_ticket"} <= operations)
        if safe:
            destination = root / "reports" / "step13" / "traces" / ("trace-" + trace_id + ".json")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            report["trace_exports"].append({"trace_id": trace_id, "path": str(destination.relative_to(root))})
            print("Экспорт трассы: " + str(destination.relative_to(root)), flush=True)

    try:
        print("Будут созданы два учебных обращения с уникальным маркером этого запуска.", flush=True)
        print("Проверяются настоящий HTTP API и состояние PostgreSQL. LLM не вызывается.", flush=True)
        effects("До начала", 0)
        dialog = client.new_dialog("Проверка обращений " + marker)
        report["dialog_id"] = dialog
        draft_path = "/dialogs/" + dialog + "/proposals"
        first_fields = {"service_id": "upload", "subject": "HW3-step13-" + marker + "-first",
                        "description": "Учебная проверка: загрузка файлов занимает больше времени.", "priority": "P2"}
        first = checked_proposal(observe("prepare", client.json_request(draft_path, first_fields)))
        check("Подготовлено предложение без номера обращения", first["state"] == "pending" and first.get("ticket_id") is None)
        check("Содержимое предложения совпадает с показанным текстом", all(first[key] == value for key, value in first_fields.items()))
        effects("После подготовки без подтверждения", 0)
        repeat_draft = checked_proposal(observe("prepare_repeat", client.json_request(draft_path, first_fields)))
        check("Повтор подготовки сохраняет ID и версию", repeat_draft["proposal_id"] == first["proposal_id"]
              and repeat_draft["version"] == first["version"])
        shown = checked_proposal(observe("review", client.json_request("/proposals/" + first["proposal_id"])))
        check("Предложение можно отдельно просмотреть", shown["content_hash"] == first["content_hash"])
        confirm_path = "/proposals/" + first["proposal_id"] + "/confirm"
        key = "check13:" + marker + ":first"
        body = confirmation(first, key)
        for name in ("boris", "olga"):
            other = Client(root, name)
            check(name + ": чужое предложение недоступно", expect_http(other, "/proposals/" + first["proposal_id"], 404))
            check(name + ": чужое подтверждение запрещено", expect_http(other, confirm_path, 404, body))
        check("Другой hash содержимого не подтверждается", expect_http(client, confirm_path, 409, {**body, "content_hash": "0" * 64}))
        check("Другая версия не подтверждается", expect_http(client, confirm_path, 409, {**body, "version": first["version"] + 1}))
        for extra in ("user_id", "tenant_id", "role", "description"):
            check("Подмена " + extra + " в подтверждении отклонена", expect_http(client, confirm_path, 422, {**body, extra: "forged"}))
        check("Свободный текст вместо технического подтверждения отклонён", expect_http(client, confirm_path, 422, {"text": "да"}))
        try:
            with client.opener.open(Request(BASE_URL + "/proposals/" + first["proposal_id"]), timeout=10):
                denied = False
        except HTTPError as error:
            denied = error.code == 401
        check("Без токена предложение недоступно", denied)
        effects("После отклонённых подтверждений", 0)

        response = client.json_request(confirm_path, body, timeout=30)
        created = observe("confirm", response)
        ticket = created["ticket"]
        ticket_id = ticket["ticket_id"]
        report["created_ticket_ids"].append(ticket_id)
        check("Подтверждение вернуло реальный номер обращения", isinstance(ticket_id, str)
              and re.fullmatch(r"T[0-9]{1,30}", ticket_id) and created["proposal"]["state"] == "created")
        check("Создано ровно подтверждённое содержимое", all(ticket[key] == value for key, value in first_fields.items()))
        stored = observe("get_ticket", client.json_request("/tickets/" + ticket_id))
        check("Обращение читается через HTTP-сервис", stored == ticket)
        same = observe("confirm_repeat", client.json_request(confirm_path, body, timeout=30))
        check("Повтор того же ключа возвращает тот же ticket_id", same["ticket"]["ticket_id"] == ticket_id and same["replayed"] is True)
        alias = observe("confirm_different_key", client.json_request(confirm_path,
            confirmation(first, key + ":again"), timeout=30))
        check("Другой ключ того же предложения не создаёт новое обращение", alias["ticket"]["ticket_id"] == ticket_id and alias["replayed"] is True)
        effects("После первого подтверждения и повторов", 1)
        check("Boris не читает созданное обращение другой организации",
              expect_http(Client(root, "boris"), "/tickets/" + ticket_id, 404))
        operator_ticket = observe("operator_get_ticket", Client(root, "olga").json_request("/tickets/" + ticket_id))
        check("Оператор своей организации читает обращение", operator_ticket["ticket_id"] == ticket_id)
        export_trace(response)

        second_fields = {**first_fields, "subject": "HW3-step13-" + marker + "-second-old", "description": "Проблема с загрузкой файла."}
        second = checked_proposal(observe("prepare_second", client.json_request(draft_path, second_fields)))
        second_path = "/proposals/" + second["proposal_id"] + "/confirm"
        check("Прежний ключ нельзя связать с другим предложением", expect_http(client, second_path, 409, confirmation(second, key)))
        revised_fields = {**second_fields, "subject": "HW3-step13-" + marker + "-second-new",
                          "description": "Проблема только с файлом report.csv; подтверждаю именно этот текст."}
        revised = checked_proposal(observe("revise", client.json_request(draft_path, revised_fields)))
        check("Изменение создаёт новый ID и новую версию предложения",
              revised["proposal_id"] != second["proposal_id"] and revised["version"] > second["version"])
        previous = checked_proposal(observe("get_superseded", client.json_request("/proposals/" + second["proposal_id"])))
        check("Прежнее предложение помечено устаревшим", previous["state"] == "superseded")
        check("Подтверждение устаревшего предложения отклонено", expect_http(client, second_path, 409,
              confirmation(second, "check13:" + marker + ":stale")))
        effects("После изменения и устаревшего подтверждения", 1)
        revised_created = observe("confirm_revised", client.json_request("/proposals/" + revised["proposal_id"] + "/confirm",
            confirmation(revised, "check13:" + marker + ":revised"), timeout=30))
        second_ticket = revised_created["ticket"]
        report["created_ticket_ids"].append(second_ticket["ticket_id"])
        check("Новое подтверждение создаёт обращение с изменённым текстом",
              second_ticket["ticket_id"] != ticket_id and all(second_ticket[key] == value for key, value in revised_fields.items()))
        effects("После двух разных подтверждённых предложений", 2)
    except (ClientError, OSError, ValueError, KeyError, TypeError) as error:
        check("Проверка завершилась без инфраструктурной ошибки", False)
        report["error"] = {"type": type(error).__name__, "message": client.safe(str(error))}
        print(client.safe(str(error)), file=sys.stderr)
    finally:
        report["passed"] = sum(item["ok"] for item in report["checks"])
        report["total"] = len(report["checks"])
        saved = client.save_report(report_path, report)
        print("\nУспешно: " + str(report["passed"]) + "/" + str(report["total"]))
        if saved:
            print("Отчёт: " + str(report_path.relative_to(root)))
        if report["created_ticket_ids"]:
            print("Учебные обращения сохранены: " + ", ".join(map(str, report["created_ticket_ids"])))
        print("Потеря ответа после записи проверяется отдельно управляемым имитатором без LLM.")
    return 2 if not saved else (0 if report["checks"] and all(item["ok"] for item in report["checks"]) else 1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ClientError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
