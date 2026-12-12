#!/usr/bin/env python3
"""Проверка связи чата с предложением; бесплатная локальная модель.

Без аргументов: новый тестовый диалог, три сообщения модели, без подтверждения
и без создания внешних обращений. --inspect-dialog UUID: только чтение API/БД,
без модели; параметр можно повторить для нескольких старых диалогов.
"""
import argparse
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

from chat import Client, ClientError, sse_events, uuid_text
from tickets import get_proposal, latest, prepare


def evidence_sql(dialog_id):
    # Canonical UUID is the only interpolation. No model text or arbitrary SQL.
    dialog_id = uuid_text(dialog_id)
    return """SELECT json_build_object(
      'dialog_id', '%s',
      'proposal_count', (SELECT count(*) FROM agent_ticket_proposals WHERE dialog_id='%s'::uuid),
      'proposals', COALESCE((SELECT json_agg(row_to_json(p)) FROM (
        SELECT proposal_id, version, state, ticket_id, content_hash, confirmed_at
        FROM agent_ticket_proposals WHERE dialog_id='%s'::uuid
        ORDER BY version DESC LIMIT 100
      ) AS p), '[]'::json),
      'external_operations', COALESCE((SELECT json_agg(row_to_json(o)) FROM (
        SELECT o.proposal_id, o.proposal_version, o.ticket_id,
          EXISTS(SELECT 1 FROM domain_state d WHERE d.kind='tickets' AND d.id=o.ticket_id)
          AS ticket_present
        FROM domain_ticket_operations o JOIN agent_ticket_proposals p
          ON p.proposal_id=o.proposal_id AND p.tenant_id=o.tenant_id AND p.user_id=o.user_id
        WHERE p.dialog_id='%s'::uuid ORDER BY o.created_at DESC LIMIT 100
      ) AS o), '[]'::json)
    );""" % (dialog_id, dialog_id, dialog_id, dialog_id)


def database_evidence(root, dialog_id):
    command = ["docker", "compose", "exec", "-T", "db", "psql", "-XqtA",
               "-v", "ON_ERROR_STOP=1", "-U", "student", "-d", "nimbus", "-c",
               "BEGIN READ ONLY; SET LOCAL statement_timeout='5000ms'; "
               + evidence_sql(dialog_id) + " COMMIT;"]
    try:
        result = subprocess.run(command, cwd=root, check=True, capture_output=True,
                                text=True, timeout=15)
        if len(result.stdout.encode("utf-8")) > 1024 * 1024:
            raise ValueError("oversized evidence")
        value = json.loads(result.stdout)
        if (not isinstance(value, dict) or value.get("dialog_id") != uuid_text(dialog_id)
                or type(value.get("proposal_count")) is not int
                or not isinstance(value.get("proposals"), list)
                or not isinstance(value.get("external_operations"), list)):
            raise ValueError("invalid evidence")
        return {"sql": evidence_sql(dialog_id), "result": value}
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ClientError("Не удалось прочитать доказательства из PostgreSQL. Проверьте make health.",
                          code="database_evidence") from None


class Check:
    def __init__(self, root, user):
        self.root = Path(root)
        self.client = Client(self.root, user)
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        self.path = self.root / "reports" / "step13-fix" / ("check-" + self.run_id + ".json")
        self.report = {"format": "nimbus-step13-dialog-fix-check-v1", "run_id": self.run_id,
                       "user": user, "checks": [], "attempts": [], "observations": [],
                       "database_evidence": [], "trace_exports": [],
                       "scope": "development regression; not final cases_eval; local model only"}

    def save(self):
        if not self.client.save_report(self.path, self.report):
            raise ClientError("Не удалось сохранить отчёт проверки.", code="report_write")

    def check(self, label, condition):
        ok = bool(condition)
        self.report["checks"].append({"name": label, "ok": ok})
        print(("OK: " if ok else "FAIL: ") + label, flush=True)
        self.save()
        return ok

    def observe(self, label, value):
        self.report["observations"].append({"label": label, "result": value})
        self.save()
        return value

    def evidence(self, label, dialog_id, *, expect_empty=False):
        sample = database_evidence(self.root, dialog_id)
        self.report["database_evidence"].append({"label": label, **sample})
        result = sample["result"]
        if expect_empty:
            self.check(label + ": внешних записей создания нет", not result["external_operations"])
            self.check(label + ": подтверждённых предложений нет",
                       all(p["state"] in ("pending", "superseded") and p["ticket_id"] is None
                           and p["confirmed_at"] is None for p in result["proposals"]))
        self.save()
        return result

    def inspect(self, dialog_id):
        # Authenticate ownership through the API before reading local DB details.
        proposal = self.observe("latest:" + dialog_id, latest(self.client, dialog_id))
        result = self.evidence("inspect:" + dialog_id, dialog_id)
        print("\nДиалог: " + dialog_id)
        print("Последнее предложение: " + proposal["proposal_id"])
        print("Версия: " + str(proposal["version"]) + "; состояние: " + proposal["state"])
        print("Номер обращения в предложении: " + str(proposal.get("ticket_id") or "отсутствует"))
        print("Записи создания во внешнем сервисе: " + str(len(result["external_operations"])))
        for item in result["external_operations"]:
            print("  " + item["ticket_id"] + " ← предложение " + item["proposal_id"]
                  + "; запись обращения " + ("найдена" if item["ticket_present"] else "НЕ НАЙДЕНА"))
        self.check("API и БД показывают одно последнее предложение",
                   bool(result["proposals"]) and all(result["proposals"][0].get(key) == proposal.get(key)
                   for key in ("proposal_id", "version", "content_hash", "state", "ticket_id")))
        self.check("Учтённые внешние обращения существуют",
                   all(item["ticket_present"] for item in result["external_operations"]))
        if not result["external_operations"] and proposal["state"] == "pending":
            print("По предложениям этого диалога создание обращения в БД не зафиксировано.")
        elif proposal["state"] == "confirmed":
            print("Есть принятое подтверждение с неуточнённым результатом. Не делайте новый черновик;")
            print("для сверки результата используйте /confirm " + proposal["proposal_id"] + ".")
        if result["proposal_count"] > 100:
            print("В отчёт включены последние 100 предложений; это не полная история диалога.")

    def ask(self, label, dialog, text):
        key = "check13fix-" + uuid4().hex
        attempt = {"label": label, "dialog_id": dialog, "text": text, "idempotency_key": key,
                   "events": [], "done": None, "error": None}
        self.report["attempts"].append(attempt)
        self.save()
        print("\nСценарий: " + label + ". Ожидаем локальную модель…", flush=True)
        started = time.monotonic()
        with self.client.request("/dialogs/" + dialog + "/ask",
                                 {"text": text, "idempotency_key": key}, stream=True, timeout=900) as response:
            self.check(label + ": поток SSE", "text/event-stream" in response.headers.get("Content-Type", ""))
            for event, data in sse_events(response):
                attempt["events"].append({"event": event, "data": data,
                                          "client_seconds": time.monotonic() - started})
                if event == "accepted":
                    attempt["request_id"] = data.get("request_id")
                    attempt["trace_id"] = data.get("trace_id")
                elif event in ("done", "error"):
                    attempt[event] = data
                elif event == "status":
                    print("  [" + self.client.safe(data.get("stage", "")) + "]", flush=True)
                self.save()
        attempt["client_elapsed_seconds"] = time.monotonic() - started
        done = attempt["done"] or {}
        completed = self.check(label + ": завершённый ответ", done.get("state") == "completed"
                               and attempt["error"] is None)
        if attempt.get("request_id"):
            stored = self.client.json_request("/requests/" + uuid_text(attempt["request_id"]))["result"]
            attempt["stored_request"] = stored
            self.check(label + ": состояние запроса сохранено", stored.get("state") == done.get("state")
                       if completed else stored.get("state") in ("failed", "cancelled"))
        if completed:
            answer = done.get("answer_text", "")
            print("Ответ: " + self.client.safe(answer), flush=True)
            deltas = "".join(e["data"].get("text", "") for e in attempt["events"] if e["event"] == "delta")
            self.check(label + ": сохранён именно показанный текст", bool(answer.strip()) and answer == deltas)
            metrics = done.get("metrics", {})
            self.check(label + ": статус сформирован сервером", metrics.get("answer_source") == "server_ticket_state")
            self.check(label + ": вызов настоящей модели учтён", metrics.get("llm_attempts", 0) > 0
                       and any(c.get("phase") == "ticket_routing" for c in metrics.get("llm_calls", [])))
            self.check(label + ": TTFT относится к тексту ответа", type(metrics.get("ttft_seconds")) in (int, float)
                       and 0 <= metrics["ttft_seconds"] <= metrics.get("elapsed_seconds", -1))
            self.check(label + ": записана версия конфигурации", bool(done.get("config_version")))
        else:
            print("Запрос не прошёл: " + self.client.safe(json.dumps(attempt["error"], ensure_ascii=False)))
        self.save()
        return attempt

    def trace(self, attempt):
        trace_id = attempt.get("trace_id")
        if not isinstance(trace_id, str) or not re.fullmatch(r"[0-9a-f]{32}", trace_id):
            self.check("Получен идентификатор трассы", False)
            return
        exported = None
        for _ in range(12):
            try:
                with self.client.opener.open(Request("http://127.0.0.1:16686/api/traces/" + trace_id), timeout=3) as response:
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
        if not self.check("Jaeger сохранил трассу: " + attempt["label"], exported is not None):
            return
        encoded = json.dumps(exported, ensure_ascii=False)
        safe = self.check("Трасса не содержит значений секретов", all(s not in encoded for s in self.client.secrets))
        operations = {s["operationName"] for t in exported["data"] for s in t["spans"]}
        expected = {"request", "llm.ticket_routing"}
        if (attempt.get("done") or {}).get("state") == "completed":
            expected.add("result.commit")
        self.check("Трасса связывает решение модели и результат", expected <= operations)
        if safe:
            destination = self.root / "reports" / "step13-fix" / "traces" / ("trace-" + trace_id + ".json")
            if not self.client.save_report(destination, exported):
                raise ClientError("Не удалось сохранить трассу.", code="report_write")
            self.report["trace_exports"].append({"label": attempt["label"], "trace_id": trace_id,
                                                 "path": str(destination.relative_to(self.root))})
            print("Экспорт трассы: " + str(destination.relative_to(self.root)))

    def smoke(self):
        health = self.client.json_request("/llm/status")["result"]
        self.report["model"] = health
        if not self.check("Локальная модель доступна, версия и digest совпадают", health.get("status") == "ready"):
            return
        print("Будет создан отдельный тестовый диалог. Три коротких сообщения обрабатывает ваша локальная модель.")
        print("Подтверждения не отправляются. Отсутствие внешних обращений проверяется в PostgreSQL.")
        marker = uuid4().hex[:10]
        filename = "check_" + marker + ".csv"
        dialog = self.client.new_dialog("Проверка исправления предложений " + marker)
        self.report["dialog_id"] = dialog
        initial = self.observe("manual_draft_v1", prepare(self.client, dialog, {
            "service_id": "upload", "subject": "Проверка " + marker,
            "description": "Загрузка всех файлов очень медленная.", "priority": "P2"}))
        current = self.observe("manual_draft_v2", prepare(self.client, dialog, {
            "service_id": "upload", "subject": "Загрузка " + filename,
            "description": "Файл " + filename + " загружается медленно, причина неизвестна.", "priority": "P2"}))
        self.check("Ручное изменение создало новую версию", current["version"] == initial["version"] + 1
                   and current["proposal_id"] != initial["proposal_id"])
        self.evidence("До сообщений модели", dialog, expect_empty=True)

        yes = self.ask("обычное да", dialog, "да")
        after_yes = self.observe("after_yes", latest(self.client, dialog))
        self.check("Да не изменяет предложение", after_yes["proposal_id"] == current["proposal_id"]
                   and after_yes["version"] == current["version"] and after_yes["state"] == "pending")
        yes_answer = (yes.get("done") or {}).get("answer_text", "")
        self.check("Предложено подтвердить актуальный ID", "/confirm " + current["proposal_id"] in yes_answer
                   and initial["proposal_id"] not in yes_answer)
        self.check("Да не вызывает инструмент записи", not (yes.get("done") or {}).get("metrics", {}).get("tool_calls"))
        self.evidence("После обычного да", dialog, expect_empty=True)

        replacement = "Проблема только с файлом " + filename + ". Остальные файлы загружаются нормально."
        edit = self.ask("изменить, пока не отправлять", dialog,
                        "Измени описание текущего предложения на следующий текст: «" + replacement
                        + "». Пока не отправляй. Сервис и приоритет не меняй.")
        revised = self.observe("after_natural_revision", latest(self.client, dialog))
        self.check("Просьба изменить действительно создаёт новую версию",
                   revised["version"] == current["version"] + 1 and revised["proposal_id"] != current["proposal_id"])
        self.check("В БД сохранено заданное новое описание", revised["description"] == replacement)
        self.check("Изменение сохраняет сервис и приоритет", revised["service_id"] == "upload" and revised["priority"] == "P2")
        calls = (edit.get("done") or {}).get("metrics", {}).get("tool_calls", [])
        self.check("prepare_ticket действительно выполнен", any(c.get("name") == "prepare_ticket" and c.get("ok") for c in calls))
        self.check("Изменённый текст ожидает отдельного подтверждения", revised["state"] == "pending" and revised["ticket_id"] is None)
        old = self.observe("previous_revision", get_proposal(self.client, current["proposal_id"]))
        self.check("Предыдущая версия больше не действующая", old["state"] == "superseded")
        self.evidence("После изменения", dialog, expect_empty=True)

        consent = self.ask("отправляй обычным текстом", dialog, "Хорошо, отправляй это предложение.")
        final = self.observe("after_prose_consent", latest(self.client, dialog))
        self.check("Свободная просьба отправить не создаёт обращение", final["state"] == "pending"
                   and final["proposal_id"] == revised["proposal_id"] and final["ticket_id"] is None)
        self.check("Показана команда подтверждения изменённого предложения",
                   "/confirm " + revised["proposal_id"] in (consent.get("done") or {}).get("answer_text", ""))
        self.evidence("После свободной просьбы отправить", dialog, expect_empty=True)
        for attempt in (yes, edit, consent):
            self.trace(attempt)
        self.report["manual_review"] = {
            "required": True,
            "note": "Прочитайте описание после изменения. Точная замена проверяет этот явный запрос; "
                    "понимание других формулировок и качество RAG проверяются отдельной итоговой оценкой.",
        }


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-dialog", action="append", default=[], type=uuid_text)
    parser.add_argument("--user", choices=("alice", "anton", "olga", "boris"), default="alice")
    args = parser.parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    checker = Check(root, args.user)
    try:
        if args.inspect_dialog:
            checker.report["scope"] = "read-only API and PostgreSQL inspection; no LLM calls"
            for dialog in args.inspect_dialog:
                checker.inspect(dialog)
        else:
            checker.smoke()
    except (ClientError, OSError, ValueError, KeyError, TypeError) as error:
        checker.report["error"] = {"type": type(error).__name__, "message": checker.client.safe(str(error))}
        checker.check("Проверка завершилась без инфраструктурной ошибки", False)
        print(checker.client.safe(str(error)), file=sys.stderr)
    finally:
        checks = checker.report["checks"]
        checker.report.update(passed=sum(c["ok"] for c in checks), total=len(checks))
        checker.save()
        print("\nУспешно: " + str(checker.report["passed"]) + "/" + str(checker.report["total"]))
        print("Отчёт: " + str(checker.path.relative_to(root)))
    return 0 if checks and all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ClientError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
