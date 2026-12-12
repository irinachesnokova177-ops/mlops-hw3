#!/usr/bin/env python3
"""Предложения обращений и отдельное подтверждение через HTTP API.

prepare --service upload --subject "Тема" --description "Описание"
show UUID; latest --dialog UUID; confirm UUID [--key KEY]
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
from uuid import uuid4

from chat import Client, ClientError, uuid_text


SERVICES = ("auth", "upload", "search")
PRIORITIES = ("P1", "P2", "P3")
STATES = ("pending", "superseded", "confirmed", "created")


def object_result(response):
    result = response.get("result") if isinstance(response, dict) else None
    if not isinstance(result, dict):
        raise ClientError("Некорректный ответ API предложений.", code="protocol")
    return result


def checked_content(fields):
    if not isinstance(fields, dict) or set(fields) - {"service_id", "subject", "description", "priority"}:
        raise ClientError("Недопустимые поля предложения.", code="input")
    if fields.get("service_id") not in SERVICES or fields.get("priority", "P2") not in PRIORITIES:
        raise ClientError("Сервис: auth, upload или search; приоритет: P1, P2 или P3.", code="input")
    result = {"service_id": fields["service_id"], "priority": fields.get("priority", "P2")}
    for key, maximum in (("subject", 300), ("description", 3000)):
        value = fields.get(key)
        if not isinstance(value, str) or not 1 <= len(value.strip()) <= maximum or "\x00" in value:
            raise ClientError("Проверьте непустые тему и описание обращения.", code="input")
        result[key] = value.strip()
    return result


def checked_proposal(record, expected_id=None):
    if not isinstance(record, dict):
        raise ClientError("В ответе отсутствует предложение обращения.", code="protocol")
    proposal_id = uuid_text(record.get("proposal_id"))
    uuid_text(record.get("dialog_id"))
    if expected_id is not None and proposal_id != uuid_text(expected_id):
        raise ClientError("Приложение вернуло другое предложение.", code="protocol")
    if (type(record.get("version")) is not int or record["version"] < 1
            or record.get("state") not in STATES
            or not isinstance(record.get("content_hash"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["content_hash"])):
        raise ClientError("Некорректная версия или состояние предложения.", code="protocol")
    checked_content({key: record.get(key) for key in ("service_id", "subject", "description", "priority")})
    if record.get("ticket_id") is not None and not re.fullmatch(r"T[0-9]{1,30}", str(record["ticket_id"])):
        raise ClientError("Некорректный номер обращения в предложении.", code="protocol")
    return record


def get_proposal(client, proposal_id):
    proposal_id = uuid_text(proposal_id)
    return checked_proposal(object_result(client.json_request("/proposals/" + proposal_id)), proposal_id)


def latest(client, dialog_id):
    dialog_id = uuid_text(dialog_id)
    proposal = checked_proposal(object_result(client.json_request("/dialogs/" + dialog_id + "/proposals/latest")))
    if proposal["dialog_id"] != dialog_id:
        raise ClientError("Предложение принадлежит другому диалогу.", code="protocol")
    return proposal


def prepare(client, dialog_id, fields):
    dialog_id = uuid_text(dialog_id)
    fields = checked_content(fields)
    proposal = checked_proposal(object_result(client.json_request("/dialogs/" + dialog_id + "/proposals", fields)))
    if proposal["dialog_id"] != dialog_id or any(proposal[key] != value for key, value in fields.items()):
        raise ClientError("Приложение вернуло другое содержимое предложения.", code="protocol")
    return proposal


def confirm(client, proposal_id, key=None):
    """Only this explicit operation creates a ticket; no text/LLM consent parser."""
    proposal_id = uuid_text(proposal_id)
    key = key or "confirm:" + proposal_id
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", key):
        raise ClientError("Некорректный ключ повторения подтверждения.", code="input")
    proposal = get_proposal(client, proposal_id)
    if proposal["state"] == "superseded":
        raise ClientError("Предложение изменено. Посмотрите новое через /proposal и подтвердите его новый ID.",
                          code="proposal_superseded", status=409)
    payload = {"version": proposal["version"], "content_hash": proposal["content_hash"], "idempotency_key": key}
    try:
        response = client.json_request("/proposals/" + proposal_id + "/confirm", payload, timeout=30)
    except ClientError as error:
        if error.status in (429, 503, 504) or error.code in ("connection", "ticket_outcome_unknown"):
            raise ClientError("Результат подтверждения пока не получен. Повторите /confirm " + proposal_id
                              + ": сервер вернёт прежнее обращение, если оно уже создано.",
                              code=error.code, status=error.status) from None
        raise
    result = object_result(response)
    current = checked_proposal(result.get("proposal"), proposal_id)
    ticket = result.get("ticket")
    if (current["version"] != proposal["version"] or current["content_hash"] != proposal["content_hash"]
            or current["state"] != "created" or type(result.get("replayed")) is not bool
            or not isinstance(ticket, dict) or not isinstance(ticket.get("ticket_id"), str)
            or not re.fullmatch(r"T[0-9]{1,30}", ticket["ticket_id"])
            or current.get("ticket_id") != ticket["ticket_id"]
            or any(ticket.get(field) != proposal[field] for field in ("service_id", "subject", "description", "priority"))):
        raise ClientError("Результат создания не соответствует подтверждённому предложению.", code="protocol")
    return {**result, "trace_id": response.get("trace_id"), "idempotency_key": key}


def show_proposal(client, record):
    proposal = checked_proposal(record)
    print("\nПредложение обращения: " + proposal["proposal_id"])
    print("Версия: " + str(proposal["version"]) + "; состояние: " + proposal["state"])
    print("Сервис: " + proposal["service_id"] + "; приоритет: " + proposal["priority"])
    print("Тема: " + client.safe(proposal["subject"]))
    print("Текст:")
    for line in client.safe(proposal["description"]).splitlines():
        print("  " + line)
    if proposal["state"] == "pending":
        print("Обращение ещё не создано. Проверьте текст. Чтобы отправить именно это предложение:")
        print("/confirm " + proposal["proposal_id"])
    elif proposal["state"] == "confirmed":
        print("Подтверждение принято; результат уточняется. Повтор:")
        print("/confirm " + proposal["proposal_id"])
    elif proposal["state"] == "superseded":
        print("Предложение устарело. Посмотрите актуальное командой /proposal.")
    else:
        print("Созданное обращение: " + str(proposal.get("ticket_id")))


def show_confirmation(client, result):
    ticket = result["ticket"]
    if result["replayed"]:
        print("Повтор подтверждения: возвращено ранее созданное обращение " + ticket["ticket_id"] + ".")
    else:
        print("Обращение создано: " + ticket["ticket_id"] + ".")
    print("Тема: " + client.safe(ticket["subject"]))
    print("Состояние: " + client.safe(ticket.get("status", "")))
    print("Повтор этой команды вернёт тот же номер.")
    trace_id = result.get("trace_id")
    if isinstance(trace_id, str) and re.fullmatch(r"[0-9a-f]{32}", trace_id):
        print("Трасса: http://127.0.0.1:16686/trace/" + trace_id)


def save_action(client, action, result):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(client.root) / "reports" / "step13" / ("client-" + timestamp + "-" + uuid4().hex[:8] + ".json")
    if client.save_report(path, {"format": "nimbus-ticket-client-v1", "user": client.user,
                                 "action": action, "result": result}):
        print("Результат: " + str(path.relative_to(client.root)))


def chat_command(client, text, dialog_id):
    command, _, argument = text.partition(" ")
    argument = argument.strip()
    if command == "/proposal":
        result = get_proposal(client, argument) if argument else latest(client, dialog_id)
        show_proposal(client, result)
    elif command == "/confirm":
        if not argument:
            raise ClientError("Укажите ID показанного предложения: /confirm UUID.", code="input")
        result = confirm(client, argument)
        show_confirmation(client, result)
        save_action(client, "confirm", result)
    elif command == "/draft":
        service, separator, description = argument.partition(" ")
        if not separator or not description.strip():
            raise ClientError("Формат: /draft upload Загрузка файлов очень медленная.", code="input")
        result = prepare(client, dialog_id, {"service_id": service, "subject": description.strip()[:100],
                                             "description": description.strip(), "priority": "P2"})
        show_proposal(client, result)
        save_action(client, "prepare", result)
    else:
        raise ClientError("Неизвестная команда обращения.", code="input")
    return result


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    users = ("alice", "anton", "olga", "boris")
    parser.add_argument("--user", choices=users, default="alice")
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "show", "latest", "confirm"):
        sub = actions.add_parser(name)
        sub.add_argument("--user", choices=users, default=argparse.SUPPRESS)
        if name in ("show", "confirm"):
            sub.add_argument("proposal_id")
        if name in ("prepare", "latest"):
            sub.add_argument("--dialog", required=name == "latest")
        if name == "prepare":
            sub.add_argument("--service", required=True, choices=SERVICES)
            sub.add_argument("--subject", required=True)
            sub.add_argument("--description", required=True)
            sub.add_argument("--priority", choices=PRIORITIES, default="P2")
        if name == "confirm":
            sub.add_argument("--key")
    args = parser.parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        client = Client(root, args.user)
        if args.command == "prepare":
            fields = checked_content({"service_id": args.service, "subject": args.subject,
                                      "description": args.description, "priority": args.priority})
            dialog = uuid_text(args.dialog) if args.dialog else client.new_dialog("Предложение обращения")
            result = prepare(client, dialog, fields)
            print("Диалог: " + dialog)
        elif args.command == "latest":
            result = latest(client, args.dialog)
        elif args.command == "show":
            result = get_proposal(client, args.proposal_id)
        else:
            result = confirm(client, args.proposal_id, args.key)
        if args.command == "confirm":
            show_confirmation(client, result)
        else:
            show_proposal(client, result)
        if args.command in ("prepare", "confirm"):
            save_action(client, args.command, result)
        return 0
    except ClientError as error:
        print("Ошибка обращения: " + str(error), file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print("Не удалось прочитать настройки или выполнить запрос к приложению.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nКлиент закрыт. Если подтверждение было отправлено, повторите confirm с тем же ID.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
