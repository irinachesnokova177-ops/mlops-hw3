#!/usr/bin/env python3
"""Явное управление памятью: python3 tools/memory.py --user alice list.

save KEY "ТЕКСТ", update KEY "НОВЫЙ ТЕКСТ", delete KEY, search "ВОПРОС".
Операции выполняются через API с токеном пользователя; LLM не вызывается.
"""
import argparse
from pathlib import Path
import re
import sys

from chat import Client, ClientError


KEY = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def checked_key(key):
    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise ClientError("Имя факта: 1–80 латинских букв, цифр или символов _ . : -.", code="input")
    return key


def checked_value(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 500 or "\x00" in value:
        raise ClientError("Факт должен содержать от 1 до 500 символов.", code="input")
    return value.strip()


def result_object(response):
    result = response.get("result") if isinstance(response, dict) else None
    if not isinstance(result, dict):
        raise ClientError("Некорректный ответ API памяти.", code="protocol")
    return result


def checked_record(response, key):
    record = result_object(response)
    if (record.get("memory_key") != key or type(record.get("version")) is not int
            or record["version"] < 1 or type(record.get("deleted")) is not bool
            or not isinstance(record.get("memory_id"), str)):
        raise ClientError("Некорректная версия факта в ответе API памяти.", code="protocol")
    if record["deleted"]:
        if record.get("value") is not None:
            raise ClientError("Удалённый факт содержит прежний текст.", code="protocol")
    elif not isinstance(record.get("value"), str) or not record["value"].strip():
        raise ClientError("В ответе отсутствует содержимое факта.", code="protocol")
    return record


def get_record(client, key, *, missing_ok=False):
    checked_key(key)
    try:
        return checked_record(client.json_request("/memories/" + key), key)
    except ClientError as error:
        if error.status == 404 and missing_ok:
            return None
        raise


def mutate(client, action, key, value=None):
    """Read the current version, then apply one compare-and-set mutation.

    A conflict is surfaced to the user; the CLI never silently repeats a
    write against a newer version after another client changed it.
    """
    checked_key(key)
    if action not in ("save", "update", "delete"):
        raise ClientError("Неизвестная операция памяти.", code="input")
    if action != "delete":
        value = checked_value(value)
    current = get_record(client, key, missing_ok=action in ("save", "delete"))
    if action == "save" and current and not current["deleted"]:
        if current["value"] == value:
            return {"action": "unchanged", "record": current}
        raise ClientError("Такой факт уже сохранён. Измените его командой update или /update.", code="exists")
    if action == "update" and current["deleted"]:
        raise ClientError("Факт удалён. Для явного повторного сохранения используйте save или /remember.", code="deleted")
    if action == "delete" and (current is None or current["deleted"]):
        return {"action": "already_deleted", "record": current}
    version = current["version"] if current else 0
    payload = {"expected_version": version}
    if action != "delete":
        payload["value"] = value
    try:
        response = client.json_request("/memories/" + key, payload,
                                       method="DELETE" if action == "delete" else "PUT", timeout=90)
    except ClientError as error:
        if error.status == 409:
            raise ClientError("Факт изменился в другом запросе. Посмотрите list или /memory и повторите нужное действие.",
                              code="version_conflict", status=409) from None
        raise
    record = checked_record(response, key)
    return {"action": action, "record": record, "trace_id": response.get("trace_id")}


def read_memories(client, query=None):
    if query is None:
        result = result_object(client.json_request("/memories"))
    else:
        if not isinstance(query, str) or not query.strip() or len(query.strip()) > 4000 or "\x00" in query:
            raise ClientError("Поисковый вопрос должен содержать от 1 до 4000 символов.", code="input")
        result = result_object(client.json_request("/memories/search", {"query": query.strip(), "top_k": 5}, timeout=90))
    items = result.get("memories")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ClientError("Некорректный список фактов в ответе API памяти.", code="protocol")
    return result


def show_result(client, operation, result):
    if operation in ("list", "search"):
        records = result["memories"]
        if not records:
            print("Сохранённые факты не найдены." if operation == "search" else "Активных сохранённых фактов пока нет.")
            return
        print("Найденные факты:" if operation == "search" else "Ваша долговременная память:")
        for record in records:
            print(client.safe("- " + str(record.get("memory_key", "")) + " · версия " + str(record.get("version", ""))))
            print("  " + client.safe(record.get("value", "")))
        return
    labels = {"save": "Факт сохранён.", "update": "Факт изменён.", "delete": "Факт удалён из будущего контекста.",
              "unchanged": "Такой факт уже сохранён; версия не изменилась.",
              "already_deleted": "Активного факта с таким именем нет."}
    print(labels[result["action"]])
    record = result.get("record")
    if record:
        print(client.safe("Имя: " + record["memory_key"] + "; версия: " + str(record["version"]) + "; ID: " + record["memory_id"]))
        if not record["deleted"]:
            print(client.safe(record["value"]))


def chat_command(client, text):
    command, _, rest = text.partition(" ")
    rest = rest.strip()
    if command == "/memory":
        action = "search" if rest else "list"
        result = read_memories(client, rest or None)
    elif command in ("/remember", "/update"):
        key, separator, value = rest.partition(" ")
        if not separator or not value.strip():
            raise ClientError("Формат: " + command + " client_os инструкции для Linux", code="input")
        action = "save" if command == "/remember" else "update"
        result = mutate(client, action, key, value)
    elif command == "/forget":
        action, result = "delete", mutate(client, "delete", rest)
    else:
        raise ClientError("Неизвестная команда памяти.", code="input")
    show_result(client, action, result)
    return result


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    users = ("alice", "anton", "olga", "boris")
    parser.add_argument("--user", choices=users, default="alice")
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("save", "update", "delete", "list", "search"):
        sub = subs.add_parser(name)
        # Both placements of --user work, so copy-pasting examples is simple.
        sub.add_argument("--user", choices=users, default=argparse.SUPPRESS)
        if name in ("save", "update", "delete"):
            sub.add_argument("key")
        if name in ("save", "update"):
            sub.add_argument("value")
        if name == "search":
            sub.add_argument("query")
    args = parser.parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        client = Client(root, args.user)
        if args.command in ("list", "search"):
            result = read_memories(client, getattr(args, "query", None))
        else:
            result = mutate(client, args.command, args.key, getattr(args, "value", None))
        show_result(client, args.command, result)
        return 0
    except ClientError as error:
        print("Ошибка памяти: " + str(error), file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print("Не удалось прочитать настройки или выполнить запрос к памяти.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nОперация прервана. Проверьте list, чтобы узнать сохранённое состояние.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
