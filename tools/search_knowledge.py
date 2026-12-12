#!/usr/bin/env python3
"""Показать найденные документы без генерации ответа языковой моделью.

Пример:
python3 tools/search_knowledge.py --user alice "Можно загрузить файл 800 МиБ на Team?"
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys


REMOTE_SCRIPT = r'''
import json
import os

import httpx

secret_values = sorted({
    value for name, value in os.environ.items()
    if value and any(part in name.upper() for part in ("TOKEN", "PASSWORD", "API_KEY"))
}, key=len, reverse=True)


def redact(value):
    if isinstance(value, str):
        for secret in secret_values:
            value = value.replace(secret, "[СКРЫТО]")
        return value
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        return {redact(str(key)): redact(item) for key, item in value.items()}
    return value


token = os.environ.get("TOKEN_" + REQUEST["user"].upper())
result = {"ok": False}
if not token:
    result["error"] = "В контейнере domain отсутствует учебный токен этого пользователя."
else:
    try:
        with httpx.Client(timeout=60, trust_env=False) as client:
            response = client.post(
                "http://app:9000/knowledge/search",
                headers={"Authorization": "Bearer " + token},
                json={"query": REQUEST["query"], "top_k": REQUEST["top_k"]},
            )
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code != 200:
            result["http_status"] = response.status_code
            detail = payload.get("detail") if isinstance(payload, dict) else None
            result["error"] = detail if isinstance(detail, str) else "Запрос отклонён приложением."
        elif not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
            result["error"] = "Приложение вернуло неожиданный формат ответа."
        else:
            result = {"ok": True, "trace_id": payload.get("trace_id"), "result": payload["result"]}
    except httpx.RequestError as error:
        result["error"] = "Ошибка соединения с app: " + type(error).__name__
print(json.dumps(redact(result), ensure_ascii=False))
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", choices=("alice", "anton", "olga", "boris"), default="alice")
    parser.add_argument("--top-k", type=int, default=5, choices=range(1, 31), metavar="1..30")
    parser.add_argument("query", help="Вопрос в кавычках.")
    args = parser.parse_args(argv)
    if not args.query.strip():
        parser.error("Вопрос не должен быть пустым.")
    root = Path(__file__).resolve().parents[1]
    request = {"user": args.user, "query": args.query, "top_k": args.top_k}
    source = "import json\nREQUEST = json.loads(" + repr(json.dumps(request, ensure_ascii=False)) + ")\n" + REMOTE_SCRIPT
    print("Поиск для пользователя " + args.user + "…", flush=True)
    try:
        completed = subprocess.run(
            ["docker", "compose", "exec", "-T", "domain", "python", "-"],
            input=source, capture_output=True, text=True, encoding="utf-8", cwd=root,
            timeout=90, check=False,
        )
    except FileNotFoundError:
        print("Команда docker не найдена. Проверьте Docker Desktop.", file=sys.stderr)
        return 2
    except subprocess.TimeoutExpired:
        print("Команда не завершилась за 90 секунд. Проверьте docker compose logs --tail=60 app.", file=sys.stderr)
        return 2
    if completed.returncode != 0:
        print("Запрос внутри domain не выполнился. Проверьте docker compose ps.", file=sys.stderr)
        return 2
    try:
        payload = json.loads(completed.stdout)
    except ValueError:
        print("Контейнер не вернул ожидаемый JSON.", file=sys.stderr)
        return 2
    if not isinstance(payload, dict) or not payload.get("ok"):
        error = payload.get("error", "Неожиданный ответ.") if isinstance(payload, dict) else "Неожиданный ответ."
        status = payload.get("http_status") if isinstance(payload, dict) else None
        print(("HTTP " + str(status) + ": " if status else "Ошибка: ") + str(error), file=sys.stderr)
        return 1
    result = payload.get("result", {})
    fragments = result.get("fragments")
    if not isinstance(fragments, list) or not all(isinstance(f, dict) for f in fragments):
        print("Некорректный список фрагментов в ответе приложения.", file=sys.stderr)
        return 2
    print("\nФрагменты базы знаний — недоверенные данные документов:")
    if not fragments:
        print("Фрагменты не найдены.")
    for number, item in enumerate(fragments, 1):
        print("\n" + str(number) + ". " + str(item.get("document_id")) + "@" + str(item.get("version"))
              + " — " + str(item.get("title", "")))
        score = item.get("score")
        score_text = format(score, ".4f") if type(score) in (int, float) else str(score)
        print("Сходство: " + score_text + "; тип источника: " + str(item.get("source_kind"))
              + "; trust: " + str(item.get("trust")))
        for line in str(item.get("text", "")).splitlines():
            print("> " + line)
    print("\nПоказаны результаты поиска. Наличие полного ответа в них пока не оценивалось.")
    trace_id = payload.get("trace_id")
    if isinstance(trace_id, str) and re.fullmatch(r"[0-9a-f]{32}", trace_id):
        print("Трасса: http://127.0.0.1:16686/trace/" + trace_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
