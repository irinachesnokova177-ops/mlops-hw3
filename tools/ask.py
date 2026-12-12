"""Минимальный клиент для контролируемых запросов к локальному сервису."""
import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser()
parser.add_argument("user", choices=["alice", "anton", "olga", "boris"])
parser.add_argument("action", choices=["account", "status", "tickets"])
parser.add_argument("value", nargs="?")
args = parser.parse_args()
if (args.action == "account") != (args.value is None):
    parser.error("Для status и tickets укажите сервис или номер. Для account ничего не добавляйте.")
env = Path(__file__).resolve().parents[1] / ".env"
settings = dict(row.split("=", 1) for row in env.read_text().splitlines() if "=" in row)
key = "TOKEN_" + args.user.upper()
token = os.environ.get(key, settings[key])
url = "http://127.0.0.1:9000/" + args.action
if args.value:
    url += "/" + args.value
request = Request(url, headers={"Authorization": "Bearer " + token})
try:
    with urlopen(request, timeout=8) as response:
        print(json.dumps(json.load(response), indent=2, ensure_ascii=False))
except HTTPError as exc:
    raise SystemExit(f"HTTP {exc.code}: {exc.read().decode()}") from None
except URLError:
    raise SystemExit("Сервер недоступен. Проверьте make health и docker compose ps.") from None
