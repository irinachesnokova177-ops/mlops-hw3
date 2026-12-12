"""Создать только локальные учебные секреты. Существующий файл не трогаем."""
from pathlib import Path
import secrets

path = Path(__file__).resolve().parents[1] / ".env"
keys = ["POSTGRES_PASSWORD", "TOKEN_ALICE", "TOKEN_ANTON", "TOKEN_BORIS", "TOKEN_OLGA"]
try:
    with path.open("x", encoding="utf-8") as out:
        path.chmod(0o600)
        for key in keys:
            print(f"{key}={secrets.token_hex(32)}", file=out)
    print("Создан локальный файл .env. Не добавляйте его в Git.")
except FileExistsError:
    print("Используется существующий .env.")
