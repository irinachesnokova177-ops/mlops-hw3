#!/usr/bin/env python3
"""Create one private internal confirmation key; preserve all existing settings."""
import fcntl
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile


NAME = "TICKET_API_KEY"


def validate(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,512}", value):
        raise ValueError("TICKET_API_KEY должен содержать 32–512 латинских букв, цифр, символов _ или -.")
    return value


def existing_key(raw):
    found = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if separator and key.strip() == NAME:
            value = value.strip()
            if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                value = value[1:-1]
            found.append(value)
    if len(found) > 1:
        raise ValueError("TICKET_API_KEY повторяется в .env; оставьте одну настройку.")
    return found[0] if found else None


def prepare(root=None, environ=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    environ = os.environ if environ is None else environ
    path = root / ".env"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Сначала выполните python3 tools/prepare.py: нужен обычный локальный файл .env.")
    temporary = None
    with path.open("r+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        raw = path.read_text(encoding="utf-8")
        selected = environ.get(NAME) if NAME in environ else existing_key(raw)
        if selected is not None:
            validate(selected)
            print("Используется существующий внутренний ключ подтверждения обращений.")
            return False
        value = secrets.token_urlsafe(32)
        output = raw + ("" if not raw or raw.endswith("\n") else "\n") + NAME + "=" + value + "\n"
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                             prefix=".env-ticket-key-", delete=False) as target:
                temporary = Path(target.name)
                os.fchmod(target.fileno(), 0o600)
                target.write(output)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    print("В .env добавлен внутренний ключ подтверждения обращений. Значение не выводится.")
    return True


def main():
    try:
        prepare()
        return 0
    except (ValueError, OSError, UnicodeError) as error:
        message = str(error) if isinstance(error, ValueError) else "Не удалось обновить локальные настройки подтверждения."
        print(message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
