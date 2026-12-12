"""A process selects one database; requests and model arguments cannot change it."""
import os
import re


def database_name():
    value = os.environ.get("NIMBUS_DB_NAME", "nimbus")
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", value):
        raise ValueError("Некорректное имя базы данных NimbusDesk")
    return value


def evaluation_database():
    return os.environ.get("NIMBUS_EVAL_MODE") == "1" and database_name().startswith("hw3_eval_")
