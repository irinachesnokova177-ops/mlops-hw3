import json
from pathlib import Path


# Находим папку с исходными данными
data = Path(__file__).resolve().parents[1] / "data"


# Загружаем информацию о пользователях
state = json.loads(
    (data / "service_state.json").read_text(encoding="utf-8")
)


# Ищем пользователя Alice
alice = next(
    user
    for user in state["identities"]
    if user["user_id"] == "alice"
)


# Находим организацию Alice
account = next(
    organization
    for organization in state["accounts"]
    if organization["tenant_id"] == alice["tenant_id"]
)


print("Организация:", account["name"])
print("Тариф:", account["plan"])


# Читаем документацию
documents = (
    data / "knowledge.jsonl"
).read_text(encoding="utf-8").splitlines()


# Находим актуальный документ о размере файла
for line in documents:
    document = json.loads(line)

    if (
        document["document_id"] == "upload_limits"
        and document["status"] == "current"
    ):
        print("Документ:", document["document_id"])
        print("Версия:", document["version"])
        print("Правила:", document["text"])