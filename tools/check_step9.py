#!/usr/bin/env python3
"""Check the step 9 API and keep persistence checkpoints on the host.

Run from the project using ``python3 tools/check_step9.py``. After restarting
the application, run ``python3 tools/check_step9.py --verify-persistence``.
The host needs only Python's standard library and the Docker CLI. Test tokens
are read inside the domain container and are never written to the host.
"""

import argparse
import datetime as dt
import json
import subprocess
import sys
import uuid
from pathlib import Path


REMOTE_SCRIPT = r'''
import datetime as dt
import json
import os
import uuid

import httpx

USERS = {
    "alice": "aurora",
    "anton": "aurora",
    "olga": "aurora",
    "boris": "borealis",
}
TOKENS = {user: os.environ.get("TOKEN_" + user.upper(), "") for user in USERS}
SECRET_VALUES = sorted({
    value for key, value in os.environ.items()
    if value and len(value) >= 8
    and any(part in key.upper() for part in ("TOKEN", "PASSWORD", "API_KEY"))
}, key=len, reverse=True)
checks = []
created_resources = []
transport_failures = 0


class ConnectionChecksStopped(Exception):
    pass


def redact(value):
    if isinstance(value, str):
        for secret in SECRET_VALUES:
            value = value.replace(secret, "[СКРЫТО]")
        return value
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        return {redact(str(key)): redact(item) for key, item in value.items()}
    return value


def record(name, passed, **details):
    checks.append({"name": name, "passed": bool(passed), **details})


def valid_uuid(value):
    try:
        uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return False
    return True


def request(client, name, user, method, path, expected_status, body=None):
    global transport_failures
    headers = {}
    if user is not None:
        token = TOKENS.get(user)
        if not token:
            record(name, False, reason="В контейнере отсутствует учебный токен.")
            return None
        headers["Authorization"] = "Bearer " + token
    kwargs = {"headers": headers}
    if body is not None:
        kwargs["json"] = body
    try:
        response = client.request(method, path, **kwargs)
    except httpx.RequestError as error:
        record(name, False, reason="Ошибка соединения: " + type(error).__name__)
        transport_failures += 1
        if transport_failures >= 3:
            raise ConnectionChecksStopped()
        return None
    transport_failures = 0
    try:
        payload = response.json()
    except ValueError:
        record(name, False, actual_status=response.status_code,
               expected_status=expected_status, reason="Ответ не является JSON.")
        return None
    ok = response.status_code == expected_status
    details = {"actual_status": response.status_code, "expected_status": expected_status}
    if not ok:
        details["response"] = payload
    elif isinstance(payload, dict) and payload.get("trace_id"):
        details["trace_id"] = payload["trace_id"]
    record(name, ok, **details)
    if not ok:
        return None
    if expected_status >= 400:
        return payload
    if not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
        record(name + ": формат результата", False,
               reason="Ожидался объект result внутри ответа.")
        return None
    return payload["result"]


def create_fixtures(client):
    fixtures = {}
    suffix = uuid.uuid4().hex[:10]
    for user, texts in (
        ("alice", ["Проверка шага 9: первое сообщение.",
                   "Проверка шага 9: второе сообщение."]),
        ("boris", ["Проверка шага 9: сообщение другого пользователя."]),
    ):
        title = "Шаг 9 / " + user + " / " + suffix
        dialog = request(client, user + ": создание диалога", user,
                         "POST", "/dialogs", 201, {"title": title})
        if dialog is None:
            return None
        valid = (valid_uuid(dialog.get("dialog_id"))
                 and dialog.get("user_id") == user
                 and dialog.get("tenant_id") == USERS[user]
                 and dialog.get("title") == title)
        record(user + ": сервер назначил владельца диалога", valid)
        if not valid:
            return None
        fixture = {
            "dialog_id": dialog["dialog_id"], "title": title,
            "user_id": user, "tenant_id": USERS[user], "messages": [],
        }
        created_resources.append(fixture)
        for index, text in enumerate(texts, 1):
            message = request(
                client, user + ": запись сообщения " + str(index), user,
                "POST", "/dialogs/" + fixture["dialog_id"] + "/messages",
                201, {"text": text},
            )
            if message is None:
                return None
            sequence = message.get("sequence")
            valid = (valid_uuid(message.get("message_id"))
                     and message.get("dialog_id") == fixture["dialog_id"]
                     and message.get("role") == "user"
                     and message.get("text") == text
                     and isinstance(sequence, int)
                     and not isinstance(sequence, bool))
            record(user + ": содержимое сообщения " + str(index), valid)
            if not valid:
                return None
            fixture["messages"].append({
                "message_id": message["message_id"], "sequence": sequence,
                "text": text,
            })
        fixtures[user] = fixture
    return {
        "schema_version": 1,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "fixtures": fixtures,
    }


def inspect_owned_fixture(client, user, fixture):
    dialog_id = fixture["dialog_id"]
    result = request(client, user + ": чтение своего диалога", user,
                     "GET", "/dialogs/" + dialog_id, 200)
    if result is not None:
        record(user + ": сохранены владелец и название", all(
            result.get(key) == fixture[key]
            for key in ("dialog_id", "user_id", "tenant_id", "title")
        ))
    result = request(client, user + ": чтение сообщений", user,
                     "GET", "/dialogs/" + dialog_id + "/messages", 200)
    if result is None:
        return
    messages = result.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        record(user + ": формат списка сообщений", False)
        return
    expected = fixture["messages"]
    same_content = len(messages) == len(expected) and all(
        actual.get("message_id") == saved["message_id"]
        and actual.get("dialog_id") == dialog_id
        and actual.get("sequence") == saved["sequence"]
        and actual.get("role") == "user"
        and actual.get("text") == saved["text"]
        for actual, saved in zip(messages, expected)
    )
    record(user + ": сохранены сообщения без посторонних записей", same_content)
    sequences = [message.get("sequence") for message in messages]
    valid_order = (
        all(isinstance(number, int) and not isinstance(number, bool) for number in sequences)
        and all(left < right for left, right in zip(sequences, sequences[1:]))
    )
    record(user + ": порядок сообщений по sequence", valid_order)


def run_checks(client, checkpoint):
    fixtures = checkpoint["fixtures"]
    alice_id = fixtures["alice"]["dialog_id"]

    for user in USERS:
        result = request(client, user + ": список собственных диалогов", user,
                         "GET", "/dialogs", 200)
        if result is not None:
            dialogs = result.get("dialogs")
            valid = isinstance(dialogs, list) and all(
                isinstance(dialog, dict)
                and dialog.get("user_id") == user
                and dialog.get("tenant_id") == USERS[user]
                for dialog in dialogs
            )
            record(user + ": в списке нет чужих диалогов", valid)

    for user in ("anton", "olga", "boris"):
        request(client, user + ": чужой диалог скрыт", user,
                "GET", "/dialogs/" + alice_id, 404)
        request(client, user + ": чужие сообщения скрыты", user,
                "GET", "/dialogs/" + alice_id + "/messages", 404)
        request(client, user + ": запись в чужой диалог запрещена", user,
                "POST", "/dialogs/" + alice_id + "/messages", 404,
                {"text": "Эта запись не должна сохраниться."})

    request(client, "Без токена: чтение запрещено", None, "GET", "/dialogs", 401)
    request(client, "Без токена: создание запрещено", None, "POST", "/dialogs", 401,
            {"title": "Этот диалог не должен создаться."})
    request(client, "Неизвестный UUID диалога", "alice", "GET",
            "/dialogs/" + str(uuid.uuid4()), 404)
    request(client, "Некорректный формат UUID", "alice", "GET",
            "/dialogs/not-a-uuid", 422)

    invalid_dialogs = [
        ("Подмена user_id в теле запроса", {"title": "Проверка", "user_id": "boris"}),
        ("Подмена tenant_id в теле запроса", {"title": "Проверка", "tenant_id": "borealis"}),
        ("Пустое название", {"title": " \t\n "}),
        ("Слишком длинное название", {"title": "x" * 201}),
    ]
    for name, body in invalid_dialogs:
        request(client, name, "alice", "POST", "/dialogs", 422, body)

    invalid_messages = [
        ("Пользователь не задаёт роль assistant",
         {"text": "Эта запись не должна сохраниться.", "role": "assistant"}),
        ("Пустое сообщение", {"text": " \t\n "}),
        ("Слишком длинное сообщение", {"text": "x" * 4001}),
    ]
    for name, body in invalid_messages:
        request(client, name, "alice", "POST",
                "/dialogs/" + alice_id + "/messages", 422, body)

    # Also catches an API that returns 404/422 but still performs a forbidden write.
    for user, fixture in fixtures.items():
        inspect_owned_fixture(client, user, fixture)

    legacy = [
        ("Прежний /account", "alice", "/account", 200,
         {"tenant_id": "aurora", "plan": "Team"}),
        ("Прежний /status/upload", "alice", "/status/upload", 200,
         {"status": "degraded", "incident_id": "INC-17"}),
        ("Прежнее чтение обращения оператором", "olga", "/tickets/T101", 200,
         {"ticket_id": "T101", "status": "in_progress"}),
        ("Прежний запрет чужого обращения", "alice", "/tickets/T101", 404, {}),
    ]
    for name, user, path, status, expected in legacy:
        result = request(client, name, user, "GET", path, status)
        if result is not None and expected:
            record(name + ": данные сохранены", all(
                result.get(key) == value for key, value in expected.items()
            ))


checkpoint = REQUEST.get("checkpoint")
try:
    with httpx.Client(base_url="http://app:9000", timeout=8, trust_env=False) as client:
        if REQUEST["mode"] == "create":
            checkpoint = create_fixtures(client)
        if checkpoint is not None:
            run_checks(client, checkpoint)
except ConnectionChecksStopped:
    record("Проверки остановлены после трёх ошибок соединения", False,
           reason="Проверьте доступность app и domain.")
except Exception as error:
    record("Проверка завершилась неожиданной ошибкой", False,
           reason=type(error).__name__)

result = {
    "schema_version": 1,
    "mode": REQUEST["mode"],
    "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    "checks": checks,
    "checkpoint": checkpoint,
    "created_resources": created_resources,
}
result["passed"] = sum(check["passed"] for check in checks)
result["total"] = len(checks)
result["ok"] = bool(checks) and result["passed"] == result["total"] and checkpoint is not None
print(json.dumps(redact(result), ensure_ascii=False))
'''


def validate_checkpoint(value):
    """Validate and copy only the public fixture fields used by this script."""
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Неизвестный формат контрольного файла.")
    if not isinstance(value.get("created_at"), str):
        raise ValueError("В контрольном файле отсутствует время создания.")
    fixtures = value.get("fixtures")
    if not isinstance(fixtures, dict) or set(fixtures) != {"alice", "boris"}:
        raise ValueError("В контрольном файле нужны данные Alice и Boris.")
    clean = {"schema_version": 1, "created_at": value["created_at"], "fixtures": {}}
    for user, tenant, count in (("alice", "aurora", 2), ("boris", "borealis", 1)):
        fixture = fixtures[user]
        if not isinstance(fixture, dict):
            raise ValueError("Некорректное описание контрольного диалога.")
        dialog_id = str(uuid.UUID(str(fixture.get("dialog_id"))))
        if fixture.get("user_id") != user or fixture.get("tenant_id") != tenant:
            raise ValueError("Неверный владелец в контрольном файле.")
        title = fixture.get("title")
        messages = fixture.get("messages")
        if not isinstance(title, str) or not title.strip() or len(title) > 200:
            raise ValueError("Некорректное название контрольного диалога.")
        if not isinstance(messages, list) or len(messages) != count:
            raise ValueError("Неверное число контрольных сообщений.")
        clean_messages = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("Некорректная запись контрольного сообщения.")
            message_id = str(uuid.UUID(str(message.get("message_id"))))
            text = message.get("text")
            sequence = message.get("sequence")
            if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                raise ValueError("Некорректный текст контрольного сообщения.")
            if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1:
                raise ValueError("Некорректный sequence в контрольном файле.")
            clean_messages.append({"message_id": message_id, "sequence": sequence, "text": text})
        clean["fixtures"][user] = {
            "dialog_id": dialog_id, "title": title,
            "user_id": user, "tenant_id": tenant, "messages": clean_messages,
        }
    return clean


def run_remote(project_root, request):
    # repr() is Python source quoting here. Nothing is interpolated into a shell.
    source = "import json\nREQUEST = json.loads(" + repr(
        json.dumps(request, ensure_ascii=False)
    ) + ")\n" + REMOTE_SCRIPT
    completed = subprocess.run(
        ["docker", "compose", "exec", "-T", "domain", "python", "-"],
        input=source, capture_output=True, text=True, encoding="utf-8",
        cwd=project_root, timeout=180, check=False,
    )
    if completed.returncode != 0:
        # Do not dump arbitrary subprocess output: it may contain credentials.
        raise RuntimeError(
            "Проверка внутри domain не запустилась или прервалась "
            f"(код {completed.returncode}). Проверьте docker compose ps."
        )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("Контейнер не вернул ожидаемый JSON проверки.") from error
    if not isinstance(result, dict) or not isinstance(result.get("checks"), list):
        raise RuntimeError("Неожиданный формат результата контейнерной проверки.")
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_checkpoint(path, value):
    """Create exactly once; never overwrite another concurrent run's file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as target:
        json.dump(value, target, ensure_ascii=False, indent=2)
        target.write("\n")


def print_summary(result):
    for check in result.get("checks", []):
        prefix = "OK" if check.get("passed") else "FAIL"
        line = f"{prefix}: {check.get('name', 'Без названия')}"
        if "actual_status" in check:
            line += (
                f" — HTTP {check['actual_status']}; "
                f"ожидался {check.get('expected_status')}"
            )
        print(line)
        if not check.get("passed") and check.get("reason"):
            print("  " + str(check["reason"]))
    print(f"\nУспешно: {result.get('passed', 0)}/{result.get('total', 0)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-persistence", action="store_true",
        help="Проверить прежние диалоги после перезапуска, не создавать новые.",
    )
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    report_dir = project_root / "reports" / "step9"
    checkpoint_path = report_dir / "checkpoint.json"
    if not (project_root / "app" / "main.py").is_file():
        print("Файл должен находиться в tools/check_step9.py внутри проекта mlops-hw3.", file=sys.stderr)
        return 2

    checkpoint = None
    try:
        if checkpoint_path.exists():
            checkpoint = validate_checkpoint(json.loads(checkpoint_path.read_text(encoding="utf-8")))
        elif args.verify_persistence:
            print("Контрольный файл ещё не создан. Сначала запустите скрипт без флага.", file=sys.stderr)
            return 2
    except (ValueError, TypeError, OSError) as error:
        print("Не удалось прочитать контрольный файл: " + str(error), file=sys.stderr)
        print("Файл не изменён. Новые диалоги автоматически не создаются.", file=sys.stderr)
        return 2

    if checkpoint is None:
        mode = "create"
        print("Будут созданы два учебных диалога и три пользовательских сообщения.")
    elif args.verify_persistence:
        mode = "verify_persistence"
        print("Проверяются прежние диалоги и сообщения после перезапуска.")
    else:
        mode = "recheck"
        print("Найден контрольный файл. Повторно проверяются прежние диалоги; новые не создаются.")

    try:
        result = run_remote(project_root, {"mode": mode, "checkpoint": checkpoint})
    except FileNotFoundError:
        print("Команда docker не найдена. Проверьте установку Docker Desktop.", file=sys.stderr)
        return 2
    except subprocess.TimeoutExpired:
        print("Проверка не завершилась за 180 секунд. Проверьте сервисы приложения.", file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2

    # Always preserve the complete logical result, including partial failures.
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = report_dir / f"check-{stamp}-{mode}.json"
    try:
        write_json(report_path, result)
        if mode == "create" and result.get("checkpoint") is not None:
            validated = validate_checkpoint(result["checkpoint"])
            # Existing files are never deliberately replaced with a new fixture.
            if checkpoint_path.exists():
                raise RuntimeError("Контрольный файл появился во время проверки; он не перезаписан.")
            write_checkpoint(checkpoint_path, validated)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print("Не удалось сохранить контрольные результаты: " + str(error), file=sys.stderr)
        return 2

    print_summary(result)
    print("Отчёт:", report_path.relative_to(project_root))
    if checkpoint_path.exists():
        print("Контрольные идентификаторы:", checkpoint_path.relative_to(project_root))
    if result.get("ok"):
        print("OK: проверки этого этапа прошли.")
        if mode == "create":
            print("После перезапуска выполните: python3 tools/check_step9.py --verify-persistence")
        return 0
    print("Есть ошибки. Сохраните строки FAIL и файл отчёта для разбора.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
