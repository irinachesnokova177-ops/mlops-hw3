#!/usr/bin/env python3
"""Потоковый клиент NimbusDesk: python3 tools/chat.py --user alice.

Один запрос: --text "Вопрос"; продолжение: --dialog UUID.
Повтор запроса: тот же --dialog, --text и --key либо /retry в чате.
Только стандартная библиотека Python; токены читаются, но не исполняются.
"""
import argparse
from datetime import datetime, timezone
from http.client import HTTPException as HTTPProtocolError
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from urllib.parse import urlsplit
from uuid import UUID, uuid4


BASE_URL = "http://127.0.0.1:9000"
MAX_EVENT_BYTES = 131072
MAX_STREAM_BYTES = 4 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024


class ClientError(Exception):
    def __init__(self, message, *, code="client_error", status=None, request_id=None):
        super().__init__(message)
        self.code, self.status, self.request_id = code, status, request_id


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_env(root):
    """KEY=VALUE, optional export/quotes; no shell execution or substitution."""
    values = {}
    path = root / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, separator, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if separator and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                    value = value[1:-1]
                values[key] = value
    values.update(os.environ)
    return values


def uuid_text(value):
    try:
        return str(UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        raise ClientError("Некорректный идентификатор в ответе приложения.", code="protocol") from None


def redact(value, secrets):
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[СКРЫТО]")
        return value
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {redact(str(key), secrets): redact(child, secrets) for key, child in value.items()}
    return value


def terminal_text(value):
    # Model/document text cannot send terminal escape/control commands.
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", str(value))


class StreamRedactor:
    """Hold only a suffix which could be the start of a known secret."""
    def __init__(self, secrets):
        self.secrets, self.pending = secrets, ""

    def feed(self, text):
        value = redact(self.pending + text, self.secrets)
        hold = 0
        for secret in self.secrets:
            for length in range(min(len(secret)-1, len(value)), hold, -1):
                if value.endswith(secret[:length]):
                    hold = length
                    break
        self.pending = value[-hold:] if hold else ""
        return value[:-hold] if hold else value

    def finish(self):
        result, self.pending = redact(self.pending, self.secrets), ""
        return result


def _json_load(raw):
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError):
        raise ClientError("Приложение вернуло некорректный JSON.", code="protocol") from None
    if not isinstance(data, dict):
        raise ClientError("Ожидался JSON-объект приложения.", code="protocol")
    return data


def sse_events(response):
    """Bounded SSE parser; comments/heartbeat/id are not answer fragments."""
    event, lines, event_bytes, total = "message", [], 0, 0
    while True:
        raw = response.readline(MAX_EVENT_BYTES + 1)
        if not raw:
            if lines:
                yield event, _json_load(b"\n".join(lines))
            return
        total += len(raw)
        event_bytes += len(raw)
        if total > MAX_STREAM_BYTES or event_bytes > MAX_EVENT_BYTES:
            raise ClientError("Поток приложения превысил допустимый размер.", code="response_limit")
        line = raw.rstrip(b"\r\n")
        if not line:
            if lines:
                yield event, _json_load(b"\n".join(lines))
            event, lines, event_bytes = "message", [], 0
        elif line.startswith(b"event:"):
            try:
                event = line[6:].strip().decode("ascii")
            except UnicodeError:
                raise ClientError("Некорректное имя события SSE.", code="protocol") from None
        elif line.startswith(b"data:"):
            value = line[5:]
            lines.append(value[1:] if value.startswith(b" ") else value)


class Client:
    def __init__(self, root, user, *, base_url=BASE_URL, settings=None):
        self.root, self.user = Path(root), user
        address = urlsplit(base_url)
        if (address.scheme != "http" or address.hostname not in ("127.0.0.1", "localhost")
                or address.username or address.password or address.path not in ("", "/")
                or address.query or address.fragment):
            raise ClientError("Клиент подключается только к локальному стенду.", code="configuration")
        self.base_url = base_url.rstrip("/")
        values = read_env(self.root) if settings is None else dict(settings)
        self.token = values.get("TOKEN_" + user.upper(), "")
        if not self.token or any(ord(char) < 32 for char in self.token):
            raise ClientError("Учебный токен пользователя не задан. Выполните make up и проверьте .env.", code="configuration")
        self.secrets = sorted({value for key, value in values.items() if value and
                               any(part in key.upper() for part in ("TOKEN", "PASSWORD", "API_KEY"))},
                              key=len, reverse=True)
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def safe(self, value):
        return terminal_text(redact(str(value), self.secrets))

    def request(self, path, body=None, *, stream=False, timeout=15, method=None):
        encoded = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = Request(self.base_url + path, data=encoded, method=method, headers={
            "Authorization": "Bearer " + self.token,
            "Accept": "text/event-stream" if stream else "application/json",
            "Content-Type": "application/json",
        })
        try:
            return self.opener.open(request, timeout=timeout)
        except HTTPError as error:
            # Read bounded application JSON, never headers, URLs or traceback.
            try:
                raw = error.read(MAX_JSON_BYTES + 1)
                data = _json_load(raw) if len(raw) <= MAX_JSON_BYTES else {}
            except (ClientError, OSError):
                data = {}
            finally:
                error.close()
            detail = data.get("detail", data)
            code, request_id, message = "http_error", None, "Приложение отклонило запрос."
            if isinstance(detail, str):
                message = detail
            elif isinstance(detail, dict):
                if isinstance(detail.get("message"), str):
                    message = detail["message"]
                if isinstance(detail.get("code"), str):
                    code = detail["code"]
                if isinstance(detail.get("request_id"), str):
                    try:
                        request_id = uuid_text(detail["request_id"])
                    except ClientError:
                        pass
            raise ClientError(self.safe(message), code=self.safe(code), status=error.code, request_id=request_id) from None
        except (URLError, OSError, HTTPProtocolError, TimeoutError, socket.timeout):
            raise ClientError("Не удалось соединиться с приложением. Проверьте make health.", code="connection") from None

    def json_request(self, path, body=None, *, timeout=15, method=None):
        with self.request(path, body, timeout=timeout, method=method) as response:
            raw = response.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise ClientError("JSON приложения превышает допустимый размер.", code="response_limit")
        return _json_load(raw)

    def new_dialog(self, title="Диалог NimbusDesk"):
        data = self.json_request("/dialogs", {"title": title[:200]})
        result = data.get("result")
        if not isinstance(result, dict):
            raise ClientError("Не удалось прочитать созданный диалог.", code="protocol")
        return uuid_text(result.get("dialog_id"))

    def save_report(self, path, record):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = redact(record, self.secrets)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
            return True
        except (OSError, UnicodeError):
            print("Не удалось сохранить файл результата.", file=sys.stderr)
            return False

    def ask(self, dialog_id, text, key):
        started = time.monotonic()
        timestamp = datetime.now(timezone.utc)
        path = self.root / "reports" / "step11" / ("client-" + timestamp.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8] + ".json")
        record = {"format": "nimbus-cli-v1", "started_at": timestamp.isoformat(), "user": self.user,
                  "dialog_id": dialog_id, "idempotency_key": key, "text": text, "events": [],
                  "request_id": None, "trace_id": None, "first_delta_seconds": None}
        print("\nДиалог: " + dialog_id + "\nКлюч запроса: " + key, flush=True)
        if not self.save_report(path, record):
            return 2
        terminal, failed, printed_answer = False, False, False
        redactor = StreamRedactor(self.secrets)
        try:
            with self.request("/dialogs/" + dialog_id + "/ask", {"text": text, "idempotency_key": key},
                              stream=True, timeout=900) as response:
                if not response.headers.get("Content-Type", "").lower().startswith("text/event-stream"):
                    raise ClientError("Ожидался поток SSE. Проверьте установку шага 11.", code="protocol")
                for event, data in sse_events(response):
                    if event not in ("accepted", "status", "proposal", "delta", "done", "error"):
                        raise ClientError("Приложение прислало неизвестное событие SSE.", code="protocol")
                    if event == "delta":
                        if not isinstance(data.get("text"), str):
                            raise ClientError("Некорректный фрагмент ответа.", code="protocol")
                        if data["text"] and record["first_delta_seconds"] is None:
                            record["first_delta_seconds"] = time.monotonic()-started
                        data = {**data, "text": redactor.feed(data["text"])}
                    safe_data = redact(data, self.secrets)
                    record["events"].append({"elapsed_seconds": time.monotonic()-started,
                                             "event": event, "data": safe_data})
                    if event == "accepted":
                        record["request_id"] = uuid_text(data.get("request_id"))
                        if data.get("dialog_id") is not None and uuid_text(data["dialog_id"]) != dialog_id:
                            raise ClientError("Приложение указало другой диалог.", code="protocol")
                        record["trace_id"] = data.get("trace_id")
                        print("Запрос: " + record["request_id"], flush=True)
                        if data.get("replayed"):
                            print("Сохранённый результат повторного запроса:", flush=True)
                        self.save_report(path, record)
                    elif event == "status":
                        # Status is service information, never a text answer.
                        message = data.get("message") or data.get("phase") or data.get("stage") or data.get("state")
                        if message:
                            print("[" + self.safe(message) + "]", flush=True)
                    elif event == "proposal":
                        # Only the canonical server record is shown for approval.
                        # Receiving a proposal never confirms or creates a ticket.
                        from tickets import show_proposal
                        show_proposal(self, data.get("proposal", data))
                        self.save_report(path, record)
                    elif event == "delta":
                        if data["text"]:
                            print(terminal_text(data["text"]), end="", flush=True)
                            printed_answer = True
                    elif event in ("done", "error"):
                        terminal = True
                        record["terminal_event"], record["terminal_data"] = event, safe_data
                        if not record["request_id"] and data.get("request_id"):
                            record["request_id"] = uuid_text(data["request_id"])
                        failed = event == "error" or data.get("state") != "completed"
                        break
                if not terminal:
                    raise ClientError("Поток оборвался без итогового события. Повтор: /retry с тем же ключом.", code="incomplete_stream")
        except KeyboardInterrupt:
            record["client_error"] = {"code": "client_interrupt", "message": "Клиент закрыл поток по Ctrl+C."}
            failed = True
        except ClientError as error:
            record["client_error"] = {"code": error.code, "message": self.safe(str(error)), "http_status": error.status}
            if error.request_id:
                record["request_id"] = error.request_id
            failed = True
        except (URLError, OSError, HTTPProtocolError, TimeoutError, socket.timeout):
            record["client_error"] = {"code": "connection_lost", "message": "Соединение прервано. Повтор: /retry с тем же ключом."}
            failed = True
        finally:
            tail = redactor.finish()
            if tail:
                print(terminal_text(tail), end="", flush=True)
                record["redacted_delta_tail"] = tail
                printed_answer = True
            if printed_answer:
                print()
            if failed and record["request_id"]:
                try:
                    polled = self.json_request("/requests/" + record["request_id"], timeout=5)
                    record["status_after_stream"] = redact(polled.get("result", polled), self.secrets)
                except (ClientError, OSError, HTTPProtocolError, KeyboardInterrupt):
                    record["status_after_stream"] = {"state": "unknown"}
            record["elapsed_seconds"] = time.monotonic()-started
            saved = self.save_report(path, record)
        if record.get("client_error"):
            print("Ошибка клиента: " + self.safe(record["client_error"]["message"]), file=sys.stderr)
        elif failed:
            data = record.get("terminal_data", {})
            print("Запрос завершён без полного ответа: " + self.safe(data.get("message") or data.get("terminal_reason") or data.get("code") or data.get("state")), file=sys.stderr)
        else:
            print("Ответ завершён.")
        polled = record.get("status_after_stream")
        if isinstance(polled, dict):
            print("Состояние после закрытия потока: " + self.safe(polled.get("state", "unknown")))
            if polled.get("state") == "running":
                print("Сервер ещё завершает запрос; состояние проверено один раз. Повторите /retry позже.")
        trace_id = record["trace_id"]
        if isinstance(trace_id, str) and re.fullmatch(r"[0-9a-f]{32}", trace_id):
            print("Трасса: http://127.0.0.1:16686/trace/" + trace_id)
        if saved:
            print("Результат и события: " + str(path.relative_to(self.root)))
        return 2 if not saved else (1 if failed else 0)


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", choices=("alice", "anton", "olga", "boris"), default="alice")
    parser.add_argument("--dialog", help="Продолжить существующий диалог UUID.")
    parser.add_argument("--text", help="Один вопрос вместо интерактивного чата.")
    parser.add_argument("--key", help="Повторить запрос с прежним idempotency_key.")
    args = parser.parse_args(argv)
    if args.key is not None and args.text is None:
        parser.error("--key используется вместе с --text; в интерактивном чате есть /retry.")
    if args.key is not None and not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", args.key):
        parser.error("Ключ должен содержать 1–200 латинских букв, цифр или символов _ . : -.")
    if args.text is not None and not 1 <= len(args.text.strip()) <= 4000:
        parser.error("Вопрос должен содержать от 1 до 4000 символов.")
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        client = Client(root, args.user)
        dialog_id = uuid_text(args.dialog) if args.dialog else client.new_dialog()
        if args.text is not None:
            return client.ask(dialog_id, args.text.strip(), args.key or uuid4().hex)
        print("Пользователь: " + args.user + "\nДиалог: " + dialog_id)
        print("Напишите вопрос. /new — новый диалог, /retry — повтор последнего запроса, /quit — выход.")
        print("Память: /remember KEY ТЕКСТ, /update KEY ТЕКСТ, /forget KEY, /memory [ВОПРОС].")
        print("Обращения: /proposal [ID], /confirm ID; /draft СЕРВИС ОПИСАНИЕ — подготовить вручную.")
        last = None
        while True:
            try:
                text = input("\nВы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nЧат закрыт.")
                return 0
            if not text:
                continue
            if text == "/quit":
                return 0
            if text == "/new":
                dialog_id = client.new_dialog()
                print("Новый диалог: " + dialog_id)
                continue
            if text == "/retry":
                if last is None:
                    print("Пока нет запроса для повтора.")
                    continue
                client.ask(*last)
                continue
            if text.split(maxsplit=1)[0] in ("/remember", "/update", "/forget", "/memory"):
                from memory import chat_command
                try:
                    chat_command(client, text)
                except ClientError as error:
                    print("Память: " + client.safe(str(error)), file=sys.stderr)
                continue
            if text.split(maxsplit=1)[0] in ("/proposal", "/confirm", "/draft"):
                from tickets import chat_command
                try:
                    chat_command(client, text, dialog_id)
                except ClientError as error:
                    print("Обращение: " + client.safe(str(error)), file=sys.stderr)
                continue
            if text.startswith("/"):
                print("Команды: /new, /retry, /quit, /remember KEY ТЕКСТ, /update KEY ТЕКСТ, /forget KEY, /memory [ВОПРОС], /proposal [ID], /confirm ID, /draft СЕРВИС ОПИСАНИЕ.")
                continue
            if len(text) > 4000:
                print("Сократите вопрос до 4000 символов.")
                continue
            last = (dialog_id, text, uuid4().hex)
            client.ask(*last)
    except ClientError as error:
        print("Ошибка: " + str(error), file=sys.stderr)
        return 1
    except (OSError, HTTPProtocolError, UnicodeError):
        print("Не удалось прочитать настройки или выполнить запрос к локальному приложению.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nЧат закрыт.")
        return 130


if __name__ == "__main__":
    # Memory commands reuse this client and the same exception class.
    sys.modules.setdefault("chat", sys.modules[__name__])
    raise SystemExit(main())
