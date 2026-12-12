"""CLI contracts with mocked HTTP objects; no server or model required."""
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nimbus_chat", ROOT / "tools" / "chat.py")
chat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chat)

DIALOG = "11111111-1111-4111-8111-111111111111"
OTHER = "33333333-3333-4333-8333-333333333333"
REQUEST_ID = "22222222-2222-4222-8222-222222222222"
TRACE = "a" * 32
TOKEN = "cli-test-secret-token-long-value"


def event(name, payload):
    return ("event: " + name + "\ndata: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode()


class Response(io.BytesIO):
    def __init__(self, data, interrupt=False):
        super().__init__(data)
        self.headers = Message()
        self.headers["Content-Type"] = "text/event-stream"
        self.interrupt = interrupt

    def readline(self, size=-1):
        value = super().readline(size)
        if not value and self.interrupt:
            raise KeyboardInterrupt
        return value


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.root = Path(self.temp.name)
        (self.root / ".env").write_text("TOKEN_ALICE=" + TOKEN + "\n", encoding="utf8")
        self.env = patch.dict("os.environ", {}, clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_env_is_literal_and_environment_override_wins(self):
        (self.root / ".env").write_text("export TOKEN_ALICE='literal-$(do-not-execute)'\nIGNORED\n# comment\nX=\"value\"\n")
        values = chat.read_env(self.root)
        self.assertEqual(values["TOKEN_ALICE"], "literal-$(do-not-execute)")
        self.assertEqual(values["X"], "value")
        with patch.dict("os.environ", {"TOKEN_ALICE": "override"}):
            self.assertEqual(chat.read_env(self.root)["TOKEN_ALICE"], "override")

    def test_parser_comments_and_multiline_data_are_not_answer(self):
        source = Response(b': heartbeat\n\nevent: delta\ndata: {\ndata: "text": "hello"}\n\n')
        self.assertEqual(list(chat.sse_events(source)), [("delta", {"text": "hello"})])
        too_big = Response(b"data: " + b"x" * (chat.MAX_EVENT_BYTES+1))
        with self.assertRaises(chat.ClientError):
            list(chat.sse_events(too_big))

    def test_completed_replay_prints_answer_once_and_persists_redacted_events(self):
        parts = [event("accepted", {"request_id": REQUEST_ID, "dialog_id": DIALOG, "trace_id": TRACE, "replayed": True}),
                 event("delta", {"text": "Ответ " + TOKEN[:10]}),
                 event("delta", {"text": TOKEN[10:]}),
                 event("done", {"request_id": REQUEST_ID, "state": "completed", "answer_text": "Ответ " + TOKEN})]
        response = Response(b"".join(parts))
        client = chat.Client(self.root, "alice")
        output = io.StringIO()
        with patch.object(client, "request", return_value=response) as request, redirect_stdout(output):
            code = client.ask(DIALOG, "Вопрос", "stable-key")
        self.assertEqual(code, 0)
        self.assertTrue(response.closed)
        self.assertEqual(output.getvalue().count("Ответ [СКРЫТО]"), 1)
        self.assertNotIn(TOKEN, output.getvalue())
        self.assertEqual(request.call_args.args[1], {"text": "Вопрос", "idempotency_key": "stable-key"})
        report_path = next((self.root / "reports" / "step11").glob("*.json"))
        raw = report_path.read_text()
        self.assertNotIn(TOKEN, raw)
        report = json.loads(raw)
        self.assertEqual(report["request_id"], REQUEST_ID)
        self.assertEqual(report["terminal_data"]["state"], "completed")
        self.assertIsNotNone(report["first_delta_seconds"])

    def test_interrupt_closes_connection_polls_once_and_does_not_resubmit(self):
        response = Response(event("accepted", {"request_id": REQUEST_ID, "dialog_id": DIALOG, "trace_id": TRACE}), interrupt=True)
        client = chat.Client(self.root, "alice")
        with patch.object(client, "request", return_value=response) as request, \
             patch.object(client, "json_request", return_value={"result": {"state": "cancelled"}}) as poll, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = client.ask(DIALOG, "Вопрос", "cancel-key")
        self.assertEqual(code, 1)
        self.assertTrue(response.closed)
        request.assert_called_once()
        poll.assert_called_once_with("/requests/" + REQUEST_ID, timeout=5)
        record = json.loads(next((self.root / "reports" / "step11").glob("*.json")).read_text())
        self.assertEqual(record["client_error"]["code"], "client_interrupt")
        self.assertEqual(record["status_after_stream"]["state"], "cancelled")

    def test_retry_after_new_dialog_reuses_exact_original_scope(self):
        with patch.object(chat, "Client") as cls, patch("builtins.input", side_effect=["Вопрос", "/new", "/retry", "/quit"]), redirect_stdout(io.StringIO()):
            client = cls.return_value
            client.new_dialog.side_effect = [DIALOG, OTHER]
            client.ask.return_value = 0
            code = chat.main([], root=self.root)
        self.assertEqual(code, 0)
        self.assertEqual(client.ask.call_count, 2)
        self.assertEqual(client.ask.call_args_list[0], client.ask.call_args_list[1])
        self.assertEqual(client.ask.call_args_list[0].args[0], DIALOG)


if __name__ == "__main__":
    unittest.main(verbosity=2)
