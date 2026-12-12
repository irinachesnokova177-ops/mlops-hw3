"""Explicit ticket approval, canonical review and idempotent CLI contracts."""
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = str(ROOT / "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
import chat
import tickets
import check_step13


DIALOG = "11111111-1111-4111-8111-111111111111"
PROPOSAL = "22222222-2222-4222-8222-222222222222"
REQUEST = "33333333-3333-4333-8333-333333333333"
HASH = "a" * 64
FIELDS = {"service_id": "upload", "subject": "Медленная загрузка", "description": "Загрузка файла report.csv занимает долгое время.", "priority": "P2"}


def proposal(**changes):
    return {"proposal_id": PROPOSAL, "dialog_id": DIALOG, "version": 2, "content_hash": HASH,
            "state": "pending", "ticket_id": None, **FIELDS, **changes}


def confirmed(**changes):
    return {"proposal": proposal(state="created", ticket_id="T1000000"),
            "ticket": {"ticket_id": "T1000000", "user_id": "alice", "tenant_id": "aurora",
                       "status": "open", **FIELDS}, "replayed": False, **changes}


class TicketCli(unittest.TestCase):
    def client(self):
        client = Mock()
        client.safe.side_effect = str
        client.root, client.user = ROOT, "alice"
        return client

    def test_prepare_only_persists_proposal_and_preserves_exact_content(self):
        client = self.client()
        client.json_request.return_value = {"result": proposal()}
        result = tickets.prepare(client, DIALOG, FIELDS)
        self.assertEqual(result["state"], "pending")
        client.json_request.assert_called_once_with("/dialogs/" + DIALOG + "/proposals", FIELDS)
        client.ask.assert_not_called()

    def test_confirmation_is_bound_to_reviewed_id_version_hash_and_stable_key(self):
        client = self.client()
        client.json_request.side_effect = [{"result": proposal()}, {"result": confirmed(), "trace_id": "b" * 32}]
        result = tickets.confirm(client, PROPOSAL)
        self.assertEqual(result["ticket"]["ticket_id"], "T1000000")
        self.assertEqual(client.json_request.call_args.args, ("/proposals/" + PROPOSAL + "/confirm",
            {"version": 2, "content_hash": HASH, "idempotency_key": "confirm:" + PROPOSAL}))
        self.assertEqual(client.json_request.call_count, 2)

    def test_superseded_proposal_never_sends_confirmation(self):
        client = self.client()
        client.json_request.return_value = {"result": proposal(state="superseded")}
        with self.assertRaises(chat.ClientError) as error:
            tickets.confirm(client, PROPOSAL)
        self.assertEqual(error.exception.status, 409)
        client.json_request.assert_called_once()

    def test_unknown_write_outcome_instructs_same_id_without_extra_retry(self):
        client = self.client()
        client.json_request.side_effect = [{"result": proposal()},
            chat.ClientError("unknown", status=503, code="ticket_outcome_unknown")]
        with self.assertRaises(chat.ClientError) as error:
            tickets.confirm(client, PROPOSAL)
        self.assertIn("/confirm " + PROPOSAL, str(error.exception))
        self.assertEqual(client.json_request.call_count, 2)

    def test_different_content_or_ticket_number_is_not_reported_as_success(self):
        client = self.client()
        wrong = confirmed()
        wrong["ticket"]["description"] = "Different content"
        client.json_request.side_effect = [{"result": proposal()}, {"result": wrong}]
        with self.assertRaises(chat.ClientError) as error:
            tickets.confirm(client, PROPOSAL)
        self.assertEqual(error.exception.code, "protocol")

    def test_invalid_identifiers_keys_and_versions_stop_before_write(self):
        client = self.client()
        for value in ("latest", "../other", PROPOSAL + " yes", ""):
            with self.subTest(value=value), self.assertRaises(chat.ClientError):
                tickets.confirm(client, value)
        for key in ("contains spaces", "x" * 201):
            with self.subTest(key=key), self.assertRaises(chat.ClientError):
                tickets.confirm(client, PROPOSAL, key)
        client.json_request.assert_not_called()
        client.json_request.return_value = {"result": proposal(version=True)}
        with self.assertRaises(chat.ClientError):
            tickets.confirm(client, PROPOSAL)
        client.json_request.assert_called_once()

    def test_review_shows_canonical_text_and_only_explicit_confirm_command(self):
        client = self.client()
        output = io.StringIO()
        with redirect_stdout(output):
            tickets.show_proposal(client, proposal(description="Первая строка\nВторая строка"))
        shown = output.getvalue()
        self.assertIn("  Первая строка\n  Вторая строка", shown)
        self.assertIn("/confirm " + PROPOSAL, shown)
        self.assertIn("Обращение ещё не создано", shown)
        client.json_request.assert_not_called()

    def test_plain_yes_is_regular_message_not_confirmation(self):
        with patch.object(chat, "Client") as cls, patch.object(tickets, "confirm") as confirm, \
             patch("builtins.input", side_effect=["да", "/quit"]), redirect_stdout(io.StringIO()):
            client = cls.return_value
            client.new_dialog.return_value = DIALOG
            client.ask.return_value = 0
            self.assertEqual(chat.main([], root=ROOT), 0)
        confirm.assert_not_called()
        self.assertEqual(client.ask.call_args.args[1], "да")
        client.json_request.assert_not_called()

    def test_direct_draft_and_review_do_not_call_language_model(self):
        client = self.client()
        value = "Файл загружается медленно"
        client.json_request.return_value = {"result": proposal(subject=value, description=value)}
        with redirect_stdout(io.StringIO()):
            tickets.chat_command(client, "/draft upload " + value, DIALOG)
        self.assertEqual(client.json_request.call_args.args[0], "/dialogs/" + DIALOG + "/proposals")
        self.assertEqual(client.json_request.call_count, 1)
        client.ask.assert_not_called()
        client.reset_mock()
        client.json_request.return_value = {"result": proposal()}
        with redirect_stdout(io.StringIO()):
            tickets.chat_command(client, "/proposal", DIALOG)
        client.json_request.assert_called_once_with("/dialogs/" + DIALOG + "/proposals/latest")

    def test_sse_proposal_is_reviewed_and_saved_without_becoming_ttft_or_action(self):
        def event(name, data):
            return ("event: " + name + "\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n").encode()
        class Response(io.BytesIO):
            def __init__(self, value):
                super().__init__(value)
                self.headers = Message()
                self.headers["Content-Type"] = "text/event-stream"
        source = Response(b"".join([
            event("accepted", {"request_id": REQUEST, "dialog_id": DIALOG, "trace_id": "b" * 32}),
            event("proposal", proposal()), event("delta", {"text": "Предложение подготовлено."}),
            event("done", {"request_id": REQUEST, "state": "completed"}),
        ]))
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            root = Path(directory)
            (root / ".env").write_text("TOKEN_ALICE=fixture-ticket-secret\n")
            client = chat.Client(root, "alice")
            with patch.object(client, "request", return_value=source) as request, \
                 patch.object(tickets, "confirm") as confirm, redirect_stdout(io.StringIO()) as output:
                self.assertEqual(client.ask(DIALOG, "Подготовь обращение", "prepare-key"), 0)
            confirm.assert_not_called()
            request.assert_called_once()
            record = json.loads(next((root / "reports" / "step11").glob("*.json")).read_text())
            item = next(e for e in record["events"] if e["event"] == "proposal")
            self.assertEqual(item["data"]["proposal_id"], PROPOSAL)
            self.assertGreaterEqual(record["first_delta_seconds"], item["elapsed_seconds"])
            self.assertIn("/confirm " + PROPOSAL, output.getvalue())

    def test_database_evidence_uses_only_generated_marker_and_no_shell(self):
        for marker in ("anything'; DROP TABLE x;--", "short", "a" * 25):
            with self.assertRaises(ValueError):
                check_step13.count_sql(marker)
        response = Mock(stdout="2\n")
        with patch.object(check_step13.subprocess, "run", return_value=response) as run:
            self.assertEqual(check_step13.count_created(ROOT, "a" * 24), 2)
        args = run.call_args.args[0]
        self.assertEqual(args[:5], ["docker", "compose", "exec", "-T", "db"])
        self.assertFalse(run.call_args.kwargs.get("shell", False))
        self.assertEqual(args[-1], check_step13.count_sql("a" * 24))

    def test_user_argument_works_before_or_after_subcommand(self):
        for args in (["--user", "boris", "show", PROPOSAL], ["show", PROPOSAL, "--user", "boris"]):
            with self.subTest(args=args), patch.object(tickets, "Client") as cls, redirect_stdout(io.StringIO()):
                cls.return_value.json_request.return_value = {"result": proposal()}
                self.assertEqual(tickets.main(args, root=ROOT), 0)
                cls.assert_called_once_with(ROOT, "boris")


if __name__ == "__main__":
    unittest.main()
