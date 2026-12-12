"""Development checker: scoped read-only evidence and failures stay failures.

These checks mock local HTTP and Docker subprocess calls. They do not claim
anything about an actual model's semantic choice of review/revise/general.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = str(ROOT / "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
import chat
import check_step13_fix as checker

DIALOG = "11111111-1111-4111-8111-111111111111"
REQUEST = "33333333-3333-4333-8333-333333333333"


def evidence(**changes):
    return {"dialog_id": DIALOG, "proposal_count": 0, "proposals": [],
            "external_operations": [], **changes}


class Response(io.BytesIO):
    headers = {"Content-Type": "text/event-stream; charset=utf-8"}


def stream(events):
    return Response(b"".join(("event: " + name + "\ndata: "
        + json.dumps(data, ensure_ascii=False) + "\n\n").encode("utf-8") for name, data in events))


class TicketDialogChecker(unittest.TestCase):
    def client(self):
        result = Mock()
        result.safe.side_effect = str
        result.save_report.return_value = True
        result.secrets = []
        return result

    def test_database_evidence_is_read_only_and_scope_is_canonical_uuid(self):
        result = SimpleNamespace(stdout=json.dumps(evidence()))
        with patch.object(checker.subprocess, "run", return_value=result) as run:
            saved = checker.database_evidence(ROOT, DIALOG.upper())
        args, options = run.call_args.args, run.call_args.kwargs
        command = args[0]
        self.assertIsInstance(command, list)
        self.assertNotEqual(options.get("shell"), True)
        self.assertEqual(command[:7], ["docker", "compose", "exec", "-T", "db", "psql", "-XqtA"])
        self.assertTrue(command[-1].startswith("BEGIN READ ONLY;"))
        self.assertIn("statement_timeout='5000ms'", command[-1])
        self.assertTrue(command[-1].endswith(" COMMIT;"))
        self.assertNotRegex(command[-1].upper(), r"\b(?:INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER)\b")
        self.assertIn("p.dialog_id='" + DIALOG + "'::uuid", command[-1])
        self.assertEqual(options["timeout"], 15)
        self.assertTrue(options["check"])
        self.assertEqual(saved["result"]["dialog_id"], DIALOG)

    def test_invalid_dialog_never_reaches_subprocess_and_wrong_result_cannot_pass(self):
        with patch.object(checker.subprocess, "run") as run:
            for unsafe in ("../other", DIALOG + "'; DELETE FROM agent_dialogs; --", "", "latest"):
                with self.subTest(value=unsafe), self.assertRaises(chat.ClientError):
                    checker.database_evidence(ROOT, unsafe)
            run.assert_not_called()
        result = SimpleNamespace(stdout=json.dumps(evidence(dialog_id=REQUEST)))
        with patch.object(checker.subprocess, "run", return_value=result), self.assertRaises(chat.ClientError) as caught:
            checker.database_evidence(ROOT, DIALOG)
        self.assertEqual(caught.exception.code, "database_evidence")

    def test_inspector_authenticates_ownership_before_local_database_read(self):
        client = self.client()
        with patch.object(checker, "Client", return_value=client):
            item = checker.Check(ROOT, "alice")
        denied = chat.ClientError("Предложение недоступно", status=404)
        with patch.object(checker, "latest", side_effect=denied), patch.object(checker, "database_evidence") as read:
            with self.assertRaises(chat.ClientError):
                item.inspect(DIALOG)
            read.assert_not_called()
        client.request.assert_not_called()

    def test_completed_llm_claim_is_recorded_as_failure_not_a_grounded_ticket_reply(self):
        client = self.client()
        answer = "Тикет успешно создан."
        metrics = {"answer_source": "llm", "llm_attempts": 1,
                   "llm_calls": [{"phase": "ticket_routing"}], "ttft_seconds": .1, "elapsed_seconds": .2}
        done = {"state": "completed", "answer_text": answer, "metrics": metrics, "config_version": "fixture"}
        client.request.return_value = stream([
            ("accepted", {"request_id": REQUEST, "trace_id": "a" * 32}),
            ("delta", {"text": answer}), ("done", done),
        ])
        client.json_request.return_value = {"result": {"state": "completed"}}
        with patch.object(checker, "Client", return_value=client):
            item = checker.Check(ROOT, "alice")
        with redirect_stdout(io.StringIO()):
            attempt = item.ask("fixture", DIALOG, "да")
        observations = {entry["name"]: entry["ok"] for entry in item.report["checks"]}
        self.assertFalse(observations["fixture: статус сформирован сервером"])
        self.assertEqual(attempt["done"], done)
        self.assertTrue(client.save_report.called)
        self.assertEqual(len(item.report["attempts"]), 1)

    def test_any_failed_check_yields_nonzero_exit_and_persists_failure(self):
        client = self.client()
        def failed_smoke(item):
            item.check("Смысловой сценарий не выполнен", False)
        with patch.object(checker, "Client", return_value=client), patch.object(checker.Check, "smoke", failed_smoke):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = checker.main([], root=ROOT)
        self.assertEqual(code, 1)
        report = client.save_report.call_args.args[1]
        self.assertEqual((report["passed"], report["total"]), (0, 1))
        self.assertFalse(report["checks"][0]["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
