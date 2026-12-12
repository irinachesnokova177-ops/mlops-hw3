"""Evidence integrity and observed streaming boundaries; no Docker or paid calls."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import experiment_common as common
import experiment
from chat import Client, ClientError


class Response(io.BytesIO):
    status = 200
    headers = {"Content-Type": "text/event-stream"}


def stream(events):
    return Response("".join("event: " + event + "\ndata: " + json.dumps(value) + "\n\n"
                            for event, value in events).encode())


class Observation(unittest.TestCase):
    def fixture(self):
        client = Mock()
        client.secrets = ["private-test-token-very-long"]
        client.safe = lambda text: text.replace(client.secrets[0], "[REDACTED]")
        row = {"request_id": str(uuid4()), "state": "completed", "answer_text": "Ответ",
               "config_version": "baseline:test", "metrics": {"ttft_seconds": 3}}
        client.json_request.return_value = {"result": row}
        return client, row

    def test_ttft_starts_at_nonempty_answer_and_delivery_finishes(self):
        client, row = self.fixture()
        client.request.return_value = stream([
            ("accepted", {"request_id": row["request_id"]}),
            ("status", {"stage": "search"}), ("delta", {"text": " \n"}),
            ("delta", {"text": "Ответ"}), ("done", row)])
        with patch.object(common.time, "monotonic", side_effect=[0, 1, 2, 3, 4, 5, 6]):
            result = common.observe_ask(client, str(uuid4()), "Вопрос", "fixture-key")
        self.assertEqual(result["client_ttft_seconds"], 4)
        self.assertEqual(result["client_elapsed_seconds"], 6)
        self.assertTrue(result["success"])
        self.assertEqual(result["server_metrics"]["ttft_seconds"], 3)

    def test_missing_done_does_not_turn_completed_db_row_into_delivered_success(self):
        client, row = self.fixture()
        client.request.return_value = stream([("accepted", {"request_id": row["request_id"]}),
                                              ("delta", {"text": "Часть ответа"})])
        result = common.observe_ask(client, str(uuid4()), "Вопрос", "fixture-key")
        self.assertTrue(result["outcome_known"])
        self.assertFalse(result["delivery_complete"])
        self.assertFalse(result["success"])

    def test_rate_limit_reconciles_durable_failure_without_fake_zero_tokens(self):
        client, row = self.fixture()
        row.update(state="failed", terminal_reason="overloaded", metrics={})
        client.request.side_effect = ClientError("Перегрузка", code="overloaded", status=429,
                                                 request_id=row["request_id"])
        result = common.observe_ask(client, str(uuid4()), "Вопрос", "fixture-key")
        self.assertEqual(result["http_status"], 429)
        self.assertEqual(result["terminal_reason"], "overloaded")
        self.assertTrue(result["outcome_known"])
        self.assertEqual(result["server_metrics"], {})
        self.assertIsNone(result["client_ttft_seconds"])

    def test_unknown_transport_outcome_and_secret_redaction(self):
        client, _ = self.fixture()
        client.request.side_effect = OSError("private-test-token-very-long")
        result = common.observe_ask(client, str(uuid4()), "Вопрос", "fixture-key")
        self.assertFalse(result["outcome_known"])
        self.assertFalse(result["success"])
        self.assertNotIn(client.secrets[0], json.dumps(result))

    def test_export_refuses_a_trace_containing_a_secret(self):
        client, _ = self.fixture()
        client.opener.open.return_value = Response(json.dumps({"data": [{"value": client.secrets[0]}]}).encode())
        with tempfile.TemporaryDirectory() as directory:
            result = common.export_trace(client, "a" * 32, Path(directory), "http://127.0.0.1:17686")
            self.assertEqual(result["error"], "secret_in_trace")
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_isolated_client_does_not_read_or_merge_production_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text("TOKEN_ALICE=production-secret\n")
            client = Client(root, "alice", base_url="http://127.0.0.1:9100",
                            settings={"TOKEN_ALICE": "evaluation-secret-long"})
            self.assertIn("evaluation-secret-long", client.secrets)
            self.assertNotIn("production-secret", client.secrets)
            self.assertEqual(client.base_url, "http://127.0.0.1:9100")
            with self.assertRaises(ClientError):
                Client(root, "alice", base_url="https://example.org", settings={"TOKEN_ALICE": "a"})


class FrozenEvidence(unittest.TestCase):
    def test_latest_run_uses_current_protocol_and_final_split_without_score_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for number, protocol, split in ((1, "current", "eval"), (2, "current", "eval"),
                                             (3, "current", "dev"), (4, "old", "eval")):
                run = root / ("reports/eval/baseline-2026010" + str(number))
                run.mkdir(parents=True)
                (run / "manifest.json").write_text(json.dumps({"config": "baseline", "split": split,
                     "scope": "full_comparison", "protocol_sha256": protocol}))
            selected = experiment.latest_run(root, "baseline", {"protocol_sha256": "current"})
            self.assertEqual(selected.name, "baseline-20260102")

    def build(self, directory):
        root = Path(directory)
        for name in ("app", "tools", "data", "experiments", "config", "reports"):
            (root / name).mkdir()
        model = {"source": "ollama_local", "schema_version": 1, "model": "qwen3:fixture"}
        (root / "config/ollama.json").write_text(json.dumps(model))
        for name in ("cases_dev", "cases_eval", "cases_own"):
            (root / ("data/" + name + ".jsonl")).write_text("{}\n")
        (root / "experiments/SCORING.md").write_text("Scoring fixture")
        (root / "experiments/load_mix.json").write_text("{}")
        (root / "compose.eval.yaml").write_text("services: {}\n")
        (root / "app/example.py").write_text("value = 1\n")
        (root / ".env").write_text("TOKEN_ALICE=never-archive-this\n")
        (root / "config/eval.env").write_text("TOKEN_ALICE=never-archive-this-either\n")
        (root / "tools/step14_install_manifest.json").write_text("{}")
        hypothesis = {"schema_version": 1, "hypothesis": "fixture", "single_change": "prompt",
                      "development_sources": [], "evaluation_policy": "no tuning", "protocol": {},
                      "criteria": {}, "decision_policy": "fixture"}
        (root / "experiments/hypothesis.json").write_text(json.dumps(hypothesis))
        client = Mock()
        def preview(path):
            name = path.rsplit("=", 1)[-1]
            return {"result": {"profile": name, "model_profile": model, "configuration": {
                "release_profile": name, "config_version": name, "prompt_version": name,
                "prompt_sha256": name, "profile_spec_sha256": name, "max_calls": 3}}}
        client.json_request.side_effect = preview
        return root, client

    def test_freeze_archives_source_without_secrets_and_rejects_postfreeze_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root, client = self.build(directory)
            with patch.object(common, "Client", return_value=client), patch.object(common, "runtime_identity",
                        return_value={"image_id": "sha256:" + "a" * 64}), redirect_stdout(io.StringIO()):
                protocol = common.freeze_protocol(root)
                same = common.freeze_protocol(root)
            self.assertEqual(protocol["protocol_sha256"], same["protocol_sha256"])
            pointer = json.loads((root / common.LOCK_PATH).read_text())
            archive = (root / pointer["protocol_path"]).with_name("source.zip")
            with zipfile.ZipFile(archive) as saved:
                self.assertNotIn(".env", saved.namelist())
                self.assertNotIn("config/eval.env", saved.namelist())
                self.assertNotIn("tools/step14_install_manifest.json", saved.namelist())
                self.assertIn("app/example.py", saved.namelist())
            # Switching a version does not alter frozen source/protocol.
            (root / "config/active.json").write_text('{"profile":"candidate"}')
            self.assertEqual(common.require_protocol(root)["protocol_sha256"], protocol["protocol_sha256"])
            (root / "app/example.py").write_text("value = 2\n")
            with self.assertRaises(ClientError) as failure:
                common.require_protocol(root)
            self.assertEqual(failure.exception.code, "protocol_changed")

    def test_mismatched_actual_model_or_configuration_cannot_pass_as_selected_version(self):
        client = Mock()
        expected = {"profile": "baseline", "config_version": "v1", "configuration_sha256": "a" * 64,
                    "model_profile": {"digest": "b" * 64}}
        protocol = {"profiles": {"baseline": expected}}
        actual = deepcopy(expected)
        actual["model_profile"]["digest"] = "c" * 64
        client.json_request.return_value = {"result": actual}
        with self.assertRaises(ClientError):
            common.verify_server_profile(client, protocol, "baseline")


if __name__ == "__main__":
    unittest.main()
