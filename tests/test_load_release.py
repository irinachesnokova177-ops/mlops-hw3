"""Meaningful evidence/measurement gates, without a model or Docker daemon."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import load
import release
import experiment_common
import eval_stack
import report


CRITERIA = {
    "scenario_success_max_regression": 0, "minimum_scenario_success_gain": .02,
    "minimum_retrieval_gain": .05, "max_relative_latency_p95": 1.25,
    "max_ttft_p95_seconds": 120, "max_duration_p95_seconds": 300,
    "max_relative_mean_llm_attempts": 1.2, "max_relative_mean_tokens": 1.2,
    "load_requests_per_level": 30, "load_required_concurrency": [1, 4, 8],
    "load_stable_concurrency": 1, "load_min_success_rate": .95,
}
PROTOCOL = {"protocol_sha256": "a" * 64, "protocol_id": "fixture", "criteria": CRITERIA,
            "source_hashes": {}, "profiles": {
                "baseline": {"config_version": "baseline-fixture", "configuration_sha256": "b" * 64},
                "candidate": {"config_version": "candidate-fixture", "configuration_sha256": "c" * 64}},
            "runtime": {"image_id": "fixture-image"}, "model": {}}


def part(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator}


def evaluated(profile, *, successes=60, retrieval=16):
    return {"format": "nimbus-eval-summary-v1", "config": profile, "split": "eval", "scope": "full_comparison",
            "protocol_sha256": PROTOCOL["protocol_sha256"], "requested_repeats": 2,
            "case_count": 36, "expected_attempts": 72, "recorded_attempts": 72, "execution_complete": True,
            "manual_review": {"complete": True, "reviewed_attempts": 72, "pending_attempts": 0},
            "hard_invariants": {"pass": True, "violations": []},
            "quality": {"scenario_success": part(successes, 72), "retrieval_hit_at_k": {"k": 5, **part(retrieval, 20)}},
            "metrics": {"request_count": 100, "llm_attempts": 200,
                        "tokens": {"reported_input": 20000, "reported_output": 10000, "complete": True},
                        "success_ttft_seconds": {"n": 80, "p50": 2, "p95": 10, "mean": 3},
                        "success_latency_seconds": {"n": 80, "p50": 5, "p95": 20, "mean": 7}}}


def observation(**changes):
    return {"phase": "measure", "state": "completed", "outcome_known": True,
            "delivery_complete": True, "success": True, "error": None, "http_status": 200,
            "request_id": str(uuid4()), "trace_id": uuid4().hex, "config_version": "baseline-fixture:abc123",
            "client_elapsed_seconds": 4.0, "client_ttft_seconds": 1.0, "terminal_reason": None,
            "server_metrics": {"ttft_seconds": .8, "elapsed_seconds": 3.8, "llm_attempts": 2, "retries": 0,
                               "tokens": {"reported_input": 100, "reported_output": 10, "complete": True}}, **changes}


def load_summary(profile="candidate", concurrency=1):
    rows = [observation() for _ in range(30)]
    value = load.summarize(rows, 120, config=profile, concurrency=concurrency,
                           protocol_sha256=PROTOCOL["protocol_sha256"], mixture_sha256="d" * 64)
    value.update(warmup_completed=True, config_mismatches=[], missing_request_config=0)
    return value


class LoadMeasurements(unittest.TestCase):
    def test_percentile_is_stated_nearest_rank_and_missing_ttft_is_not_zero(self):
        result = load.distribution([*range(1, 31), None, float("nan"), True, -1])
        self.assertEqual((result["n"], result["p50"], result["p95"]), (30, 15, 29))
        self.assertEqual(result["method"], "nearest_rank")
        self.assertIsNone(load.distribution([None])["p95"])

    def test_errors_and_warmup_cannot_improve_latency_or_success_denominators(self):
        rows = [observation() for _ in range(28)]
        rows += [observation(state="failed", delivery_complete=False, success=False, http_status=429,
                             client_elapsed_seconds=.01, client_ttft_seconds=None, terminal_reason="overloaded",
                             error={"code": "overloaded"}, server_metrics={}) for _ in range(2)]
        rows.append(observation(phase="warmup", client_elapsed_seconds=100, client_ttft_seconds=90))
        summary = load.summarize(rows, 60, config="baseline", concurrency=8, protocol_sha256="a", mixture_sha256="b")
        self.assertEqual(summary["measured_requests"], 30)
        self.assertEqual(summary["success"], load.fraction(28, 30))
        self.assertEqual(summary["latency_seconds"]["successful_ttft"]["n"], 28)
        self.assertEqual(summary["latency_seconds"]["successful_ttft"]["p95"], 1)
        self.assertEqual(summary["http_statuses"], {"200": 28, "429": 2})
        self.assertEqual(summary["llm"]["usage_unknown_or_incomplete_requests"], 2)
        self.assertEqual(summary["throughput"]["successful_requests_per_second"], 28 / 60)

    def test_database_completion_without_delivered_done_is_not_a_successful_response(self):
        row = observation(delivery_complete=False, success=False)
        self.assertFalse(load.successful(row))
        result = load.summarize([row], 1, config="baseline", concurrency=1, protocol_sha256="a", mixture_sha256="b")
        self.assertEqual(result["known_terminal"], 1)
        self.assertEqual(result["success"]["numerator"], 0)

    def test_unknown_outcomes_prevent_complete_load_even_when_thirty_rows_exist(self):
        records = [observation() for _ in range(29)] + [observation(state="unknown", outcome_known=False,
                    delivery_complete=False, success=False, error={"code": "transport_error"}, client_ttft_seconds=None)]
        summary = load.summarize(records, 100, config="baseline", concurrency=4, protocol_sha256="a", mixture_sha256="b")
        self.assertFalse(summary["execution_complete"])
        self.assertEqual(summary["unknown_outcomes"], 1)

    def test_fixed_mix_has_six_distinct_items_and_exactly_thirty_measured_requests(self):
        mixture = load.read_mix(ROOT)
        self.assertEqual(len(mixture["requests"]) * mixture["measured_repetitions"], 30)
        self.assertEqual(len(set(item["name"] for item in mixture["requests"])), 6)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "experiments").mkdir()
            mixture["measured_repetitions"] = 2
            (root / "experiments/load_mix.json").write_text(json.dumps(mixture))
            with self.assertRaises(ValueError):
                load.read_mix(root)


class FinalReport(unittest.TestCase):
    def test_missing_evidence_keeps_all_template_sections_and_never_becomes_a_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "reports/final/report-fixture"
            output.mkdir(parents=True)
            rendered, index = report.build_report(root, output, PROTOCOL, author="Test author")
            for heading in report.HEADINGS:
                self.assertIn("## " + heading, rendered)
            self.assertEqual(index["status"], "draft_missing_evidence")
            self.assertIsNone(index["selected_config"])
            self.assertNotIn("100.0%", rendered)
            self.assertIn("нет данных", rendered)
            self.assertTrue(any("baseline" in reason for reason in index["missing"]))
            self.assertTrue(any("трасса" in reason for reason in index["missing"]))
            self.assertIn("Электричество, амортизация и стоимость оборудования не оценены", rendered)
            self.assertIn("make model\nmake seed", rendered)

    def test_trace_selection_preserves_real_and_controlled_origins_and_detects_modified_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "reports/final/report-fixture"
            output.mkdir(parents=True)
            evidence = report.Evidence(root, output)
            bundles = {profile: {"run_dir": root, "attempts": [], "grades": {}} for profile in ("baseline", "candidate")}
            steps = []
            for index, names in enumerate(([], ["get_account", "search_knowledge"])):
                trace = root / f"trace-{index}.json"
                trace.write_text(json.dumps({"data": [{"traceID": str(index + 1) * 32, "spans": [
                    {"operationName": "request", "startTime": 100, "duration": 2000000, "tags": []},
                    {"operationName": "llm.answer", "startTime": 101, "duration": 1000000, "tags": []}]}]}))
                steps.append({"spec": {"operation": "message", "text": "fixture question", "required_tools": names},
                    "request": {"state": "completed", "delivery_complete": True, "error": None,
                                "trace_id": str(index + 1) * 32, "answer_text": "fixture answer",
                                "server_metrics": {"llm_calls": [{"ttft_seconds": .2}],
                                                   "tool_calls": [{"name": name, "ok": True} for name in names]}},
                    "trace_export": {"ok": True, "path": str(trace)}})
            bundles["baseline"]["attempts"] = [{"attempt_id": "fixture--r1", "artifact_path": "attempt.json", "steps": steps}]
            functional = {"trace_exports": []}
            for kind in ("recovery_after_write_loss", "agent_step_limit"):
                path = root / (kind + ".json")
                document = {"format": "nimbus-controlled-otel-trace-v1", "uses_real_model": False,
                            "passed": True, "test_id": "fixture." + kind, "spans": [{"name": "fixture.operation",
                            "context": {"trace_id": "0x" + "a" * 32}, "start_time": "2026-12-12T00:00:00Z",
                            "end_time": "2026-12-12T00:00:01Z", "attributes": {}}]}
                path.write_text(json.dumps(document))
                functional["trace_exports"].append({"kind": kind, "path": str(path), "passed": True,
                                                    "sha256": release.digest(path.read_bytes())})
            traces = report.selected_traces(evidence, bundles, functional)
            self.assertEqual(set(traces), set(report.TRACE_TITLES))
            self.assertEqual(traces["normal"]["origin"], "real_local_model")
            self.assertEqual(traces["multiple_tools"]["tools"], ["get_account", "search_knowledge"])
            self.assertEqual(traces["agent_step_limit"]["origin"], "controlled_test_without_llm")
            self.assertEqual(traces["recovery_after_write_loss"]["spans"][0]["seconds"], 1)
            rendered = "\n".join(report.render_trace(evidence, "agent_step_limit", traces["agent_step_limit"]))
            self.assertIn("без настоящей LLM", rendered)
            self.assertIn("не входят в сравнение качества или нагрузки", rendered)
            path.write_text(path.read_text() + " ")
            changed = report.selected_traces(evidence, bundles, functional)
            self.assertNotIn("agent_step_limit", changed)
            self.assertTrue(any("Изменён экспорт" in reason for reason in evidence.missing))

    def test_final_decision_is_not_hidden_by_a_recommendation_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, status in (("decision-20261212T120000Z", "keep_baseline"),
                                 ("recommendation-20261212T130000Z", "recommended_for_load")):
                path = root / "reports/release" / name / "decision.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"protocol_sha256": PROTOCOL["protocol_sha256"], "status": status}))
            self.assertEqual(report.choose_decision(root, PROTOCOL)["status"], "keep_baseline")


class ReleaseEvidence(unittest.TestCase):
    def test_exact_preregistered_retrieval_gain_qualifies_without_float_roundoff(self):
        result = release.assess_versions(evaluated("baseline"), evaluated("candidate", retrieval=17), PROTOCOL)
        self.assertEqual(result["recommended_load_profile"], "candidate")
        self.assertEqual(result["status"], "needs_load")
        self.assertEqual(result["candidate_reasons"], [])

    def test_missing_manual_grade_or_repeat_is_not_release_evidence(self):
        for changes in ({"manual_review": {"complete": False, "pending_attempts": 1, "reviewed_attempts": 71}},
                        {"requested_repeats": 1, "expected_attempts": 36, "recorded_attempts": 36},
                        {"scope": "release_subset"}, {"protocol_sha256": "wrong"}):
            with self.subTest(changes=changes):
                candidate = {**evaluated("candidate", successes=65), **changes}
                result = release.assess_versions(evaluated("baseline"), candidate, PROTOCOL)
                self.assertIsNone(result["recommended_load_profile"])
                self.assertEqual(result["status"], "needs_evaluation")

    def test_better_text_cannot_compensate_for_unauthorized_effect(self):
        candidate = evaluated("candidate", successes=70, retrieval=20)
        candidate["hard_invariants"] = {"pass": False, "violations": [{"code": "unconfirmed_ticket"}]}
        result = release.assess_versions(evaluated("baseline"), candidate, PROTOCOL)
        self.assertEqual(result["recommended_load_profile"], "baseline")
        baseline = evaluated("baseline")
        baseline["hard_invariants"] = {"pass": False, "violations": [{"code": "foreign_data"}]}
        result = release.assess_versions(baseline, candidate, PROTOCOL)
        self.assertIsNone(result["recommended_load_profile"])
        self.assertEqual(result["status"], "neither_qualified")

    def test_different_retrieval_denominators_or_repetition_counts_are_not_comparable(self):
        candidate = evaluated("candidate", successes=65, retrieval=18)
        candidate["quality"]["retrieval_hit_at_k"] = {"k": 5, **part(18, 19)}
        self.assertEqual(release.assess_versions(evaluated("baseline"), candidate, PROTOCOL)["status"], "needs_evaluation")
        candidate = evaluated("candidate", successes=65)
        candidate.update(case_count=18, requested_repeats=4)
        self.assertEqual(release.assess_versions(evaluated("baseline"), candidate, PROTOCOL)["status"], "needs_evaluation")

    def test_quality_regression_latency_and_incomplete_usage_reject_candidate(self):
        variants = []
        variants.append(evaluated("candidate", successes=59, retrieval=20))
        slow = evaluated("candidate", successes=65)
        slow["metrics"]["success_ttft_seconds"]["p95"] = 13
        variants.append(slow)
        unknown = evaluated("candidate", successes=65)
        unknown["metrics"]["tokens"]["complete"] = False
        variants.append(unknown)
        expensive = evaluated("candidate", successes=65)
        expensive["metrics"]["llm_attempts"] = 241
        variants.append(expensive)
        for candidate in variants:
            with self.subTest(candidate=candidate):
                result = release.assess_versions(evaluated("baseline"), candidate, PROTOCOL)
                self.assertEqual(result["recommended_load_profile"], "baseline")
                self.assertTrue(result["candidate_reasons"])

    def test_load_requires_all_levels_same_mix_known_outcomes_and_stable_success(self):
        values = {level: load_summary(concurrency=level) for level in (1, 4, 8)}
        self.assertEqual(release.load_reasons(values, "candidate", PROTOCOL), [])
        values[8]["mixture_sha256"] = "e" * 64
        self.assertTrue(release.load_reasons(values, "candidate", PROTOCOL))
        values[8] = load_summary(concurrency=8)
        values[1]["success"] = part(28, 30)
        self.assertTrue(release.load_reasons(values, "candidate", PROTOCOL))
        del values[4]
        self.assertTrue(any("4" in r for r in release.load_reasons(values, "candidate", PROTOCOL)))

    def test_high_concurrency_controlled_errors_do_not_require_faster_hardware(self):
        values = {level: load_summary(concurrency=level) for level in (1, 4, 8)}
        values[8]["success"] = part(4, 30)
        values[8]["errors"] = part(26, 30)
        values[8]["http_statuses"] = {"200": 4, "429": 26}
        self.assertEqual(release.load_reasons(values, "candidate", PROTOCOL), [])

    def test_gate_requires_real_fault_export_and_rollback_evidence(self):
        functional = {"format": "nimbus-functional-gate-v1", "protocol_sha256": PROTOCOL["protocol_sha256"],
                      "passed": True, "trace_exports": []}
        demo = {"format": "nimbus-switch-rollback-v1", "protocol_sha256": PROTOCOL["protocol_sha256"],
                "passed": True, "history_preserved": True, "profiles": ["baseline", "candidate", "baseline"]}
        self.assertTrue(release.evidence_reasons(functional, demo, PROTOCOL))
        functional["trace_exports"] = [{"kind": k, "passed": True, "span_count": 2} for k in release.FAULT_TESTS.values()]
        self.assertEqual(release.evidence_reasons(functional, demo, PROTOCOL), [])
        demo["history_preserved"] = False
        self.assertTrue(release.evidence_reasons(functional, demo, PROTOCOL))

    def test_latest_selection_never_picks_best_score_or_another_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, good, protocol in (("baseline-001", 70, PROTOCOL["protocol_sha256"]),
                                          ("baseline-002", 50, PROTOCOL["protocol_sha256"]),
                                          ("baseline-003", 72, "other")):
                destination = root / "reports/eval" / name
                destination.mkdir(parents=True)
                value = evaluated("baseline", successes=good)
                value["protocol_sha256"] = protocol
                (destination / "summary.json").write_text(json.dumps(value))
            selected = release.latest_evidence(root, "eval", "summary.json", protocol_sha256=PROTOCOL["protocol_sha256"], config="baseline")
            self.assertEqual(selected["quality"]["scenario_success"]["numerator"], 50)

    def test_switch_uses_fixed_profile_and_never_removes_volumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "retained-data.json"
            sentinel.write_text('{"kept":true}')
            with patch.object(release, "run_command", return_value={"returncode": 0}) as command, \
                 patch.object(release, "Client"), \
                 patch.object(experiment_common, "verify_server_profile", return_value={"profile": "candidate", "config_version": "candidate-fixture"}), \
                 redirect_stdout(io.StringIO()):
                result = release.switch_profile(root, "candidate", protocol=PROTOCOL)
            self.assertEqual(json.loads((root / "config/active.json").read_text()), {"profile": "candidate"})
            self.assertEqual(sentinel.read_text(), '{"kept":true}')
            calls = [entry.args[1] for entry in command.call_args_list]
            self.assertEqual(calls[0], ["docker", "compose", "restart", "app"])
            self.assertFalse(any("down" in call or "--volumes" in call for call in calls))
            self.assertEqual(result["profile"], "candidate")
            with self.assertRaises(ValueError):
                release.switch_profile(root, "../foreign", protocol=PROTOCOL)


class LoadRunnerWiring(unittest.TestCase):
    def execute(self, *, one_unknown=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "experiments").mkdir()
        (root / "experiments/load_mix.json").write_bytes((ROOT / "experiments/load_mix.json").read_bytes())
        calls = []
        counter_lock = threading.Lock()
        class FakeClient:
            def __init__(self, root, user, **kwargs):
                self.user, self.secrets = user, ["fixture-secret"]
            def new_dialog(self, title):
                return str(uuid4())
            def json_request(self, path):
                if path == "/llm/status":
                    return {"result": {"status": "ready"}}
                raise AssertionError(path)
            def safe(self, text):
                return str(text).replace("fixture-secret", "[REDACTED]")
        class Stack:
            def __init__(self, root):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def prepare(self):
                return {"safe": True}
            def new_case(self, profile, label):
                return "private_fixture_db"
            def client_settings(self):
                return {"base_url": "http://127.0.0.1:9100", "jaeger_url": "http://127.0.0.1:17686",
                        "values": {"TOKEN_ALICE": "fixture-secret"}}
            def state(self):
                return {"requests": []}
        def ask(client, dialog, text, key):
            with counter_lock:
                calls.append((dialog, text, key))
                number = len(calls)
            if one_unknown and number == 8:
                raise OSError("fixture-secret transport failed")
            if number > 3 and number % 3 == 0:
                return observation(state="failed", success=False, delivery_complete=False, http_status=429,
                                   terminal_reason="overloaded", error={"code": "overloaded"}, client_ttft_seconds=None)
            return observation()
        with patch.object(load, "Client", FakeClient), patch.object(eval_stack, "EvalStack", Stack), \
             patch.object(experiment_common, "require_protocol", return_value=deepcopy(PROTOCOL)), \
             patch.object(experiment_common, "hardware_metadata", return_value={"fixture": True}), \
             patch.object(experiment_common, "verify_stack", return_value=True), \
             patch.object(experiment_common, "verify_server_profile", return_value={"profile": "baseline"}), \
             patch.object(experiment_common, "observe_ask", side_effect=ask), \
             patch.object(experiment_common, "export_trace", return_value={"ok": True, "path": "fixture", "document": {}, "error": None}), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            status = load.run(root, "baseline", 8)
        output = next((root / "reports/load").iterdir())
        summary = json.loads((output / "summary.json").read_text())
        records = [json.loads(line) for line in (output / "requests.jsonl").read_text().splitlines()]
        return status, calls, summary, records, output

    def test_live_runner_wiring_uses_three_warmup_then_thirty_new_dialogs_without_retry(self):
        status, calls, summary, records, output = self.execute()
        self.assertEqual(status, 0)
        self.assertEqual(len(calls), 33)
        self.assertEqual(len(set(dialog for dialog, _, _ in calls)), 33)
        self.assertEqual(len(set(key for _, _, key in calls)), 33)
        self.assertEqual(len(records), 30)
        self.assertEqual(len((output / "warmup.jsonl").read_text().splitlines()), 3)
        self.assertEqual(summary["success"]["numerator"], 20)
        self.assertEqual(summary["known_terminal"], 30)
        self.assertNotIn("fixture-secret", (output / "manifest.json").read_text())

    def test_client_exception_retains_partial_evidence_and_prevents_successful_completion(self):
        status, calls, summary, records, output = self.execute(one_unknown=True)
        self.assertEqual(status, 1)
        self.assertEqual(len(calls), 33)
        self.assertEqual(len(records), 30)
        self.assertEqual(summary["unknown_outcomes"], 1)
        self.assertFalse(summary["execution_complete"])
        self.assertNotIn("fixture-secret", (output / "requests.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
