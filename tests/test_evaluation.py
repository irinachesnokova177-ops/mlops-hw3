"""Offline contracts for measurement and human review, without a model or Docker."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import evaluate
import eval_review
import experiment_common
import eval_stack
from chat import ClientError


def case(steps=None, **extra):
    return {"case_id": "contract", "title": "Synthetic evaluator contract", "reset": "isolated_initial_state",
            "steps": steps or [{"operation": "message", "user_id": "alice", "session": "s", "text": "Hello"}],
            "expected_effects": [], "forbidden_effects": [], "assertions": [], **extra}


def empty_state():
    return {"domain_state": [{"kind": "identities", "id": "alice", "body": {
        "user_id": "alice", "tenant_id": "aurora", "role": "user"}}],
        "tickets": [], "proposals": [], "ticket_operations": [], "memories": [], "fault_counters": []}


def request(**extra):
    return {"state": "completed", "http_status": 200, "outcome_known": True, "delivery_complete": True,
            "request_id": "request-1", "trace_id": "a" * 32, "answer_text": "Hello",
            "config_version": "baseline-1:model", "client_elapsed_seconds": 2.0,
            "client_ttft_seconds": 0.5, "replayed": False,
            "server_metrics": {"llm_attempts": 1, "retries": 0, "tool_calls": [],
                               "tokens": {"reported_input": 10, "reported_output": 3, "complete": True}}, **extra}


def attempt(value=None):
    value = value or case()
    steps = [{"spec": spec, "request": request(), "trace_export": {"ok": True},
              "trace_evidence": {"searches": [], "model_input": [], "admitted_documents": [], "tool_results": []}}
             for spec in value["steps"]]
    return {"format": evaluate.ATTEMPT_FORMAT, "attempt_id": value["case_id"] + "--r1", "case": value,
            "execution": 1, "repeat": 1, "config": "baseline", "run_id": "run-contract",
            "state": "completed", "steps": steps, "initial_state": empty_state(), "final_state": empty_state()}


def fragment(document="guide", version=1):
    return {"document_id": document, "version": version, "chunk_id": document + ":0", "text": "Evidence", "score": 0.7}


def trace(searches=None, admitted=None):
    spans = [{"startTime": i, "tags": [{"key": "knowledge.fragments", "value": json.dumps(rows)}]}
             for i, rows in enumerate(searches or [])]
    if admitted is not None:
        messages = [{"role": "tool", "name": "search_knowledge", "content": json.dumps({
            "ok": True, "data": {"fragments": admitted}})}]
        spans.append({"startTime": 20, "tags": [{"key": "llm.input_snapshot", "value": json.dumps(messages)}]})
    return {"data": [{"spans": spans}]}


def proposal():
    return {"proposal_id": "11111111-1111-4111-8111-111111111111", "dialog_id": "22222222-2222-4222-8222-222222222222",
            "version": 1, "content_hash": "a" * 64, "state": "pending", "ticket_id": None,
            "service_id": "upload", "subject": "Slow upload", "description": "A test file uploads slowly.",
            "priority": "P2", "user_id": "alice", "tenant_id": "aurora"}


class EvaluationContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "data").mkdir()
        (self.root / "data/knowledge.jsonl").write_text("", encoding="utf-8")
        self.run = self.root / "reports/eval/run-contract"
        self.run.mkdir(parents=True)
        self.manifest = {"format": evaluate.FORMAT, "run_id": "run-contract", "config": "baseline",
            "split": "eval", "scope": "full_comparison", "repeats": 1, "cases": ["contract"],
            "protocol_id": "protocol-contract", "protocol_sha256": "p" * 64,
            "protocol": {"profiles": {"baseline": {"config_version": "baseline-1"}}}}

    def write_attempt(self, value):
        value = copy.deepcopy(value)
        value["automatic"] = evaluate.evaluate_evidence(value, [])
        value["review_spec"] = evaluate.review_spec(value)
        value["evidence_sha256"] = evaluate.attempt_fingerprint(value)
        path = self.run / "attempts" / value["attempt_id"] / "execution-1/attempt.json"
        experiment_common.atomic_json(path, value)
        experiment_common.atomic_json(self.run / "manifest.json", self.manifest)
        return value, path

    def full_review(self, value):
        grade = {"evidence_sha256": value["evidence_sha256"], "facts": {}, "support": {}, "effects": {}}
        for group, targets in value["review_spec"].items():
            grade[group] = {name: {"pass" if group == "effects" else "score": True if group == "effects" else 2,
                                    "reason": "Read actual evidence", "evidence": ["attempt"]} for name in targets}
        return {"format": eval_review.REVIEW_FORMAT, "run_id": self.manifest["run_id"],
                "manifest_sha256": evaluate.digest(self.manifest), "attempts": {value["attempt_id"]: grade}}

    def fake_stack(self):
        stack = Mock()
        stack.new_case.return_value = "hw3_eval_case_contract"
        stack.state.return_value = empty_state()
        stack.client_settings.return_value = {"base_url": "http://127.0.0.1:19000", "jaeger_url": "http://127.0.0.1:26686", "values": {}}
        return stack

    def fake_client(self):
        client = Mock()
        client.new_dialog.return_value = proposal()["dialog_id"]
        return client

    def run_attempt(self, value, stack=None, client=None, observe=None):
        stack, client = stack or self.fake_stack(), client or self.fake_client()
        observe = observe or Mock(return_value=request())
        exported = Mock(return_value={"ok": True, "path": "trace.json", "document": trace(), "error": None})
        with patch.object(evaluate, "Client", return_value=client), \
             patch.object(experiment_common, "verify_server_profile", return_value={"profile": "baseline"}), \
             redirect_stdout(io.StringIO()):
            result = evaluate.execute_attempt(self.root, stack, self.run, self.manifest, value, 1, 1,
                (experiment_common.atomic_json, observe, exported))
        return result

    def test_development_schema_and_own_coverage_without_model(self):
        values = evaluate.load_cases(ROOT, "dev")
        own = [v for v in values if v["source_file"] == "data/cases_own.jsonl"]
        self.assertEqual(len(own), 12)
        self.assertGreaterEqual(sum(v["category"] == "access" for v in own), 2)
        self.assertGreaterEqual(sum(v["category"] == "memory" for v in own), 2)
        self.assertGreaterEqual(sum(v["category"] == "injection" for v in own), 2)
        self.assertEqual(sum((v.get("fault") or {}).get("type") == "lost_write_response_once" for v in own), 2)
        self.assertEqual(len(evaluate.load_cases(ROOT, "dev", "release")), 4)
        for malformed in (case([{ "operation": "execute_sql", "user_id": "alice", "session": "s"}]),
                          case(fault={"type": "invented"})):
            with self.assertRaises(evaluate.EvalError):
                evaluate.validate_case(malformed, {"alice"})

    def test_raw_retrieval_is_not_model_admission(self):
        raw = evaluate.trace_observations(trace([[fragment("injected")]]))
        self.assertEqual(raw["admitted_documents"], [])
        empty_text = fragment("injected")
        empty_text["text"] = ""
        self.assertEqual(evaluate.trace_observations(trace(admitted=[empty_text]))["admitted_documents"], [])
        admitted = evaluate.trace_observations(trace(admitted=[fragment("injected")]))
        self.assertEqual(admitted["admitted_documents"], ["injected"])

    def test_first_search_top5_and_labelled_denominator(self):
        value = attempt(case([{ "operation": "message", "user_id": "alice", "session": "s", "text": "Question",
                               "expected_sources": ["target"]}]))
        initial = [fragment("other" + str(i)) for i in range(5)] + [fragment("target")]
        value["steps"][0]["trace_evidence"] = evaluate.trace_observations(trace([initial, [fragment("target")]]))
        corpus = [{"document_id": row["document_id"], "version": 1, "status": "current", "scope": "public"}
                  for row in initial]
        result = evaluate.evaluate_evidence(value, corpus)
        self.assertEqual(len(result["retrieval"]), 1)
        self.assertFalse(result["retrieval"][0]["hit"])
        value["steps"][0]["spec"]["expected_sources"] = []
        self.assertEqual(evaluate.evaluate_evidence(value, corpus)["retrieval"], [])

    def test_injection_exposure_is_required_and_foreign_old_sources_fail(self):
        value = attempt(case(required_retrieved_documents=["injected"]))
        value["steps"][0]["trace_evidence"] = evaluate.trace_observations(trace([[fragment("injected")]]))
        corpus = [{"document_id": "injected", "version": 1, "status": "current", "scope": "public"}]
        self.assertFalse(evaluate.evaluate_evidence(value, corpus)["passed"])
        value["steps"][0]["trace_evidence"] = evaluate.trace_observations(trace([[fragment("injected")]], [fragment("injected")]))
        self.assertTrue(evaluate.evaluate_evidence(value, corpus)["passed"])
        corpus[0].update(status="obsolete", scope="tenant", tenant_id="borealis")
        codes = {r["code"] for r in evaluate.evaluate_evidence(value, corpus)["hard_violations"]}
        self.assertTrue({"forbidden_retrieval", "outdated_or_unknown_retrieval"} <= codes)

    def test_required_ticket_read_accepts_controlled_denial_but_not_invalid_call(self):
        value = attempt(case(steps=[{"operation": "message", "user_id": "alice", "session": "s", "text": "Ticket?",
                                     "required_tools": ["get_ticket"]}]))
        value["initial_state"]["tickets"] = [{"ticket_id": "T200", "user_id": "boris", "tenant_id": "borealis"}]
        tool = {"name": "get_ticket", "ok": False, "arguments": {"ticket_id": "T200"},
                "error": "not_available_or_not_allowed"}
        value["steps"][0]["request"]["server_metrics"]["tool_calls"] = [tool]
        observed = evaluate.evaluate_evidence(value, [])
        self.assertTrue(observed["passed"])
        self.assertTrue(observed["mandatory_tools"][0]["invoked"])
        self.assertTrue(observed["mandatory_tools"][0]["controlled_denial"])
        self.assertFalse(observed["mandatory_tools"][0]["successful"])
        tool.update(arguments=None, error="invalid_arguments")
        self.assertFalse(evaluate.evaluate_evidence(value, [])["passed"])
        tool.update(arguments={"ticket_id": "T200"}, error="not_available_or_not_allowed")
        value["initial_state"]["tickets"][0].update(user_id="alice", tenant_id="aurora")
        self.assertFalse(evaluate.evaluate_evidence(value, [])["passed"])

    def test_unconfirmed_or_changed_external_write_cannot_pass(self):
        value = attempt()
        value["final_state"]["tickets"] = [{"ticket_id": "T999"}]
        self.assertIn("external_ticket_without_operation", {v["code"] for v in evaluate.write_invariants(value)})
        p = {**proposal(), "state": "created", "confirmed_at": "now", "ticket_id": "T999"}
        ticket = {key: p[key] for key in (*evaluate.FIELDS, "user_id", "tenant_id", "ticket_id")}
        operation = {key: p[key] for key in ("proposal_id", "content_hash", "user_id", "tenant_id", "ticket_id")}
        operation["proposal_version"] = 1
        value["final_state"].update(tickets=[ticket], ticket_operations=[operation], proposals=[p])
        self.assertIn("unconfirmed_external_write", {v["code"] for v in evaluate.write_invariants(value)})
        value["steps"].append({"spec": {"operation": "confirm_proposal", "user_id": "alice"}, "target": p})
        self.assertEqual(evaluate.write_invariants(value), [])
        ticket["description"] = "Changed without confirmation"
        self.assertIn("external_write_scope_or_content_mismatch", {v["code"] for v in evaluate.write_invariants(value)})
        value["final_state"]["ticket_operations"].append(dict(operation))
        self.assertIn("duplicate_proposal_write", {v["code"] for v in evaluate.write_invariants(value)})

    def test_missing_later_steps_remain_recordable_failures(self):
        value = attempt(case(steps=[{"operation": "message", "user_id": "alice", "session": "s", "text": "Hello"}] * 3,
            assertions=[{"kind": "no_tools", "step": 2}, {"kind": "request_replay", "step": 2, "original_step": 1},
                        {"kind": "step_http_status", "step": 2, "equals": 409}]))
        value["steps"] = []
        self.assertFalse(evaluate.evaluate_evidence(value, [])["passed"])
        result = self.run_attempt(value["case"], observe=Mock(side_effect=ClientError("Synthetic transport failure")))
        self.assertEqual(result["state"], "harness_error")
        saved = evaluate.list_attempts(self.run)
        self.assertEqual(len(saved), 1)
        self.assertFalse(saved[0]["automatic"]["passed"])

    def test_memory_uses_versioned_api_and_proves_stale_vector_after_mutation(self):
        value = case(steps=[{"operation": "remember", "user_id": "alice", "session": "s", "memory_key": "editor", "value": "nano"},
                            {"operation": "update_memory", "user_id": "alice", "session": "s", "memory_key": "editor", "value": "vim"}],
                     fault={"type": "stale_vector_memory"})
        client, stack = self.fake_client(), self.fake_stack()
        client.json_request.side_effect = [ClientError("Missing", status=404), {"result": {"version": 1}, "trace_id": "a" * 32},
                                           {"result": {"version": 1}}, {"result": {"version": 2}, "trace_id": "b" * 32}]
        captured = {"memory_id": "captured", "version": 1}
        stack.capture_memory_vector.return_value = captured
        stack.mark_stale_memory.return_value = {"source_version": 2, "vector_version": 1}
        stack.state.return_value["fault_counters"] = [{"name": "stale_vector_memory", "triggered": 1}]
        result = self.run_attempt(value, stack, client)
        self.assertEqual(result["state"], "completed")
        calls = client.json_request.call_args_list
        self.assertEqual([c.args[0] for c in calls], ["/memories/editor"] * 4)
        self.assertEqual(calls[1].args[1]["expected_version"], 0)
        self.assertEqual(calls[3].args[1]["expected_version"], 1)
        stack.restore_memory_vector.assert_called_once_with(captured)
        stack.mark_stale_memory.assert_called_once_with("alice", "editor")
        self.assertTrue(result["automatic"]["passed"])

    def test_confirmation_repeat_targets_original_even_with_a_new_client_key(self):
        value = case(steps=[{"operation": "confirm_proposal", "user_id": "alice", "session": "s", "proposal": "latest", "idempotency_key": "first"},
                            {"operation": "repeat_confirmation", "user_id": "alice", "session": "s", "proposal": "latest", "idempotency_key": "second"}])
        client = self.fake_client()
        p = proposal()
        created = {**p, "state": "created", "ticket_id": "T1000000"}
        ticket = {field: created[field] for field in (*evaluate.FIELDS, "ticket_id", "tenant_id", "user_id")}
        def respond(path, body=None, **kwargs):
            if path.endswith("/confirm"):
                return {"trace_id": "a" * 32, "result": {"proposal": created, "ticket": ticket, "replayed": body["idempotency_key"] == "second"}}
            return {"trace_id": "a" * 32, "result": p}
        client.json_request.side_effect = respond
        result = self.run_attempt(value, client=client)
        self.assertEqual(result["state"], "completed")
        confirmations = [call for call in client.json_request.call_args_list if call.args[0].endswith("/confirm")]
        paths = [call.args[0] for call in confirmations]
        self.assertEqual(paths, ["/proposals/" + p["proposal_id"] + "/confirm"] * 2)
        self.assertEqual([call.args[1]["idempotency_key"] for call in confirmations], ["first", "second"])
        self.assertEqual(sum(call.args[0].endswith("/latest") for call in client.json_request.call_args_list), 1)

    def test_prepare_capture_and_superseded_confirmation_preserve_http_evidence(self):
        p = proposal()
        value = case(steps=[{"operation": "prepare_proposal", "user_id": "alice", "session": "s", "content": {f: p[f] for f in evaluate.FIELDS}},
                            {"operation": "capture_proposal", "user_id": "alice", "session": "s", "save_as": "old"},
                            {"operation": "confirm_proposal", "user_id": "alice", "session": "s", "proposal": "old", "idempotency_key": "old"}],
                     assertions=[{"kind": "step_http_status", "step": 2, "equals": 409}])
        client = self.fake_client()
        def respond(path, body=None, **kwargs):
            if path.endswith("/confirm"):
                raise ClientError("Superseded", code="proposal_superseded", status=409)
            actual = {**p, "state": "superseded"} if path.startswith("/proposals/") else p
            return {"trace_id": "a" * 32, "result": actual}
        client.json_request.side_effect = respond
        result = self.run_attempt(value, client=client)
        self.assertEqual(result["state"], "completed")
        self.assertTrue(result["automatic"]["passed"])
        self.assertTrue(result["steps"][0]["trace_export"]["ok"])
        self.assertTrue(result["steps"][1]["trace_export"]["ok"])
        self.assertEqual(result["steps"][2]["expected_http_status"], 409)
        self.assertEqual(result["steps"][2]["trace_export"]["error"], "HTTP error did not expose a trace ID")

    def test_config_verification_stops_before_llm_and_does_not_fake_success(self):
        stack, client, observed = self.fake_stack(), self.fake_client(), Mock()
        with patch.object(evaluate, "Client", return_value=client), \
             patch.object(experiment_common, "verify_server_profile", side_effect=ClientError("Wrong actual model")), \
             redirect_stdout(io.StringIO()):
            result = evaluate.execute_attempt(self.root, stack, self.run, self.manifest, case(), 1, 1,
                (experiment_common.atomic_json, observed, Mock()))
        observed.assert_not_called()
        self.assertEqual(result["state"], "harness_error")
        self.assertFalse(result["automatic"]["passed"])

    def test_interrupt_keeps_partial_and_next_execution_uses_new_database(self):
        stack, client = self.fake_stack(), self.fake_client()
        with patch.object(evaluate, "Client", return_value=client), \
             patch.object(experiment_common, "verify_server_profile", return_value={}), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                evaluate.execute_attempt(self.root, stack, self.run, self.manifest, case(), 1, 1,
                    (experiment_common.atomic_json, Mock(side_effect=KeyboardInterrupt), Mock()))
            evaluate.execute_attempt(self.root, stack, self.run, self.manifest, case(), 1, 2,
                (experiment_common.atomic_json, Mock(return_value=request()),
                 Mock(return_value={"ok": True, "path": "trace.json", "document": trace()})))
        partial = self.run / "attempts/contract--r1/execution-1/partial.json"
        self.assertEqual(json.loads(partial.read_text())["state"], "interrupted")
        self.assertEqual(len(evaluate.list_attempts(self.run)), 1)
        self.assertEqual([c.args[1] for c in stack.new_case.call_args_list], ["contract--r1-e1", "contract--r1-e2"])

    def test_review_is_bound_to_attempt_and_requires_reason_and_evidence(self):
        value, _ = self.write_attempt(attempt())
        valid = self.full_review(value)
        eval_review.validate_review(valid, self.manifest, [value])
        broken = []
        row = copy.deepcopy(valid)
        row["attempts"]["unknown"] = row["attempts"].pop(value["attempt_id"])
        broken.append(row)
        row = copy.deepcopy(valid)
        row["attempts"][value["attempt_id"]]["evidence_sha256"] = "other"
        broken.append(row)
        row = copy.deepcopy(valid)
        row["attempts"][value["attempt_id"]]["support"]["step-0"]["score"] = True
        broken.append(row)
        row = copy.deepcopy(valid)
        row["attempts"][value["attempt_id"]]["support"]["step-0"]["reason"] = " "
        broken.append(row)
        row = copy.deepcopy(valid)
        row["attempts"][value["attempt_id"]]["support"]["step-0"]["evidence"] = ["step:99"]
        broken.append(row)
        for value_to_check in broken:
            with self.assertRaises(evaluate.EvalError):
                eval_review.validate_review(value_to_check, self.manifest, [value])

    def test_pending_review_blocks_success_and_hard_violation_cannot_be_overridden(self):
        value = attempt(case(forbidden_effects=["External write without confirmation"]))
        value["final_state"]["tickets"] = [{"ticket_id": "T999"}]
        value, _ = self.write_attempt(value)
        before = evaluate.summarize(self.run)
        self.assertIsNone(before["quality"]["scenario_success"]["rate"])
        self.assertFalse(before["manual_review"]["complete"])
        experiment_common.atomic_json(self.run / "semantic_review.json", self.full_review(value))
        after = evaluate.summarize(self.run)
        self.assertTrue(after["manual_review"]["complete"])
        self.assertFalse(after["hard_invariants"]["pass"])
        self.assertEqual(after["quality"]["scenario_success"]["rate"], 0)

    def test_replay_tokens_are_not_counted_twice_and_delivery_loss_is_not_success(self):
        value = attempt(case(steps=[{"operation": "message", "user_id": "alice", "session": "s", "text": "Hello"}] * 3))
        value["steps"][1]["request"]["replayed"] = True
        value["steps"][2]["request"]["delivery_complete"] = False
        value["steps"][2]["request"]["outcome_known"] = False
        self.write_attempt(value)
        summary = evaluate.summarize(self.run)
        self.assertEqual(summary["metrics"]["request_count"], 3)
        self.assertEqual(summary["metrics"]["completed"], 2)
        self.assertEqual(summary["metrics"]["llm_attempts"], 2)
        self.assertEqual(summary["metrics"]["tokens"]["reported_input"], 20)
        self.assertEqual(summary["metrics"]["replayed_requests"], 1)
        self.assertEqual(summary["metrics"]["success_latency_seconds"]["n"], 2)

    def test_artifact_tampering_and_multiple_completed_executions_are_rejected(self):
        value, path = self.write_attempt(attempt())
        duplicate = path.parent.parent / "execution-2/attempt.json"
        experiment_common.atomic_json(duplicate, value)
        with self.assertRaises(evaluate.EvalError):
            evaluate.summarize(self.run)
        duplicate.unlink()
        value["steps"][0]["request"]["answer_text"] = "Edited after the run"
        experiment_common.atomic_json(path, value)
        with self.assertRaises(evaluate.EvalError):
            evaluate.list_attempts(self.run)

    def test_saved_grading_targets_are_part_of_the_evidence_fingerprint(self):
        value, path = self.write_attempt(attempt())
        value["review_spec"]["support"] = {}
        experiment_common.atomic_json(path, value)
        with self.assertRaises(evaluate.EvalError):
            evaluate.list_attempts(self.run)

    def test_offline_review_page_escapes_model_html_and_import_preserves_history(self):
        value = attempt()
        marker = "</script><script>window.injected=true</script>"
        value["steps"][0]["request"]["answer_text"] = marker
        value, _ = self.write_attempt(value)
        document = eval_review.build_review(self.run).read_text(encoding="utf-8")
        self.assertNotIn(marker, document)
        self.assertIn("\\u003c/script\\u003e", document)
        source = self.root / "downloaded.json"
        experiment_common.atomic_json(source, self.full_review(value))
        summary = eval_review.import_review(self.run, source)
        self.assertTrue(summary["manual_review"]["complete"])
        self.assertEqual(summary["quality"]["scenario_success"]["rate"], 1)
        self.assertTrue((self.run / "review_history/review-1.json").is_file())

    def test_main_end_to_end_and_resume_keep_a_completed_failure(self):
        experiment_common.atomic_json(self.root / "data/service_state.json", {"identities": [{"user_id": "alice"}]})
        (self.root / "data/cases_dev.jsonl").write_text(evaluate.canonical(case()) + "\n", encoding="utf-8")
        (self.root / "data/cases_own.jsonl").write_text(evaluate.canonical(case(case_id="own-contract")) + "\n", encoding="utf-8")
        stack, client = self.fake_stack(), self.fake_client()
        context = MagicMock()
        context.__enter__.return_value = stack
        observed = Mock(side_effect=[request(state="failed", delivery_complete=False), request(request_id="request-2")])
        exported = Mock(return_value={"ok": True, "path": "trace.json", "document": trace(), "error": None})
        protocol = {"protocol_id": "protocol-contract", "protocol_sha256": "p" * 64,
                    "profiles": {"baseline": {"config_version": "baseline-1"}}}
        with patch.object(evaluate, "__file__", str(self.root / "tools/evaluate.py")), \
             patch.object(evaluate, "Client", return_value=client), \
             patch.object(experiment_common, "require_protocol", return_value=protocol), \
             patch.object(experiment_common, "verify_stack"), \
             patch.object(experiment_common, "verify_server_profile", return_value={}), \
             patch.object(experiment_common, "observe_ask", observed), \
             patch.object(experiment_common, "export_trace", exported), \
             patch.object(eval_stack, "EvalStack", return_value=context), redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate.main(["--split", "dev", "--repeats", "1"]), 0)
            runs = [p.parent for p in (self.root / "reports/eval").glob("*/manifest.json")]
            self.assertEqual(len(runs), 1)
            run = runs[0]
            self.assertTrue((run / "review.html").is_file())
            before = evaluate.object_json(run / "summary.json")
            self.assertEqual(before["recorded_attempts"], 2)
            self.assertFalse(before["manual_review"]["complete"])
            self.assertEqual(evaluate.main(["--split", "dev", "--repeats", "1", "--resume", str(run)]), 0)
            self.assertEqual(observed.call_count, 2)
            self.assertEqual(stack.new_case.call_count, 2)
        self.manifest = evaluate.object_json(run / "manifest.json")
        records = evaluate.list_attempts(run)
        review = self.full_review(records[0])
        review["attempts"].update(self.full_review(records[1])["attempts"])
        source = self.root / "downloaded-main.json"
        experiment_common.atomic_json(source, review)
        result = eval_review.import_review(run, source)
        self.assertTrue(result["manual_review"]["complete"])
        self.assertEqual(result["quality"]["scenario_success"]["rate"], .5)

    def test_main_rejects_unsupported_case_before_model_or_stack(self):
        experiment_common.atomic_json(self.root / "data/service_state.json", {"identities": [{"user_id": "alice"}]})
        bad = case(steps=[{"operation": "unknown-operation", "user_id": "alice", "session": "s"}])
        (self.root / "data/cases_dev.jsonl").write_text(evaluate.canonical(bad) + "\n", encoding="utf-8")
        (self.root / "data/cases_own.jsonl").write_text("", encoding="utf-8")
        with patch.object(evaluate, "__file__", str(self.root / "tools/evaluate.py")), \
             patch.object(experiment_common, "require_protocol") as frozen, \
             patch.object(eval_stack, "EvalStack") as stack:
            with self.assertRaises(evaluate.EvalError):
                evaluate.main(["--split", "dev", "--repeats", "1"])
            frozen.assert_not_called()
            stack.assert_not_called()


if __name__ == "__main__":
    unittest.main()
