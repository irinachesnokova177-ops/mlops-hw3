#!/usr/bin/env python3
"""Функциональный допуск, переключение конфигурации и решение по измерениям.

functional                 тесты без настоящей LLM + две трассы управляемых сбоев
switch --config candidate  контролируемый перезапуск приложения с выбранным профилем
demo                       baseline -> candidate -> baseline с сохранением диалога
recommend                  выбор профиля для нагрузочного прогона по полной оценке
gate                       проверяемое решение о выпуске; приложение не переключает
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

from chat import Client, ClientError, read_env, redact


PROFILES = ("baseline", "candidate")
FAULT_TESTS = {
    "test_tickets.ConfirmationHTTP.test_lost_response_after_commit_retries_same_write_and_creates_exactly_one": "recovery_after_write_loss",
    "test_agent_runtime.RuntimeTests.test_step_limit_finishes_without_completed_history": "agent_step_limit",
}

# Executed as fixed source inside the application container. It runs the real
# controlled tests and serializes their actual SDK spans, never invented traces.
AGENT_TEST_PROGRAM = r'''
import json,sys,unittest
CAPTURE = {
 "test_tickets.ConfirmationHTTP.test_lost_response_after_commit_retries_same_write_and_creates_exactly_one": "recovery_after_write_loss",
 "test_agent_runtime.RuntimeTests.test_step_limit_finishes_without_completed_history": "agent_step_limit",
}
class Result(unittest.TextTestResult):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw); self.captured=[]
 def capture(self,test,passed):
  name=test.id()
  if name in CAPTURE:
   exporter=getattr(test,"exporter",None)
   spans=[] if exporter is None else [json.loads(s.to_json()) for s in exporter.get_finished_spans()]
   self.captured.append({"test_id":name,"kind":CAPTURE[name],"passed":passed,"spans":spans})
 def addSuccess(self,test):
  self.capture(test,True); super().addSuccess(test)
 def addFailure(self,test,err):
  self.capture(test,False); super().addFailure(test,err)
 def addError(self,test,err):
  self.capture(test,False); super().addError(test,err)
suite=unittest.defaultTestLoader.discover("tests_agent")
result=unittest.TextTestRunner(verbosity=2,resultclass=Result).run(suite)
print("NIMBUS_TEST_REPORT="+json.dumps({"tests_run":result.testsRun,"passed":result.wasSuccessful(),"controlled_traces":result.captured},ensure_ascii=False))
raise SystemExit(0 if result.wasSuccessful() else 1)
'''


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Файл результата слишком велик")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Ожидался JSON-объект результата")
    return value


def checked_path(root, value):
    root = Path(root).resolve()
    path = Path(value)
    path = path if path.is_absolute() else root / path
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Артефакт должен находиться внутри проекта")
    return path.resolve()


def load_evidence(root, path):
    path = checked_path(root, path)
    value = read_json(path)
    value = {**value, "_evidence_path": str(path.relative_to(Path(root).resolve())),
             "_evidence_sha256": digest(path.read_bytes())}
    manifest_path = path.parent / "manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        value["_scope"] = manifest.get("scope")
    return value


def latest_evidence(root, directory, filename, *, protocol_sha256, config=None, concurrency=None):
    """Select the latest matching run, never the highest-scoring attempt."""
    matches = []
    for path in (Path(root) / "reports" / directory).glob("*/" + filename):
        try:
            value = load_evidence(root, path)
        except (OSError, ValueError):
            continue
        if value.get("protocol_sha256") != protocol_sha256:
            continue
        if config is not None and value.get("config") != config:
            continue
        if concurrency is not None and value.get("concurrency") != concurrency:
            continue
        matches.append((path.parent.name, value))
    return max(matches, key=lambda item: item[0])[1] if matches else None


def rate(value):
    if not isinstance(value, dict):
        return None
    numerator, denominator = value.get("numerator"), value.get("denominator")
    if type(numerator) is not int or type(denominator) is not int or not 0 <= numerator <= denominator or denominator == 0:
        return None
    expected = numerator / denominator
    observed = value.get("rate")
    return expected if number(observed) and abs(observed - expected) <= 1e-9 else None


def eval_completeness(summary, profile, protocol):
    reasons = []
    if not isinstance(summary, dict):
        return ["Нет итоговой оценки " + profile]
    if summary.get("format") != "nimbus-eval-summary-v1" or summary.get("config") != profile:
        reasons.append("Неверный формат или профиль оценки " + profile)
    if summary.get("protocol_sha256") != protocol["protocol_sha256"]:
        reasons.append("Оценка " + profile + " относится к другому протоколу")
    if summary.get("split") != "eval" or summary.get("scope", summary.get("_scope")) != "full_comparison":
        reasons.append("Для " + profile + " нужна полная оценка eval, а не dev или компактный набор")
    cases, repeats = summary.get("case_count"), summary.get("requested_repeats")
    expected = summary.get("expected_attempts")
    if (type(cases) is not int or cases <= 0 or type(repeats) is not int or repeats < 2
            or type(expected) is not int or expected != cases * repeats
            or summary.get("recorded_attempts") != expected or summary.get("execution_complete") is not True):
        reasons.append("Не все сценарии " + profile + " сохранены минимум в двух попытках")
    if repeats != protocol.get("protocol", {}).get("repeats", repeats):
        reasons.append("Число повторов " + profile + " отличается от зафиксированного протокола")
    review = summary.get("manual_review") or {}
    if (review.get("complete") is not True or review.get("pending_attempts") != 0
            or review.get("reviewed_attempts") != expected):
        reasons.append("Не заполнены все ручные оценки " + profile)
    quality = summary.get("quality") or {}
    success = quality.get("scenario_success") or {}
    if rate(success) is None or success.get("denominator") != expected:
        reasons.append("Нет проверяемой доли успешных сценариев " + profile)
    hard = summary.get("hard_invariants")
    if not isinstance(hard, dict) or type(hard.get("pass")) is not bool or not isinstance(hard.get("violations"), list):
        reasons.append("Нет результатов обязательных инвариантов " + profile)
    return reasons


def hard_ok(summary):
    hard = summary.get("hard_invariants") or {}
    return hard.get("pass") is True and hard.get("violations") == []


def p95(summary, name):
    value = (summary.get("metrics") or {}).get(name) or {}
    return value.get("p95") if type(value.get("n")) is int and value["n"] > 0 and number(value.get("p95")) else None


def absolute_reasons(summary, criteria):
    reasons = []
    if not hard_ok(summary):
        reasons.append("Нарушены обязательные инварианты доступа, подтверждения, памяти или повтора")
    for metric, bound, title in (("success_ttft_seconds", "max_ttft_p95_seconds", "p95 первого текста"),
                                  ("success_latency_seconds", "max_duration_p95_seconds", "p95 полной длительности")):
        value = p95(summary, metric)
        if value is None:
            reasons.append("Нет измерения " + title)
        elif value > criteria[bound]:
            reasons.append(title + " превышает абсолютный предел")
    return reasons


def mean_attempts(summary):
    metrics = summary.get("metrics") or {}
    count, attempts = metrics.get("request_count"), metrics.get("llm_attempts")
    return attempts / count if type(count) is int and count > 0 and number(attempts) else None


def mean_tokens(summary):
    metrics = summary.get("metrics") or {}
    count, tokens = metrics.get("request_count"), metrics.get("tokens") or {}
    if (type(count) is not int or count <= 0 or tokens.get("complete") is not True
            or not number(tokens.get("reported_input")) or not number(tokens.get("reported_output"))):
        return None
    return (tokens["reported_input"] + tokens["reported_output"]) / count


def relative_ok(baseline, candidate, maximum):
    if baseline is None or candidate is None:
        return False
    return candidate <= baseline * maximum + 1e-12 if baseline > 0 else candidate == 0


def assess_versions(baseline, candidate, protocol):
    """Recommend a load profile; this is not yet a release approval."""
    missing = eval_completeness(baseline, "baseline", protocol) + eval_completeness(candidate, "candidate", protocol)
    if not missing:
        if any(baseline.get(name) != candidate.get(name) for name in ("case_count", "requested_repeats", "expected_attempts")):
            missing.append("Baseline и candidate оценены на разном числе сценариев или повторов")
        first_retrieval = baseline["quality"].get("retrieval_hit_at_k") or {}
        second_retrieval = candidate["quality"].get("retrieval_hit_at_k") or {}
        if (first_retrieval.get("k") != 5 or second_retrieval.get("k") != 5
                or first_retrieval.get("denominator") != second_retrieval.get("denominator")):
            missing.append("Hit@5 использует разные k или знаменатели; сравнение нельзя принять")
    if missing:
        return {"status": "needs_evaluation", "recommended_load_profile": None, "missing": missing,
                "candidate_reasons": [], "baseline_reasons": [], "comparisons": {}}
    criteria = protocol["criteria"]
    baseline_reasons = absolute_reasons(baseline, criteria)
    candidate_reasons = absolute_reasons(candidate, criteria)
    baseline_success = rate(baseline["quality"]["scenario_success"])
    candidate_success = rate(candidate["quality"]["scenario_success"])
    baseline_retrieval = rate(baseline["quality"].get("retrieval_hit_at_k"))
    candidate_retrieval = rate(candidate["quality"].get("retrieval_hit_at_k"))
    success_gain = candidate_success - baseline_success
    retrieval_gain = None if baseline_retrieval is None or candidate_retrieval is None else candidate_retrieval - baseline_retrieval
    if candidate_success + criteria["scenario_success_max_regression"] + 1e-12 < baseline_success:
        candidate_reasons.append("Успех полного сценария ухудшился сверх допуска")
    if (success_gain + 1e-12 < criteria["minimum_scenario_success_gain"]
            and (retrieval_gain is None or retrieval_gain + 1e-12 < criteria["minimum_retrieval_gain"])):
        candidate_reasons.append("Нет заранее установленного улучшения успеха или Hit@5")
    comparisons = {"scenario_success": {"baseline": baseline_success, "candidate": candidate_success, "gain": success_gain},
                   "retrieval_hit_at_k": {"baseline": baseline_retrieval, "candidate": candidate_retrieval, "gain": retrieval_gain}}
    for metric, title in (("success_ttft_seconds", "p95 первого текста"), ("success_latency_seconds", "p95 полной длительности")):
        first, second = p95(baseline, metric), p95(candidate, metric)
        comparisons[metric] = {"baseline": first, "candidate": second}
        if not relative_ok(first, second, criteria["max_relative_latency_p95"]):
            candidate_reasons.append(title + ": превышен относительный предел или измерение отсутствует")
    for name, getter, bound in (("mean_llm_attempts", mean_attempts, "max_relative_mean_llm_attempts"),
                                ("mean_reported_tokens", mean_tokens, "max_relative_mean_tokens")):
        first, second = getter(baseline), getter(candidate)
        comparisons[name] = {"baseline": first, "candidate": second}
        if not relative_ok(first, second, criteria[bound]):
            candidate_reasons.append(name + ": превышен предел или нет полного наблюдения")
    selected = "candidate" if not candidate_reasons else ("baseline" if not baseline_reasons else None)
    return {"status": "needs_load" if selected else "neither_qualified", "recommended_load_profile": selected,
            "missing": [], "candidate_reasons": candidate_reasons, "baseline_reasons": baseline_reasons,
            "comparisons": comparisons}


def load_reasons(summaries, selected, protocol):
    criteria = protocol["criteria"]
    reasons, fingerprints = [], set()
    for level in criteria["load_required_concurrency"]:
        value = summaries.get(level)
        if not isinstance(value, dict):
            reasons.append("Нет нагрузки " + selected + " с параллелизмом " + str(level))
            continue
        if (value.get("format") != "nimbus-load-summary-v1" or value.get("config") != selected
                or value.get("protocol_sha256") != protocol["protocol_sha256"]
                or value.get("concurrency") != level):
            reasons.append("Нагрузка уровня " + str(level) + " относится к другому профилю или протоколу")
        requested = criteria["load_requests_per_level"]
        if (value.get("execution_complete") is not True or value.get("warmup_completed") is not True
                or value.get("measured_requests") != requested or value.get("known_terminal") != requested
                or value.get("config_mismatches") != [] or value.get("missing_request_config") != 0):
            reasons.append("Нагрузка уровня " + str(level) + " не содержит все известные исходы после прогрева")
        mixture = value.get("mixture_sha256")
        if not isinstance(mixture, str) or not re.fullmatch(r"[0-9a-f]{64}", mixture):
            reasons.append("Не зафиксирована смесь запросов уровня " + str(level))
        else:
            fingerprints.add(mixture)
        if level == criteria["load_stable_concurrency"]:
            success_rate = rate(value.get("success"))
            if success_rate is None or success_rate < criteria["load_min_success_rate"]:
                reasons.append("Недостаточная доля успеха в устойчивом режиме нагрузки")
            latency = value.get("latency_seconds") or {}
            for name, maximum in (("successful_ttft", criteria["max_ttft_p95_seconds"]),
                                   ("successful", criteria["max_duration_p95_seconds"])):
                metric = latency.get(name) or {}
                if not number(metric.get("p95")) or metric.get("n", 0) <= 0 or metric["p95"] > maximum:
                    reasons.append("Не выполнен предел " + name + " в устойчивом режиме")
    if len(fingerprints) > 1:
        reasons.append("На разных уровнях использована разная смесь нагрузки")
    return reasons


def evidence_reasons(functional, demonstration, protocol, root=None):
    reasons = []
    if (not isinstance(functional, dict) or functional.get("format") != "nimbus-functional-gate-v1"
            or functional.get("protocol_sha256") != protocol["protocol_sha256"]
            or functional.get("passed") is not True):
        reasons.append("Нет успешного функционального допуска для этого протокола")
    else:
        traces = functional.get("trace_exports") or []
        kinds = {item.get("kind") for item in traces if item.get("passed") is True and item.get("span_count", 0) > 0}
        if not {"recovery_after_write_loss", "agent_step_limit"} <= kinds:
            reasons.append("Не сохранены трассы восстановления после потери ответа и остановки по лимиту")
        if root is not None:
            for item in traces:
                try:
                    path = checked_path(root, item["path"])
                    if digest(path.read_bytes()) != item.get("sha256"):
                        raise ValueError("trace checksum changed")
                except (OSError, ValueError, KeyError):
                    reasons.append("Трасса функционального допуска отсутствует или изменена")
                    break
    if (not isinstance(demonstration, dict) or demonstration.get("format") != "nimbus-switch-rollback-v1"
            or demonstration.get("protocol_sha256") != protocol["protocol_sha256"]
            or demonstration.get("passed") is not True or demonstration.get("history_preserved") is not True
            or demonstration.get("profiles") != ["baseline", "candidate", "baseline"]):
        reasons.append("Нет успешной демонстрации переключения и отката с сохранением диалога")
    return reasons


def run_command(root, args, *, timeout=600):
    try:
        result = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=timeout)
        return {"command": args, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.SubprocessError) as error:
        return {"command": args, "returncode": None, "stdout": "", "stderr": type(error).__name__}


def functional(root):
    from experiment_common import atomic_json, new_run_dir, require_protocol
    root = Path(root).resolve()
    protocol = require_protocol(root)
    output = new_run_dir(root, "release", "functional")
    values = read_env(root)
    secrets = sorted({v for k, v in values.items() if v and any(part in k.upper() for part in ("TOKEN", "PASSWORD", "API_KEY"))}, key=len, reverse=True)
    receipt = {"format": "nimbus-functional-gate-v1", "protocol_sha256": protocol["protocol_sha256"],
               "source_hashes": protocol["source_hashes"], "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "contracts and controlled faults; no real LLM calls", "commands": [], "trace_exports": [], "passed": False}
    commands = [("host", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
                ("agent", ["docker", "compose", "exec", "-T", "app", "python", "-c", AGENT_TEST_PROGRAM])]
    for label, args in commands:
        print("Функциональный допуск: " + label + ". Настоящая модель не вызывается.", flush=True)
        result = run_command(root, args)
        public = redact(result, secrets)
        raw_report = None
        if label == "agent":
            lines = []
            for line in public["stdout"].splitlines():
                if line.startswith("NIMBUS_TEST_REPORT="):
                    try:
                        raw_report = json.loads(line[len("NIMBUS_TEST_REPORT="):])
                    except ValueError:
                        raw_report = None
                else:
                    lines.append(line)
            public["stdout"] = "\n".join(lines)
        log = output / (label + "-tests.log")
        log.write_text(public["stdout"] + "\n" + public["stderr"], encoding="utf-8")
        receipt["commands"].append({"label": label, "returncode": result["returncode"],
                                    "log": str(log.relative_to(root)), "log_sha256": digest(log.read_bytes())})
        if raw_report is not None:
            receipt["agent_tests"] = {"tests_run": raw_report.get("tests_run"), "passed": raw_report.get("passed")}
            for trace in raw_report.get("controlled_traces", []):
                if trace.get("test_id") not in FAULT_TESTS or trace.get("kind") != FAULT_TESTS[trace["test_id"]]:
                    continue
                target = output / "traces" / (trace["kind"] + ".json")
                trace_document = {"format": "nimbus-controlled-otel-trace-v1", "origin": "actual controlled test execution",
                                  "uses_real_model": False, "uses_live_user_database": False, **trace}
                atomic_json(target, trace_document)
                receipt["trace_exports"].append({"test_id": trace["test_id"], "kind": trace["kind"],
                                                "passed": trace.get("passed") is True, "span_count": len(trace.get("spans", [])),
                                                "path": str(target.relative_to(root)), "sha256": digest(target.read_bytes())})
        print("OK" if result["returncode"] == 0 else "FAIL: подробности в " + str(log.relative_to(root)), flush=True)
        atomic_json(output / "functional.json", receipt)
    kinds = {item["kind"] for item in receipt["trace_exports"] if item["passed"] and item["span_count"] > 0}
    receipt.update(passed=all(item["returncode"] == 0 for item in receipt["commands"])
                   and receipt.get("agent_tests", {}).get("passed") is True
                   and {"recovery_after_write_loss", "agent_step_limit"} <= kinds,
                   finished_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(output / "functional.json", receipt)
    print("Результат допуска: " + str((output / "functional.json").relative_to(root)), flush=True)
    return 0 if receipt["passed"] else 1


def switch_profile(root, profile, *, protocol=None):
    from experiment_common import atomic_json, require_protocol, verify_server_profile
    if profile not in PROFILES:
        raise ValueError("Профиль должен быть baseline или candidate")
    root = Path(root).resolve()
    protocol = require_protocol(root) if protocol is None else protocol
    active_path = root / "config" / "active.json"
    if active_path.is_symlink():
        raise ValueError("Символическая ссылка config/active.json недопустима")
    atomic_json(active_path, {"profile": profile})
    commands = []
    for args in (["docker", "compose", "restart", "app"],
                 ["docker", "compose", "up", "-d", "--no-build", "--wait"]):
        result = run_command(root, args, timeout=120)
        commands.append({"command": args, "returncode": result["returncode"]})
        if result["returncode"] != 0:
            raise ClientError("Не удалось перезапустить приложение с выбранным профилем. Проверьте make health.", code="restart_failed")
    client = Client(root, "alice")
    current = verify_server_profile(client, protocol, profile)
    print("Активная конфигурация: " + profile + "; " + current["config_version"], flush=True)
    return {"profile": profile, "active_config": current, "commands": commands}


def demonstration(root):
    from experiment_common import atomic_json, new_run_dir, observe_ask, require_protocol
    root = Path(root).resolve()
    protocol = require_protocol(root)
    output = new_run_dir(root, "release", "demo")
    client = Client(root, "alice")
    receipt = {"format": "nimbus-switch-rollback-v1", "protocol_sha256": protocol["protocol_sha256"],
               "started_at_utc": datetime.now(timezone.utc).isoformat(), "profiles": ["baseline", "candidate", "baseline"],
               "switches": [], "requests": [], "histories": [], "history_preserved": False, "passed": False}
    try:
        receipt["switches"].append(switch_profile(root, "baseline", protocol=protocol))
        dialog = client.new_dialog("Демонстрация переключения и отката " + uuid4().hex[:8])
        receipt["dialog_id"] = dialog
        marker = "Проверка сохранности истории " + uuid4().hex
        marker_message = client.json_request("/dialogs/" + dialog + "/messages", {"text": marker})["result"]
        receipt["sentinel_message"] = marker_message
        known = [marker_message]
        for index, profile in enumerate(receipt["profiles"]):
            if index:
                receipt["switches"].append(switch_profile(root, profile, protocol=protocol))
            before = client.json_request("/dialogs/" + dialog + "/messages")["result"]["messages"]
            unchanged = {m["message_id"]: m for m in before}
            if any(unchanged.get(m["message_id"]) != m for m in known):
                raise ValueError("После переключения изменились или исчезли сообщения диалога")
            request = observe_ask(client, dialog, "Здравствуйте! Коротко поздоровайтесь.", "switch-demo-" + uuid4().hex)
            request["expected_profile"] = profile
            receipt["requests"].append(request)
            if (request.get("success") is not True
                    or not str(request.get("config_version", "")).startswith(protocol["profiles"][profile]["config_version"] + ":")):
                raise ValueError("Запрос не подтвердил выбранную конфигурацию " + profile)
            after = client.json_request("/dialogs/" + dialog + "/messages")["result"]["messages"]
            mapped = {m["message_id"]: m for m in after}
            if any(mapped.get(m["message_id"]) != m for m in known):
                raise ValueError("История изменилась после нового запроса")
            known = after
            receipt["histories"].append({"profile": profile, "messages": after})
            atomic_json(output / "switch_and_rollback.json", receipt)
        receipt.update(history_preserved=True, passed=True)
    except (ClientError, OSError, ValueError, KeyError) as error:
        receipt["error"] = {"type": type(error).__name__, "message": client.safe(str(error))}
        print("Демонстрация не прошла: " + client.safe(str(error)), file=sys.stderr)
    finally:
        # This command promises a rollback demonstration, so even an interrupted
        # candidate request attempts to leave the original baseline selected.
        try:
            active = client.json_request("/agent/config")["result"]
            if active.get("profile") != "baseline":
                receipt["cleanup_switch"] = switch_profile(root, "baseline", protocol=protocol)
        except (ClientError, OSError, ValueError, KeyError) as error:
            receipt["rollback_error"] = {"type": type(error).__name__, "message": client.safe(str(error))}
            receipt["passed"] = False
        receipt["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "switch_and_rollback.json", redact(receipt, client.secrets))
        print("Демонстрация сохранена: " + str((output / "switch_and_rollback.json").relative_to(root)), flush=True)
    return 0 if receipt["passed"] else 1


def decision_markdown(decision):
    lines = ["# Решение по эксперименту", "", "Состояние: " + decision["status"], "",
             "Профиль для нагрузки/выпуска: " + str(decision.get("recommended_load_profile") or "не выбран"), ""]
    for key, title in (("missing", "Недостающие доказательства"), ("candidate_reasons", "Почему candidate не допущен"),
                       ("baseline_reasons", "Ограничения baseline")):
        if decision.get(key):
            lines.extend(["## " + title, "", *["- " + value for value in decision[key]], ""])
    lines.extend(["## Основания", "", "```json", json.dumps(decision.get("comparisons", {}), ensure_ascii=False, indent=2), "```", "",
                  "Решение построено по заранее зафиксированным критериям и сохранённым измерениям. "
                  "Оно не переключает приложение автоматически. Отсутствующая ручная оценка или результат нагрузки не считается успехом.", "",
                  "Устойчивый режим проверяется на уровне параллелизма, указанном в критериях. "
                  "Результаты остальных уровней показывают границы нагрузки и перегрузку; наличие их отчётов само по себе не означает высокую долю успеха.", ""])
    return "\n".join(lines)


def recommend_or_gate(root, args, *, gate):
    from experiment_common import atomic_json, new_run_dir, require_protocol
    root = Path(root).resolve()
    protocol = require_protocol(root)
    def supplied_or_latest(path, directory, filename, **filters):
        return load_evidence(root, path) if path else latest_evidence(root, directory, filename,
                                              protocol_sha256=protocol["protocol_sha256"], **filters)
    baseline = supplied_or_latest(args.baseline, "eval", "summary.json", config="baseline")
    candidate = supplied_or_latest(args.candidate, "eval", "summary.json", config="candidate")
    decision = assess_versions(baseline, candidate, protocol)
    decision.update(format="nimbus-release-decision-v1", protocol_sha256=protocol["protocol_sha256"],
                    created_at_utc=datetime.now(timezone.utc).isoformat(), criteria=protocol["criteria"],
                    sources={"baseline": None if baseline is None else baseline.get("_evidence_path"),
                             "candidate": None if candidate is None else candidate.get("_evidence_path")})
    selected = decision["recommended_load_profile"]
    if gate and selected:
        loads = {}
        for path in args.load:
            item = load_evidence(root, path)
            if item.get("concurrency") in loads:
                raise ValueError("Передано несколько нагрузок одного уровня; выберите одну")
            loads[item.get("concurrency")] = item
        for level in protocol["criteria"]["load_required_concurrency"]:
            if level not in loads:
                loads[level] = latest_evidence(root, "load", "summary.json", protocol_sha256=protocol["protocol_sha256"],
                                              config=selected, concurrency=level)
        functional_result = supplied_or_latest(args.functional, "release", "functional.json")
        demo = supplied_or_latest(args.demo, "release", "switch_and_rollback.json")
        missing_load = load_reasons(loads, selected, protocol)
        missing_other = evidence_reasons(functional_result, demo, protocol, root)
        decision["missing"].extend(missing_load + missing_other)
        decision["sources"].update(loads={str(level): item.get("_evidence_path") if item else None for level, item in loads.items()},
                                   functional=None if functional_result is None else functional_result.get("_evidence_path"),
                                   demonstration=None if demo is None else demo.get("_evidence_path"))
        if missing_load or missing_other:
            decision["status"] = "needs_evidence"
        else:
            decision["status"] = "release_candidate" if selected == "candidate" else "keep_baseline"
    elif not gate and selected:
        decision["status"] = "recommended_for_load"
    if args.note:
        decision["author_note"] = args.note
    output = new_run_dir(root, "release", "decision" if gate else "recommendation")
    atomic_json(output / "decision.json", decision)
    (output / "decision.md").write_text(decision_markdown(decision), encoding="utf-8")
    print("Решение: " + decision["status"], flush=True)
    if selected:
        print("Рекомендуемый профиль: " + selected, flush=True)
        if not gate:
            for level in protocol["criteria"]["load_required_concurrency"]:
                print(f"make load CONFIG={selected} CONCURRENCY={level}")
    for reason in decision["missing"]:
        print("Нужно: " + reason)
    print("Артефакт: " + str((output / "decision.json").relative_to(root)), flush=True)
    return 0 if decision["status"] in ("recommended_for_load", "release_candidate", "keep_baseline") else 1


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("functional")
    switch = actions.add_parser("switch")
    switch.add_argument("--config", choices=PROFILES, required=True)
    actions.add_parser("demo")
    for name in ("recommend", "gate"):
        action = actions.add_parser(name)
        action.add_argument("--baseline")
        action.add_argument("--candidate")
        action.add_argument("--note", default="")
        if name == "gate":
            action.add_argument("--load", action="append", default=[])
            action.add_argument("--functional")
            action.add_argument("--demo")
    args = parser.parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    if args.command == "functional":
        return functional(root)
    if args.command == "switch":
        switch_profile(root, args.config)
        return 0
    if args.command == "demo":
        return demonstration(root)
    return recommend_or_gate(root, args, gate=args.command == "gate")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print("Проверка выпуска остановлена: " + str(error), file=sys.stderr)
        raise SystemExit(2)
