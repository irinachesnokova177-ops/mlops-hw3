#!/usr/bin/env python3
"""Воспроизводимая нагрузка на отдельном учебном стенде с локальной LLM.

python3 tools/load.py --config baseline --concurrency 4
Три запроса прогрева сохраняются отдельно; затем ровно 30 измеряемых запросов.
HTTP 429 не повторяется клиентом. Каждый запрос использует отдельный диалог.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from uuid import uuid4

from chat import Client, ClientError, redact


PROFILES = ("baseline", "candidate")
CONCURRENCIES = (1, 4, 8)
TERMINAL = {"completed", "failed", "cancelled", "rejected"}
LIMIT_REASONS = {"context_limit", "tool_limit", "repeat_limit", "step_limit", "llm_limit",
                 "answer_limit", "deadline", "incomplete_answer"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def distribution(values):
    """Nearest rank: position ceil(p*n), counted from one. Missing is not zero."""
    ordered = sorted(float(value) for value in values if finite_number(value))
    if not ordered:
        return {"n": 0, "p50": None, "p95": None, "min": None, "max": None, "mean": None,
                "method": "nearest_rank"}
    return {"n": len(ordered), "p50": ordered[math.ceil(.50 * len(ordered)) - 1],
            "p95": ordered[math.ceil(.95 * len(ordered)) - 1], "min": ordered[0],
            "max": ordered[-1], "mean": sum(ordered) / len(ordered), "method": "nearest_rank"}


def fraction(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def successful(record):
    return (record.get("outcome_known") is True and record.get("state") == "completed"
            and record.get("delivery_complete") is True and not record.get("error"))


def request_metrics(record):
    value = record.get("server_metrics")
    return value if isinstance(value, dict) else {}


def summarize(records, wall_seconds, *, config, concurrency, protocol_sha256, mixture_sha256):
    measured = [record for record in records if record.get("phase") == "measure"]
    total = len(measured)
    completed = [record for record in measured if successful(record)]
    known = [record for record in measured if record.get("outcome_known") is True
             and record.get("state") in TERMINAL]
    reasons = {}
    statuses = {}
    for record in measured:
        reason = record.get("terminal_reason") or (record.get("error") or {}).get("code")
        if reason:
            reasons[str(reason)] = reasons.get(str(reason), 0) + 1
        status = record.get("http_status")
        if type(status) is int:
            statuses[str(status)] = statuses.get(str(status), 0) + 1
    metrics = [request_metrics(record) for record in measured]
    tokens = [item.get("tokens") or {} for item in metrics]
    input_total = sum(item.get("reported_input", 0) for item in tokens if finite_number(item.get("reported_input")))
    output_total = sum(item.get("reported_output", 0) for item in tokens if finite_number(item.get("reported_output")))
    attempts = [item["llm_attempts"] for item in metrics if type(item.get("llm_attempts")) is int]
    retries = [item.get("retries", 0) for item in metrics if type(item.get("retries", 0)) is int]
    retry_requests = sum(type(item.get("retries")) is int and item["retries"] > 0 for item in metrics)
    limit_count = sum((record.get("terminal_reason") or (record.get("error") or {}).get("code"))
                      in LIMIT_REASONS for record in measured)
    cancelled = sum(record.get("state") == "cancelled" for record in measured)
    success_metrics = [request_metrics(record) for record in completed]
    duration = distribution([record.get("client_elapsed_seconds") for record in known])
    success_duration = distribution([record.get("client_elapsed_seconds") for record in completed])
    success_ttft = distribution([record.get("client_ttft_seconds") for record in completed])
    wall = wall_seconds if finite_number(wall_seconds) and wall_seconds > 0 else None
    return {
        "format": "nimbus-load-summary-v1", "config": config, "concurrency": concurrency,
        "protocol_sha256": protocol_sha256, "mixture_sha256": mixture_sha256,
        "expected_requests": 30, "measured_requests": total, "known_terminal": len(known),
        "execution_complete": total == 30 and len(known) == 30,
        "success": fraction(len(completed), total), "errors": fraction(total - len(completed) - cancelled, total),
        "cancelled": fraction(cancelled, total), "limits": fraction(limit_count, total),
        "retried_requests": fraction(retry_requests, total), "provider_retries": sum(retries),
        "unknown_outcomes": total - len(known), "http_statuses": statuses, "terminal_reasons": reasons,
        "measurement_wall_seconds": wall, "throughput": {
            "successful_requests_per_second": len(completed) / wall if wall else None,
            "terminal_outcomes_per_second": len(known) / wall if wall else None,
        },
        "latency_seconds": {"all_known_terminal": duration, "successful": success_duration,
                            "successful_ttft": success_ttft,
                            "successful_server": distribution([m.get("elapsed_seconds") for m in success_metrics]),
                            "successful_server_ttft": distribution([m.get("ttft_seconds") for m in success_metrics]),
                            "ttft_missing_successes": len(completed) - success_ttft["n"]},
        "llm": {"reported_attempts_total": sum(attempts),
                "attempt_measurements_present": len(attempts),
                "attempts_per_user_request": sum(attempts) / total if total else None,
                "reported_input_tokens_total": input_total, "reported_output_tokens_total": output_total,
                "reported_tokens_per_user_request": (input_total + output_total) / total if total else None,
                "complete_usage_requests": sum(item.get("complete") is True for item in tokens),
                "usage_unknown_or_incomplete_requests": sum(item.get("complete") is not True for item in tokens)},
        "cost": {"api_billing": {"amount": 0, "currency": "USD", "basis": "local_runtime_no_provider_billing"},
                 "api_billing_per_success": 0 if completed else None,
                 "hardware_and_electricity": {"amount": None, "reason": "not_estimated"}},
        "measurement_notes": [
            "Three warmup requests are excluded from these statistics and retained in warmup.jsonl.",
            "Client TTFT starts at the first nonempty delta.text, never accepted/status/proposal events.",
            "Successful latency distributions exclude failed/cancelled requests; their counts remain visible.",
            "Nearest-rank p95 from only 30 outcomes is sensitive to a few observations.",
            "Closed-loop workers submit the next item after an outcome; fast 429s may drain queued work quickly.",
            "No load-level retry of 429 or transport failures is performed; agent provider retries are recorded.",
            "Reported token totals are incomplete whenever provider usage is unavailable; missing is not a measured zero.",
        ],
    }


def read_mix(root):
    path = Path(root) / "experiments" / "load_mix.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or value.get("format") != "nimbus-load-mix-v1"
            or value.get("measured_repetitions") != 5 or value.get("warmup_entries") != [0, 1, 2]
            or not isinstance(value.get("requests"), list) or len(value["requests"]) != 6):
        raise ValueError("Некорректная фиксированная смесь нагрузки")
    for item in value["requests"]:
        if (not isinstance(item, dict) or set(item) != {"name", "user", "text"}
                or item["user"] not in ("alice", "anton", "olga", "boris")
                or not isinstance(item["text"], str) or not 1 <= len(item["text"]) <= 4000
                or not isinstance(item["name"], str) or not item["name"]):
            raise ValueError("Некорректный запрос фиксированной смеси")
    if len({item["name"] for item in value["requests"]}) != 6:
        raise ValueError("Названия запросов смеси должны различаться")
    return value


def append_record(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def summary_markdown(summary):
    latency = summary["latency_seconds"]
    def show(value):
        return "н/д" if value is None else f"{value:.3f}"
    return "\n".join([
        "# Нагрузочный прогон", "", f"Конфигурация: {summary['config']}; параллелизм: {summary['concurrency']}.", "",
        f"Завершённые известным исходом запросы: {summary['known_terminal']}/{summary['expected_requests']}.",
        f"Успешные ответы: {summary['success']['numerator']}/{summary['success']['denominator']}.", "",
        "| Метрика успешных ответов | p50, с | p95, с | Наблюдений |", "| --- | ---: | ---: | ---: |",
        f"| Первый непустой текст | {show(latency['successful_ttft']['p50'])} | {show(latency['successful_ttft']['p95'])} | {latency['successful_ttft']['n']} |",
        f"| Полная длительность | {show(latency['successful']['p50'])} | {show(latency['successful']['p95'])} | {latency['successful']['n']} |", "",
        "HTTP-статусы: " + canonical(summary["http_statuses"]), "",
        "Причины завершения: " + canonical(summary["terminal_reasons"]), "",
        "Успешных запросов/с: " + show(summary["throughput"]["successful_requests_per_second"]), "",
        "API локальной модели: 0 USD. Стоимость оборудования и электричества не оценивалась.", "",
        "Прогрев вынесен в отдельный файл. Перцентили используют ближайший ранг; p95 при 30 наблюдениях неустойчив.", "",
        "Все исходные ответы, ошибки и измерения находятся в requests.jsonl. Незавершённые/неизвестные исходы не считаются успешным прогоном.", "",
    ])


def run(root, config, concurrency):
    from experiment_common import (atomic_json, export_trace, hardware_metadata, new_run_dir,
                                   observe_ask, require_protocol, verify_server_profile, verify_stack)
    from eval_stack import EvalStack
    root = Path(root)
    protocol = require_protocol(root)
    mix = read_mix(root)
    output = new_run_dir(root, "load", config)
    started = datetime.now(timezone.utc).isoformat()
    manifest = {"format": "nimbus-load-manifest-v1", "started_at_utc": started, "config": config,
                "concurrency": concurrency, "protocol": protocol, "mixture": mix,
                "mixture_sha256": fingerprint(mix), "hardware": hardware_metadata(),
                "submission_policy": "closed_loop_no_client_retries", "warmup_requests": 3,
                "measured_requests": 30, "isolation": "separate experiment database", "complete": False}
    atomic_json(output / "manifest.json", manifest)
    records, warmup = [], []
    wall_seconds = None
    try:
        with EvalStack(root) as stack:
            manifest["stack"] = stack.prepare()
            verify_stack(protocol, manifest["stack"])
            manifest["database"] = stack.new_case(config, "load-" + output.name)
            settings = stack.client_settings()
            def make_client(user):
                return Client(root, user, base_url=settings["base_url"], settings=settings["values"])
            client = make_client("alice")
            active = verify_server_profile(client, protocol, config)
            manifest["active_config"] = active
            manifest["llm_status"] = client.json_request("/llm/status")["result"]
            if manifest["llm_status"].get("status") != "ready":
                raise ValueError("Локальная модель недоступна или её версия изменилась")
            atomic_json(output / "manifest.json", manifest)
            print("Прогрев: 3 отдельных запроса, они не входят в 30 измерений.", flush=True)
            for number, entry_index in enumerate(mix["warmup_entries"], 1):
                entry = mix["requests"][entry_index]
                worker = make_client(entry["user"])
                dialog = worker.new_dialog("Нагрузка: прогрев " + output.name[-16:])
                result = observe_ask(worker, dialog, entry["text"], "warmup-" + uuid4().hex)
                result.update(phase="warmup", sequence=number, mixture_item=entry["name"], user=entry["user"])
                result = redact(result, worker.secrets)
                warmup.append(result)
                append_record(output / "warmup.jsonl", result)
                print(f"Прогрев {number}/3: {result.get('state')} {result.get('terminal_reason') or ''}", flush=True)
            if not all(successful(result) for result in warmup):
                raise ValueError("Прогрев не завершился успешно; измерение нагрузки не начато")
            plan = []
            for index in range(30):
                entry = mix["requests"][index % 6]
                worker = make_client(entry["user"])
                plan.append({"phase": "measure", "sequence": index + 1, "mixture_item": entry["name"],
                             "user": entry["user"], "text": entry["text"],
                             "dialog_id": worker.new_dialog("Нагрузка " + str(index + 1) + " " + output.name[-16:]),
                             "idempotency_key": "load-" + uuid4().hex})
            atomic_json(output / "request_plan.json", plan)
            print(f"Измерение: 30 запросов, параллелизм {concurrency}. HTTP 429 сохраняется как ошибка без повторной отправки.", flush=True)
            def job(item):
                worker = make_client(item["user"])
                result = observe_ask(worker, item["dialog_id"], item["text"], item["idempotency_key"])
                result.update({key: item[key] for key in ("phase", "sequence", "mixture_item", "user")})
                return redact(result, worker.secrets)
            measured_start = time.monotonic()
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {executor.submit(job, item): item for item in plan}
                for future in as_completed(futures):
                    item = futures[future]
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {**item, "state": "unknown", "outcome_known": False,
                                  "error": {"code": "client_exception", "message": client.safe(str(error))},
                                  "http_status": None, "client_elapsed_seconds": None,
                                  "client_ttft_seconds": None, "server_metrics": {}}
                    records.append(result)
                    append_record(output / "requests.jsonl", result)
                    print(f"Запрос {len(records)}/30: №{item['sequence']} {result.get('state')} "
                          f"HTTP {result.get('http_status')} {result.get('terminal_reason') or ''}", flush=True)
            wall_seconds = time.monotonic() - measured_start
            atomic_json(output / "state_after.json", stack.state())
            trace_results = []
            selected = []
            for candidate in records:
                if candidate.get("trace_id") and (not successful(candidate) or not selected):
                    selected.append(candidate)
                if len(selected) >= 4:
                    break
            for record in selected:
                trace_results.append(export_trace(client, record["trace_id"],
                    output / "traces" / ("trace-" + record["trace_id"] + ".json"), settings["jaeger_url"]))
            manifest["trace_exports"] = [{key: value for key, value in item.items() if key != "document"}
                                         for item in trace_results]
    except (ClientError, OSError, ValueError, KeyError, RuntimeError) as error:
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        print("Нагрузка остановлена: " + str(error), file=sys.stderr)
    finally:
        summary = summarize(records, wall_seconds, config=config, concurrency=concurrency,
                            protocol_sha256=protocol["protocol_sha256"], mixture_sha256=fingerprint(mix))
        version_prefix = protocol["profiles"][config]["config_version"] + ":"
        summary["config_mismatches"] = [record.get("request_id") or record.get("sequence") for record in records
                                         if record.get("config_version") and not record["config_version"].startswith(version_prefix)]
        summary["missing_request_config"] = sum(not record.get("config_version") for record in records)
        summary["execution_complete"] = (summary["execution_complete"] and not summary["config_mismatches"]
                                           and not summary["missing_request_config"] and not manifest.get("error"))
        summary["run_id"] = output.name
        summary["warmup_completed"] = len(warmup) == 3 and all(successful(row) for row in warmup)
        manifest.update(complete=summary["execution_complete"], finished_at_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(output / "manifest.json", manifest)
        atomic_json(output / "summary.json", summary)
        (output / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
        print("Отчёт нагрузки: " + str((output / "summary.json").relative_to(root)), flush=True)
        print(f"Успехи: {summary['success']['numerator']}/{summary['measured_requests']}; "
              f"известные исходы: {summary['known_terminal']}/30", flush=True)
    return 0 if summary["execution_complete"] else 1


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=PROFILES, default="baseline")
    parser.add_argument("--concurrency", type=int, choices=CONCURRENCIES, required=True)
    args = parser.parse_args(argv)
    return run(Path(root) if root is not None else Path(__file__).resolve().parents[1], args.config, args.concurrency)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, OSError, ValueError, RuntimeError) as error:
        print("Ошибка нагрузки: " + str(error), file=sys.stderr)
        raise SystemExit(2)
