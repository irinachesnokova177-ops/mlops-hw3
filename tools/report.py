#!/usr/bin/env python3
"""Assemble an evidence-linked HW3 report; never call a model or invent results.

python3 tools/report.py --author "Имя Фамилия"
Missing measurements remain explicit. This command creates a report, not a release.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from urllib.parse import quote

from chat import ClientError
from release import (assess_versions, checked_path, eval_completeness, evidence_reasons,
                     latest_evidence, load_evidence, load_reasons, number, read_json)


HEADINGS = (
    "1. Запуск и воспроизведение", "2. Контракты и решения", "3. Baseline и candidate",
    "4. Оценочный набор и методика", "5. Результаты качества", "6. Задержки, нагрузка и затраты",
    "7. Четыре трассы и ошибки", "8. Проверки перед выпуском и откат", "9. Указатель артефактов",
)
TRACE_TITLES = {"normal": "Обычный ответ", "multiple_tools": "Несколько инструментов",
                "recovery_after_write_loss": "Восстановление после потери ответа",
                "agent_step_limit": "Остановка по лимиту"}


def cell(value):
    if value is None:
        return "нет данных"
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "\\|").replace("\n", " ")


def metric(value, digits=3):
    return f"{value:.{digits}f}" if number(value) else "нет данных"


def fraction(value):
    if not isinstance(value, dict):
        return "нет данных"
    n, d, rate = value.get("numerator"), value.get("denominator"), value.get("rate")
    if not (type(n) is int and type(d) is int and 0 <= n <= d):
        return "нет данных"
    if rate is None:
        return f"ожидает оценки; заполнено/засчитано {n}/{d}"
    if not number(rate) or not d or abs(rate - n / d) > 1e-9:
        return f"{n}/{d}; доля не определена"
    return f"{100 * rate:.1f}% ({n}/{d})"


def pair(value):
    value = value or {}
    return metric(value.get("p50")) + " / " + metric(value.get("p95")) + " (n=" + str(value.get("n", 0)) + ")"


def pretty(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


class Evidence:
    def __init__(self, root, output):
        self.root = Path(root).resolve()
        self.output = Path(output).resolve()
        self.files, self.missing, self.warnings = {}, [], []

    def absent(self, message):
        if message not in self.missing:
            self.missing.append(message)

    def register(self, path):
        if not path:
            return None
        try:
            path = checked_path(self.root, path)
            if not path.is_file():
                raise OSError("missing file")
            relative = path.relative_to(self.root).as_posix()
            self.files[relative] = {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "bytes": path.stat().st_size}
            return path
        except (ValueError, OSError):
            self.absent("Файл доказательства отсутствует или находится вне проекта: " + str(path))
            return None

    def link(self, path, label=None):
        path = self.register(path)
        if path is None:
            return "нет сохранённого файла"
        target = quote(os.path.relpath(path, self.output), safe="/.-_")
        return "[" + cell(label or path.relative_to(self.root).as_posix()) + "](" + target + ")"

    def json(self, path):
        path = self.register(path)
        return read_json(path) if path else None

    def source(self, value, label=None):
        return self.link(value.get("_evidence_path"), label) if isinstance(value, dict) else "нет результата"


def choose(root, directory, filename, protocol, *, supplied=None, **filters):
    value = load_evidence(root, supplied) if supplied else latest_evidence(
        root, directory, filename, protocol_sha256=protocol["protocol_sha256"], **filters)
    if value and value.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("Результат относится к другому протоколу: " + str(supplied))
    return value


def choose_decision(root, protocol, supplied=None):
    if supplied:
        return choose(root, "release", "decision.json", protocol, supplied=supplied)
    # Recommendations and final decisions share a filename. Prefer actual gate
    # runs; lexicographic comparison of unlike directory prefixes is incorrect.
    for prefix in ("decision-", "recommendation-"):
        matches = []
        for path in (Path(root) / "reports/release").glob(prefix + "*/decision.json"):
            item = load_evidence(root, path)
            if item.get("protocol_sha256") == protocol["protocol_sha256"]:
                matches.append((path.parent.name, item))
        if matches:
            return max(matches, key=lambda entry: entry[0])[1]
    return None


def evaluation_bundle(evidence, summary, profile, protocol):
    bundle = {"summary": summary, "attempts": [], "grades": {}, "run_dir": None}
    for reason in eval_completeness(summary, profile, protocol):
        evidence.absent(reason)
    if not summary:
        return bundle
    path = evidence.register(summary["_evidence_path"])
    if path is None:
        return bundle
    directory = path.parent
    bundle["run_dir"] = directory
    try:
        from evaluate import list_attempts
        from eval_review import load_review
        evidence.register(directory / "manifest.json")
        attempts = list_attempts(directory)
        if len(attempts) != summary.get("recorded_attempts"):
            evidence.absent(profile + ": число файлов попыток не совпадает со сводкой")
        for attempt in attempts:
            evidence.register(directory / attempt["artifact_path"])
        review = load_review(directory, attempts, allow_absent=True)
        bundle.update(attempts=attempts, grades=review.get("attempts", {}))
        if (directory / "semantic_review.json").is_file():
            evidence.register(directory / "semantic_review.json")
        for optional in ("review.html", "summary.md"):
            if (directory / optional).is_file():
                evidence.register(directory / optional)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        evidence.absent(profile + ": не удалось проверить исходные попытки и ручные оценки: " + str(error))
    return bundle


def normalized_spans(document):
    result = []
    if document.get("format") == "nimbus-controlled-otel-trace-v1":
        for span in document.get("spans", []):
            try:
                elapsed = (datetime.fromisoformat(span["end_time"].replace("Z", "+00:00")) -
                           datetime.fromisoformat(span["start_time"].replace("Z", "+00:00"))).total_seconds()
            except (KeyError, ValueError):
                elapsed = None
            result.append({"name": span.get("name"), "start": span.get("start_time", ""),
                "seconds": elapsed, "trace_id": str(span.get("context", {}).get("trace_id", "")).removeprefix("0x").zfill(32),
                "attributes": span.get("attributes") or {}, "status": (span.get("status") or {}).get("status_code")})
    else:
        for trace in document.get("data", []):
            for span in trace.get("spans", []):
                values = {tag.get("key"): tag.get("value") for tag in span.get("tags", [])}
                result.append({"name": span.get("operationName"), "start": span.get("startTime", 0),
                    "seconds": span["duration"] / 1e6 if number(span.get("duration")) else None,
                    "trace_id": span.get("traceID") or trace.get("traceID"), "attributes": values,
                    "status": "ERROR" if values.get("error") is True else values.get("otel.status_code")})
    return sorted(result, key=lambda row: row["start"])


def selected_traces(evidence, bundles, functional):
    selected = {}
    for profile in ("baseline", "candidate"):
        for attempt in bundles[profile]["attempts"]:
            for index, step in enumerate(attempt.get("steps", [])):
                request, exported = step.get("request") or {}, step.get("trace_export") or {}
                if not (request.get("state") == "completed" and request.get("delivery_complete") is True
                        and not request.get("error") and exported.get("ok") is True):
                    continue
                metrics = request.get("server_metrics") or {}
                tools = [item["name"] for item in metrics.get("tool_calls", []) if item.get("ok") and item.get("name")]
                kind = "multiple_tools" if len(set(tools)) >= 2 else "normal"
                if kind in selected or not metrics.get("llm_calls"):
                    continue
                trace_path = exported.get("path")
                try:
                    local = checked_path(evidence.root, trace_path)
                    if not local.is_file():
                        raise OSError("old path")
                except (OSError, ValueError, TypeError):
                    # Earlier steps stored absolute paths. The JSON lives next
                    # to attempt.json, so a copied repository stays reviewable.
                    local = bundles[profile]["run_dir"] / Path(attempt["artifact_path"]).parent / Path(str(trace_path)).name
                document = evidence.json(local)
                spans = normalized_spans(document or {})
                if not spans:
                    continue
                selected[kind] = {"origin": "real_local_model", "profile": profile, "attempt_id": attempt["attempt_id"],
                    "attempt_path": str(bundles[profile]["run_dir"] / attempt["artifact_path"]),
                    "step": index, "query": step["spec"].get("text"), "request_id": request.get("request_id"),
                    "trace_id": request.get("trace_id"), "trace_path": str(local), "spans": spans,
                    "tools": tools, "required_tools": step["spec"].get("required_tools", []),
                    "request": request, "searches": step.get("trace_evidence", {}).get("searches", [])}
    for item in (functional or {}).get("trace_exports", []):
        kind = item.get("kind")
        if kind not in ("recovery_after_write_loss", "agent_step_limit") or kind in selected:
            continue
        path = evidence.register(item.get("path"))
        if path is None or hashlib.sha256(path.read_bytes()).hexdigest() != item.get("sha256"):
            evidence.absent("Изменён экспорт контролируемой трассы: " + str(kind))
            continue
        document = evidence.json(path)
        spans = normalized_spans(document or {})
        if not (document and document.get("format") == "nimbus-controlled-otel-trace-v1"
                and document.get("uses_real_model") is False and document.get("passed") is True and spans):
            evidence.absent("Нет успешного фактического экспорта контролируемой трассы: " + str(kind))
            continue
        selected[kind] = {"origin": "controlled_test_without_llm", "test_id": document.get("test_id"),
                          "trace_path": str(path), "spans": spans, "passed": document.get("passed")}
    for kind, title in TRACE_TITLES.items():
        if kind not in selected:
            evidence.absent("Не выбрана сохранённая трасса: " + title)
    return selected


def render_trace(evidence, kind, item):
    lines = ["### " + TRACE_TITLES[kind], ""]
    if not item:
        return lines + ["Нет подходящего сохранённого экспорта. Этот разбор ещё нужно выполнить.", ""]
    spans = item["spans"]
    ids = list(dict.fromkeys(span["trace_id"] for span in spans if span.get("trace_id")))
    lines += ["Источник: " + evidence.link(item["trace_path"]) + ". Идентификаторы: " + ", ".join("`" + value + "`" for value in ids) + ".", ""]
    if item["origin"] == "real_local_model":
        request = item["request"]
        lines += ["Настоящая локальная модель; профиль " + item["profile"] + ", попытка `" + cell(item["attempt_id"]) + "`.", "",
                  "Запрос пользователя: " + cell(item["query"]), "",
                  "Наблюдаемое решение: " + (", ".join(item["tools"]) if item["tools"] else "ответ без инструментов") +
                  ". Обязательные действия сценария: " + (", ".join(item["required_tools"]) or "не заданы") + ".", "",
                  "Ответ: " + cell(request.get("answer_text") or "[пустой текст]") + "", "",
                  "TTFT пользователя: " + metric(request.get("client_ttft_seconds")) + " с; полная длительность: " +
                  metric(request.get("client_elapsed_seconds")) + " с; состояние: " + cell(request.get("state")) + ".", ""]
        for search in item["searches"][:2]:
            documents = [str(row.get("document_id")) + " v" + str(row.get("version")) for row in search.get("fragments", [])[:5]]
            lines += ["Поиск `" + cell(search.get("query")) + "`; индекс `" + cell(search.get("index_id")) +
                      "`; первые источники: " + (", ".join(documents) or "пусто") + ".", ""]
        memory = (request.get("server_metrics") or {}).get("memory") or {}
        if memory:
            lines += ["Память в фактическом контексте: " + str(len(memory.get("selected", []))) + " записей. "
                      "Полный безопасный контекст, аргументы, результаты и оценки доступны в экспорте и " +
                      evidence.link(item["attempt_path"], "файле попытки") + ".", ""]
        lines += ["По трассе можно проверить порядок получения оснований и формирования ответа. "
                  "Смысловую правильность подтверждают отдельные ручные оценки; наличие вызова само по себе её не доказывает.", ""]
    else:
        lines += ["Управляемый тест без настоящей LLM и без рабочей пользовательской БД. "
                  "Это реальные spans SDK из выполнения теста; его значения токенов и задержек не входят в сравнение качества или нагрузки.", "",
                  "Тест: `" + cell(item["test_id"]) + "`; результат: пройден.", ""]
        if kind == "recovery_after_write_loss":
            lines += ["Воспроизводится потеря HTTP-ответа после фактического сохранения обращения. "
                      "Тест проверяет повтор с прежним ключом и ровно одну внешнюю запись. "
                      "Причина повтора — управляемый ReadError; повтор сохраняет идентичность подтверждённого действия.", ""]
        else:
            lines += ["Имитатор требует продолжить действия после разрешённого числа шагов. "
                      "Тест проверяет остановку с объяснимым состоянием и отсутствие завершённого ответа в истории. "
                      "Граница цикла обеспечивается приложением независимо от следующего решения модели.", ""]
    lines += ["| Этап в порядке начала | Длительность, с | Наблюдаемое состояние |", "| --- | ---: | --- |"]
    for span in spans[:30]:
        status = span.get("status") or span["attributes"].get("request.state") or span["attributes"].get("llm.status") or "не задано"
        lines.append("| " + cell(span["name"]) + " | " + metric(span["seconds"]) + " | " + cell(status) + " |")
    if len(spans) > 30:
        lines += ["", "Показаны первые 30 этапов; полный экспорт содержит " + str(len(spans)) + "."]
    return lines + [""]


def actual_errors(bundles):
    result, seen = [], set()
    for profile, bundle in bundles.items():
        for attempt in bundle["attempts"]:
            rows = [{"reason": row["name"], "evidence": row.get("evidence")} for row in attempt.get("automatic", {}).get("checks", []) if row.get("ok") is False]
            grade = bundle["grades"].get(attempt["attempt_id"], {})
            for group in ("facts", "support", "effects"):
                rows.extend({"reason": row.get("reason"), "evidence": row.get("evidence")} for row in grade.get(group, {}).values()
                            if row.get("pass") is False or type(row.get("score")) is int and row["score"] < 2)
            for row in rows:
                key = (profile, row["reason"])
                if key not in seen:
                    seen.add(key)
                    result.append({"profile": profile, "attempt_id": attempt["attempt_id"], **row,
                                   "path": str(bundle["run_dir"] / attempt["artifact_path"])})
    return result


def memory_result(bundle):
    ids = {attempt["case"]["case_id"] for attempt in bundle["attempts"]
           if attempt["case"].get("category") == "memory" or any(
               step.get("operation") in ("remember", "update_memory", "delete_memory")
               for step in attempt["case"].get("steps", []))}
    repeats = (bundle.get("summary") or {}).get("repeat_comparison") or {}
    rows = [row for name in ids for row in repeats.get(name, [])]
    successes = sum(row.get("scenario_pass") is True for row in rows)
    pending = any(row.get("scenario_pass") is None for row in rows)
    return {"numerator": successes, "denominator": len(rows),
            "rate": successes / len(rows) if rows and not pending else None}


def detailed_timings(bundle):
    from load import distribution
    llm, searches, tools = [], [], []
    for attempt in bundle["attempts"]:
        for step in attempt.get("steps", []):
            request = step.get("request") or {}
            if request.get("replayed"):
                continue
            observed = request.get("server_metrics") or {}
            llm.extend(row.get("ttft_seconds") for row in observed.get("llm_calls", []))
            for row in observed.get("tool_calls", []):
                (searches if row.get("name") == "search_knowledge" else tools).append(row.get("seconds"))
    return {"llm_first_fragment": distribution(llm), "search": distribution(searches), "other_tools": distribution(tools)}


def build_report(root, output, protocol, *, author="", baseline=None, candidate=None, decision=None):
    evidence = Evidence(root, output)
    if not author.strip():
        evidence.absent("Укажите автора: make report AUTHOR=\"Имя Фамилия\"")
    selected = {profile: choose(root, "eval", "summary.json", protocol, supplied=path, config=profile)
                for profile, path in (("baseline", baseline), ("candidate", candidate))}
    bundles = {profile: evaluation_bundle(evidence, summary, profile, protocol) for profile, summary in selected.items()}
    decision = choose_decision(root, protocol, decision)
    functional = choose(root, "release", "functional.json", protocol)
    demo = choose(root, "release", "switch_and_rollback.json", protocol)
    update = choose(root, "demo_update", "result.json", protocol)
    chosen = (decision or {}).get("recommended_load_profile")
    if chosen not in ("baseline", "candidate"):
        chosen = None
    loads = {level: choose(root, "load", "summary.json", protocol, config=chosen, concurrency=level) if chosen else None
             for level in (1, 4, 8)}
    for level, value in loads.items():
        if not value:
            evidence.absent("Нет нагрузки выбранной версии с параллелизмом " + str(level))
    if chosen:
        for reason in load_reasons(loads, chosen, protocol):
            evidence.absent(reason)
    for reason in evidence_reasons(functional, demo, protocol, root):
        evidence.absent(reason)
    for value, title in ((functional, "функционального допуска"), (demo, "переключения и отката"), (update, "обновления документа")):
        if not value or value.get("passed") is not True:
            evidence.absent("Нет успешного результата " + title)
    if not decision or decision.get("status") not in ("release_candidate", "keep_baseline"):
        evidence.absent("Нет положительного решения release-gate; текущий статус: " + str((decision or {}).get("status", "не выполнен")))
    if decision:
        current = assess_versions(selected["baseline"], selected["candidate"], protocol)
        if (current.get("comparisons") != decision.get("comparisons") or
                current.get("recommended_load_profile") != decision.get("recommended_load_profile")):
            evidence.absent("После решения изменились результаты оценок; повторите make release-gate")
        for profile in ("baseline", "candidate"):
            current = (selected[profile] or {}).get("_evidence_path")
            if current != decision.get("sources", {}).get(profile):
                evidence.absent("Решение о выпуске ссылается на другую оценку " + profile + "; повторите make release-gate")
    traces = selected_traces(evidence, bundles, functional)
    pointer = evidence.json(Path(root) / "config/experiment.lock.json")
    protocol_path = pointer.get("protocol_path") if pointer else None
    if protocol_path:
        evidence.register(protocol_path)
        archive = Path(protocol_path).parent / protocol.get("source_archive", "source.zip")
        evidence.register(archive)
    for name in ("compose.yaml", "compose.eval.yaml", "Dockerfile", "requirements.txt", "requirements.search.txt",
                 "config/ollama.json", "experiments/hypothesis.json", "experiments/SCORING.md", "experiments/load_mix.json",
                 "app/dialogs.py", "app/memory.py", "app/agent.py", "app/tickets.py", "app/domain_tickets.py", "tools/eval_stack.py"):
        if (Path(root) / name).is_file():
            evidence.register(name)
    model, hardware = protocol.get("model") or {}, protocol.get("hardware") or {}
    lines = ["# Отчёт по ДЗ 3", "", "Автор: " + cell(author or "нужно указать") + ".", "",
             "Протокол: `" + cell(protocol.get("protocol_id")) + "`; SHA-256: `" + protocol["protocol_sha256"] + "`.", "",
             "Отчёт собран из сохранённых результатов. Отсутствующие измерения обозначены явно; этот файл не запускает проверки и не заменяет их.", ""]
    def section(index):
        lines.extend(["## " + HEADINGS[index - 1], ""])
    section(1)
    lines += ["Фиксация протокола: " + cell(protocol.get("created_at")) + "; commit: `" + cell((protocol.get("git") or {}).get("commit")) +
              "`; изменённое рабочее дерево: " + cell((protocol.get("git") or {}).get("dirty")) + ". " + evidence.link(protocol_path, "Протокол и версии") + ".", "",
              "Оборудование и модель зафиксированы до итоговых прогонов:", "", "```json", pretty({"hardware": hardware, "model": model, "runtime": protocol.get("runtime")}), "```", "",
              "Пиковое использование CPU/GPU/RAM этим клиентом не измеряется. Значения памяти хоста описывают оборудование, а не фактический пик процесса. "
              "Локальный Ollama используется как сервер модели; агенту нужны потоковый ответ и валидируемые структурированные команды/инструменты. "
              "Параметры контекста, seed и digest приведены выше; подтверждения и права проверяет доверенный код.", "",
              "Основные команды из корня проекта (полный запуск из чистого клона описан в STEP14_README.md):", "", "```bash",
              "make up", "make health", "make model", "make seed", "make test", "make experiment-check", "```", "",
              "`make down` останавливает сервисы с сохранением томов. `make clean` удаляет данные учебного проекта после явного подтверждения. "
              "Для чистого клона необходимы Python, Docker Desktop и локальный Ollama; ключ платного API не требуется. "
              "Точные команды загрузки выбранного зафиксированного тега модели и индексирования находятся в README соответствующих этапов.", ""]
    section(2)
    contracts = [
        ("Предметная область", "domain хранит состояние организаций и обращения в PostgreSQL и предоставляет отдельный HTTP API; агент получает динамические факты через этот API.", "app/domain.py"),
        ("Диалоги и запросы", "Диалоги, сообщения и состояния запросов постоянны; конкурентный запрос того же диалога получает конфликт. Разные диалоги допускаются до общего ограничения параллелизма.", "app/dialogs.py"),
        ("Поиск", "Фрагменты документов отделены от предметного состояния; актуальность версии и область доступа проверяются до передачи текста модели.", "app/knowledge.py"),
        ("Память", "PostgreSQL — источник истины. Проверяются владелец, версия и удаление; семантический индекс можно восстановить без возврата удалённых фактов.", "app/memory.py"),
        ("Подтверждение", "Предложение имеет неизменяемый идентификатор/версию/содержимое. Отдельная команда confirm связана с владельцем; свободное «да» не является техническим подтверждением.", "app/tickets.py"),
        ("Повторы и поток", "Повтор ask связывает ключ с пользователем, диалогом и текстом; конфликт содержимого даёт 409. Поток различает служебные события и текст; незавершённая генерация не становится завершённой историей.", "app/agent.py"),
    ]
    lines += ["| Решение | Контракт реализации | Источник для проверки |", "| --- | --- | --- |"]
    for title, description, path in contracts:
        lines.append("| " + title + " | " + cell(description) + " | " + evidence.link(path) + " |")
    lines += ["", "Таблица описывает принятые контракты. Их фактическое выполнение подтверждается функциональными тестами, исходными попытками и демонстрациями ниже. "
              "Состояния запроса: running/completed/cancelled/failed. При недоступной зависимости запрос имеет контролируемый исход; повтор и срок ограничены конфигурацией. "
              "Отмена локального HTTP-запроса прекращает работу агента; немедленное освобождение всех вычислений внутри Ollama отдельно не гарантируется.", "",
              "Демонстрация обновления версии документа: " + evidence.source(update) + ".", ""]
    if update:
        lines += ["Результат: " + cell(update.get("passed")) + "; документ: `" + cell(update.get("document_id")) +
                  "`; исходный корпус: `" + cell(update.get("source_corpus_sha256")) + "`. "
                  "Изменённая копия используется только в отдельной демонстрационной БД; итоговый корпус сравнения не заменяется.", ""]
        before, after = update.get("source_corpus_sha256"), update.get("source_corpus_sha256_after")
        if not before or before != after:
            evidence.absent("Демонстрация обновления не подтверждает сохранность исходного корпуса")
        checks = update.get("checks") or []
        lines += ["Проверки перехода версии: " + str(sum(row.get("passed") is True for row in checks)) + "/" + str(len(checks)) +
                  "; LLM-вызовы: " + cell(update.get("llm_calls")) + ".", ""]
        directory = Path(root) / update["_evidence_path"]
        for check in checks:
            if isinstance(check.get("evidence"), str) and (directory.parent / check["evidence"]).is_file():
                evidence.register(directory.parent / check["evidence"])
    section(3)
    lines += [cell(protocol.get("hypothesis")), "", cell(protocol.get("single_change")), "",
              "При настройке использовались: " + "; ".join(cell(item) for item in protocol.get("development_sources", [])) + ".", "",
              cell(protocol.get("evaluation_policy")), "", "| Профиль | Версия конфигурации | Версия подсказки | SHA-256 конфигурации |", "| --- | --- | --- | --- |"]
    for profile, spec in (protocol.get("profiles") or {}).items():
        config = spec.get("configuration") or {}
        lines.append("| " + profile + " | " + cell(spec.get("config_version")) + " | " + cell(spec.get("prompt_version", config.get("prompt_version"))) + " | " + cell(spec.get("configuration_sha256")) + " |")
    lines += ["", "Критерии принятия, зафиксированные " + cell(protocol.get("created_at")) + ":", "", "```json", pretty(protocol["criteria"]), "```", "",
              "Фактические бюджеты и параметры генерации:", "", "```json",
              pretty({name: {key: value for key, value in (spec.get("configuration") or {}).items()
                             if key in ("max_planning_calls", "max_provider_attempts", "max_attempts_per_call", "max_tool_calls",
                                        "max_repeated_tool_calls", "max_parallel_requests", "max_output_tokens_per_call",
                                        "request_deadline_seconds", "max_input_bytes", "max_answer_chars", "temperature")}
                      for name, spec in protocol.get("profiles", {}).items()}), "```", ""]
    section(4)
    lines += ["Каждая попытка запускается в отдельной БД оценочного стенда из исходного шаблона; рабочие диалоги и обращения не сбрасываются. "
              "Конфигурации проходят одинаковый набор, число повторов — " + cell(protocol.get("protocol", {}).get("repeats")) + ". "
              "Идентификаторы сценариев нужны для артефактов, а ожидания не передаются агенту. " + evidence.link("tools/eval_stack.py") + ".", "",
              "Смысловая оценка ручная, по шкале 0/1/2 для фактов и поддержки источниками; эффекты оцениваются true/false. "
              "У каждой оценки сохраняются основание и ссылка на конкретное доказательство. Сценарий успешен только при всех обязательных автоматических и смысловых условиях. "
              "Платный или локальный LLM-судья не вызывается; число его запросов и токенов — 0. " + evidence.link("experiments/SCORING.md", "Опубликованная шкала") + ".", "",
              "| Профиль | Сценарии | Повторы | Сохранено попыток | Ручная оценка |", "| --- | ---: | ---: | ---: | --- |"]
    for profile, value in selected.items():
        value = value or {}
        review = value.get("manual_review") or {}
        lines.append("| " + profile + " | " + cell(value.get("case_count")) + " | " + cell(value.get("requested_repeats")) + " | " + cell(value.get("recorded_attempts")) +
                     "/" + cell(value.get("expected_attempts")) + " | " + cell(review.get("reviewed_attempts")) + " проверено; " + cell(review.get("pending_attempts")) + " осталось |")
    own_path = Path(root) / "data/cases_own.jsonl"
    if own_path.is_file():
        own = [json.loads(line) for line in own_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        lines += ["", "Собственные сценарии: " + str(len(own)) + ". " + evidence.link(own_path) + ".", "", "| ID | Какая ошибка проверяется |", "| --- | --- |"]
        for case in own:
            lines.append("| " + cell(case.get("case_id")) + " | " + cell(case.get("why_it_matters") or case.get("purpose") or case.get("description") or case.get("title")) + " |")
        if len(own) < 12:
            evidence.absent("В собственном наборе меньше 12 сценариев")
    else:
        evidence.absent("Не найден файл 12 собственных сценариев")
    lines += ["", "Открытый набор не является скрытой независимой выборкой. После просмотра финальных ошибок изменение реализации требует новой фиксации и полного повторного сравнения. "
              "Повторы при фиксированном seed показывают наблюдаемую вариативность, но не гарантируют детерминизм модели.", ""]
    section(5)
    lines += ["| Метрика | Baseline | Candidate | Определение знаменателя |", "| --- | ---: | ---: | --- |"]
    for field, label, definition in (("scenario_success", "Успех полного сценария", "Все сценарии × повторы; только после ручной оценки"),
        ("retrieval_hit_at_k", "Все нужные документы в top-5", "Только сообщения с размеченными источниками; первый фактический поиск"),
        ("retrieval_document_recall_at_k", "Документный recall@5", "Число требуемых документов по размеченным сообщениям"),
        ("facts", "Полнота обязательных фактов", "Набранные баллы / 2 × число критериев"),
        ("support", "Поддержка утверждений", "Набранные баллы / 2 × число критериев"),
        ("mandatory_tools", "Обязательные инструменты", "Корректно выполненные обязательные вызовы / все обязательные вызовы")):
        values = [fraction((selected[profile] or {}).get("quality", {}).get(field)) for profile in ("baseline", "candidate")]
        lines.append("| " + label + " | " + values[0] + " | " + values[1] + " | " + definition + " |")
    lines.append("| Сценарии памяти | " + fraction(memory_result(bundles["baseline"])) + " | " +
                 fraction(memory_result(bundles["candidate"])) + " | Попытки сценариев категории memory или с явными операциями памяти |")
    lines += ["", "Нарушения актуальности/доступа/подтверждения учитываются отдельно от качества текста:", ""]
    for profile, value in selected.items():
        value = value or {}
        hard = value.get("hard_invariants")
        lines += ["- " + profile + ": " + ("нет данных" if not isinstance(hard, dict) else str(len(hard.get("violations", []))) + " нарушений; проверка=" + str(hard.get("pass"))) +
                  ". " + evidence.source(selected[profile]) + "."]
    lines += ["", "Сравнение повторных прогонов:", "", "| Профиль | Полностью оценённые сценарии с повторами | Разные исходы повторов | Ещё не оценено |", "| --- | ---: | --- | ---: |"]
    for profile, value in selected.items():
        cases = (value or {}).get("repeat_comparison") or {}
        observed = {name: rows for name, rows in cases.items() if len(rows) >= 2 and all(row.get("scenario_pass") is not None for row in rows)}
        varying = [name for name, rows in observed.items() if len({row["scenario_pass"] for row in rows}) > 1]
        lines.append("| " + profile + " | " + str(len(observed)) + " | " + (", ".join(varying) if varying else "не наблюдались в оценённых повторах") + " | " + str(len(cases) - len(observed)) + " |")
    lines += ["", "Изменения успеха и Hit@5 в решении: " + (cell((decision or {}).get("comparisons")) if decision else "нет сравнения") + ". "
              "Сводки не заменяют сохранённые ответы, аргументы, состояния БД и основания ручных оценок.", ""]
    section(6)
    lines += ["TTFT клиента измеряется от отправки ask до первого непустого delta.text; accepted/status/proposal не считаются началом ответа. "
              "Полная клиентская длительность заканчивается закрытием SSE/ошибкой. Серверные границы и времена каждого LLM-вызова сохраняются отдельно. "
              "Нулевая отсутствующая метрика не подставляется. Выборки успешных задержек исключают ошибки и отмены, их доли показаны отдельно.", "",
              "| Профиль | LLM-попытки | Токены вход/выход | Полнота usage | p50/p95 TTFT, с | p50/p95 ответа, с |", "| --- | ---: | --- | --- | --- | --- |"]
    for profile, value in selected.items():
        metrics = (value or {}).get("metrics") or {}
        tokens = metrics.get("tokens") or {}
        lines.append("| " + profile + " | " + cell(metrics.get("llm_attempts")) + " | " + cell(tokens.get("reported_input")) + "/" + cell(tokens.get("reported_output")) +
                     " | " + cell(tokens.get("complete")) + " | " + pair(metrics.get("success_ttft_seconds")) + " | " + pair(metrics.get("success_latency_seconds")) + " |")
    lines += ["", "Внутренние наблюдаемые задержки не смешиваются с TTFT пользователя:", "",
              "| Профиль | p50/p95 первого фрагмента LLM, с | p50/p95 поиска, с | p50/p95 других инструментов, с |", "| --- | --- | --- | --- |"]
    for profile, bundle in bundles.items():
        timing = detailed_timings(bundle)
        lines.append("| " + profile + " | " + pair(timing["llm_first_fragment"]) + " | " + pair(timing["search"]) + " | " + pair(timing["other_tools"]) + " |")
    lines += ["", "Первый фрагмент отдельного LLM-вызова может быть текстом или структурированной командой. "
              "Он отличается от первого содержательного ответа пользователю. Для отмены/ошибки до фрагмента значение отсутствует. "
              "Время на стороне Ollama наблюдается через HTTP и доступные provider_metrics; отдельная внутренняя очередь сервера полностью не измеряется.", "",
              "| Профиль | Запросы пользователя | LLM-попыток / запрос | Сообщённые токены / запрос | Сообщённые токены / успешный сценарий |", "| --- | ---: | ---: | ---: | ---: |"]
    for profile, value in selected.items():
        measures = (value or {}).get("metrics") or {}
        count, attempts = measures.get("request_count"), measures.get("llm_attempts")
        tokens = measures.get("tokens") or {}
        incoming, outgoing = tokens.get("reported_input"), tokens.get("reported_output")
        total = incoming + outgoing if number(incoming) and number(outgoing) else None
        success = (value or {}).get("quality", {}).get("scenario_success") or {}
        successful_count = success.get("numerator") if success.get("rate") is not None else None
        average = attempts / count if number(attempts) and number(count) and count > 0 else None
        per_request = total / count if total is not None and number(count) and count > 0 else None
        per_success = total / successful_count if total is not None and number(successful_count) and successful_count > 0 else None
        incomplete = " (неполное usage)" if total is not None and tokens.get("complete") is not True else ""
        lines.append("| " + profile + " | " + cell(count) + " | " + metric(average) + " | " + metric(per_request) + incomplete +
                     " | " + metric(per_success) + incomplete + " |")
    lines += ["", "Нагрузка выбранной версии: " + (chosen or "версия ещё не выбрана") + ". Каждый уровень — 3 отдельно сохранённых запроса прогрева, затем фиксированная смесь из 6 запросов × 5. "
              "Каждый запрос получает новый диалог и ключ. Клиент не повторяет 429, внутренние повторы агента учитываются. " + evidence.link("experiments/load_mix.json", "Смесь") + ".", "",
              "| Параллелизм | Известные исходы/30 | Успехи | Ошибки | Отмены | p50/p95 первого текста, с | p50/p95 ответа, с | Успехов/с |", "| ---: | ---: | --- | --- | --- | --- | --- | ---: |"]
    for level, value in loads.items():
        value = value or {}
        latency = value.get("latency_seconds") or {}
        lines.append("| " + str(level) + " | " + cell(value.get("known_terminal")) + "/30 | " + fraction(value.get("success")) + " | " + fraction(value.get("errors")) +
                     " | " + fraction(value.get("cancelled")) + " | " + pair(latency.get("successful_ttft")) + " | " + pair(latency.get("successful")) + " | " +
                     metric(value.get("throughput", {}).get("successful_requests_per_second")) + " |")
    lines += ["", "Ближайший ранг: p95 занимает позицию ceil(0.95 × n). При 30 исходах оценка p95 зависит от нескольких наблюдений. "
              "Закрытый цикл нагрузки создаёт новый запрос после исхода предыдущего; быстрые 429 могут быстро исчерпать очередь. "
              "Пропускная способность делит успешные ответы на время всей измеряемой партии, включая клиентскую сверку исхода.", ""]
    for level, value in loads.items():
        if value:
            lines += ["- C=" + str(level) + ": HTTP " + cell(value.get("http_statuses")) + "; завершения по лимиту " + fraction(value.get("limits")) +
                      "; запросы с повтором " + fraction(value.get("retried_requests")) + "; неизвестные исходы " + cell(value.get("unknown_outcomes")) +
                      ". " + evidence.source(value) + "."]
    lines += ["", "Денежные затраты на API локального Ollama — 0 USD: коммерческий провайдер не вызывается. Это определение границы затрат, "
              "а не тариф на вычисления. Электричество, амортизация и стоимость оборудования не оценены. Для успешного сценария API-стоимость равна 0 USD только при наличии хотя бы одного успешного сценария; "
              "если их нет или оценка не завершена, стоимость успеха не определена. Затраты LLM-судьи — 0 вызовов, 0 токенов, 0 USD. "
              "Фактическое время ручной проверки не измерялось. Дата фиксации границы: " + cell(protocol.get("created_at")) + ".", ""]
    section(7)
    for kind in TRACE_TITLES:
        lines += render_trace(evidence, kind, traces.get(kind))
    errors = actual_errors(bundles)
    lines += ["### Наблюдаемые ошибки и ограничения", ""]
    if errors:
        lines += ["Ниже первые разные причины из автоматических проверок и ручных оценок; все остальные сохранены в исходных попытках.", "",
                  "| Профиль / попытка | Причина | Доказательство |", "| --- | --- | --- |"]
        for item in errors[:8]:
            lines.append("| " + item["profile"] + " / " + cell(item["attempt_id"]) + " | " + cell(item["reason"]) + " | " +
                         evidence.link(item["path"], "попытка") + "; " + cell(item["evidence"]) + " |")
    else:
        lines += ["В доступных исходных проверках не выделены ошибки. Это не доказывает отсутствие ошибок на новых формулировках; незавершённая ручная оценка не даёт такого вывода."]
    lines += ["", "Дополнительные ограничения интерпретации: открытый набор допускает переобучение методики; малая выборка нагрузки делает p95 неточным; "
              "управляемые сбои подтверждают контракт при конкретной инъекции, но не исчерпывают реальные сетевые отказы. "
              "Если фактических ошибок меньше трёх, эти ограничения и две воспроизводимые трассы сбоев должны быть разобраны автором при защите.", ""]
    section(8)
    lines += ["Функциональный допуск: " + evidence.source(functional) + "; результат: " + cell((functional or {}).get("passed")) + ".", "",
              "Переключение baseline → candidate → baseline: " + evidence.source(demo) + "; история сохранена: " + cell((demo or {}).get("history_preserved")) + ".", ""]
    if demo:
        lines += ["| Профиль | Запрос | Фактическая конфигурация | Исход |", "| --- | --- | --- | --- |"]
        for request in demo.get("requests", []):
            lines.append("| " + cell(request.get("expected_profile")) + " | " + cell(request.get("request_id")) + " | " + cell(request.get("config_version")) + " | " + cell(request.get("state")) + " |")
        lines += [""]
    lines += ["Сохранённое решение: **" + cell((decision or {}).get("status", "не выполнено")) + "**. " + evidence.source(decision) + ".", ""]
    for key, title in (("candidate_reasons", "Основания по candidate"), ("baseline_reasons", "Ограничения baseline"), ("missing", "Не хватает для решения")):
        values = (decision or {}).get(key) or []
        if values:
            lines += [title + ":", "", *["- " + cell(value) for value in values], ""]
    if decision and decision.get("author_note"):
        lines += ["Комментарий автора решения: " + cell(decision["author_note"]), ""]
    lines += ["Команды проверки и демонстрации:", "", "```bash", "make release-check", "make release-eval CONFIG=baseline",
              "make demo-update", "make release-demo", "make release-recommend", "make release-gate", "```", "",
              "Компактный release-eval — отдельный ручной прогон настоящей модели; его сценарии уже входят в полную итоговую оценку. "
              "release-gate требует полную оценку обеих версий, заполненные ручные оценки, нагрузку выбранной версии, функциональные результаты и сохранность истории при откате. "
              "Решение не переключает приложение автоматически; явная команда: `make release-switch CONFIG=baseline` или `CONFIG=candidate`. "
              "Перед реальными данными потребуются отдельная проверка аутентификации, управление секретами, резервное копирование и оценка качества на новых независимых данных; учебный набор этого не подтверждает.", ""]
    section(9)
    lines += ["| Назначение | Сохранённый файл |", "| --- | --- |",
              "| Зафиксированный протокол | " + evidence.link(protocol_path) + " |"]
    for profile, value in selected.items():
        lines.append("| Итоговая оценка " + profile + " | " + evidence.source(value) + " |")
        directory = bundles[profile]["run_dir"]
        if directory and (directory / "semantic_review.json").is_file():
            lines.append("| Ручные основания " + profile + " | " + evidence.link(directory / "semantic_review.json") + " |")
    for level, value in loads.items():
        lines.append("| Нагрузка C=" + str(level) + " | " + evidence.source(value) + " |")
        if value:
            directory = Path(root) / value["_evidence_path"]
            for name in ("manifest.json", "warmup.jsonl", "requests.jsonl", "state_after.json"):
                if (directory.parent / name).is_file():
                    evidence.register(directory.parent / name)
    lines += ["| Функциональные тесты | " + evidence.source(functional) + " |", "| Обновление документа | " + evidence.source(update) + " |",
              "| Переключение / откат | " + evidence.source(demo) + " |", "| Решение | " + evidence.source(decision) + " |", "",
              "Полный список использованных файлов, их размеры и SHA-256: [evidence-index.json](evidence-index.json). "
              "Пути относительные; исходный репозиторий с reports нужно передавать целиком. Ссылка localhost из трассы сама по себе не заменяет сохранённый JSON.", "",
              "Повторные команды итогового эксперимента:", "", "```bash", "make experiment-freeze",
              "make eval CONFIG=baseline", "make eval CONFIG=candidate", "make release-recommend"]
    for command in (functional or {}).get("commands", []):
        if command.get("log"):
            evidence.register(command["log"])
    if chosen:
        lines += [f"make load CONFIG={chosen} CONCURRENCY={level}" for level in (1, 4, 8)]
    else:
        lines += ["# После release-recommend используйте рекомендованный CONFIG на уровнях 1, 4, 8."]
    lines += ["make release-gate", "make report", "```", "",
              "После каждого eval нужно открыть сохранённую страницу review.html, заполнить оценки и импортировать JSON командой "
              "`make review-import RUN=папка_прогона FILE=файл_оценок`. До этого успех сценария и допуск остаются неполными.", ""]
    if evidence.missing:
        lines += ["## Что ещё нужно заполнить или подтвердить", "", *["- " + cell(value) for value in evidence.missing], ""]
    status = "draft_missing_evidence" if evidence.missing else "assembled_from_saved_evidence"
    lines.insert(8, "Статус сборки: **" + status + "**.\n")
    index = {"format": "nimbus-final-report-v1", "status": status, "created_at_utc": datetime.now(timezone.utc).isoformat(),
             "author": author or None, "protocol_sha256": protocol["protocol_sha256"], "selected_config": chosen,
             "missing": evidence.missing, "warnings": evidence.warnings, "artifacts": list(evidence.files.values()),
             "trace_cases": {kind: {key: value for key, value in item.items() if key not in ("request", "spans", "searches")}
                             for kind, item in traces.items()},
             "summary_sources": {profile: (value or {}).get("_evidence_path") for profile, value in selected.items()}}
    return "\n".join(lines), index


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", default="")
    parser.add_argument("--baseline")
    parser.add_argument("--candidate")
    parser.add_argument("--decision")
    args = parser.parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    from experiment_common import atomic_json, new_run_dir, require_protocol
    protocol = require_protocol(root)
    output = new_run_dir(root, "final", "report")
    text, index = build_report(root, output, protocol, author=args.author, baseline=args.baseline,
                               candidate=args.candidate, decision=args.decision)
    path = output / "REPORT.md"
    path.write_text(text, encoding="utf-8")
    index["report_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(output / "evidence-index.json", index)
    print("Отчёт: " + str(path.relative_to(root)))
    print("Состояние: " + index["status"])
    if index["missing"]:
        print("Не хватает подтверждений: " + str(len(index["missing"])) + ". Они перечислены в конце отчёта.")
    print("Создание отчёта не запускает модель и не означает автоматический допуск к выпуску.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print("Не удалось собрать отчёт: " + str(error), file=sys.stderr)
        raise SystemExit(2)
