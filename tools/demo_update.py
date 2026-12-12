"""Демонстрация смены версии документа в отдельной БД, без вызовов LLM."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

from chat import Client, ClientError
from eval_stack import EvalStack, StackError
from experiment_common import (
    atomic_json, export_trace, new_run_dir, require_protocol,
    verify_server_profile, verify_stack,
)


FORMAT = "nimbus-document-update-v1"
QUERY = "Сколько дней хранится учебный экспорт тестового проекта «Лазурный компас»?"
NAMESPACE = "main"

# Fixed read-only evidence query. No model/user text is interpolated into SQL.
# EvalStack.state() checks ownership before this query runs in the same locked DB.
KNOWLEDGE_SQL = """
SELECT json_build_object(
  'totals', json_build_object(
    'indexes', (SELECT count(*) FROM kb_indexes),
    'documents', (SELECT count(*) FROM kb_documents),
    'chunks', (SELECT count(*) FROM kb_chunks)),
  'indexes', COALESCE((SELECT json_agg(row_to_json(r)) FROM (
    SELECT i.index_id,
      (SELECT count(*) FROM kb_documents d WHERE d.index_id=i.index_id) AS documents,
      (SELECT count(*) FROM kb_chunks c WHERE c.index_id=i.index_id) AS chunks
    FROM kb_indexes i ORDER BY i.index_id) r), '[]'::json),
  'active_indexes', COALESCE((SELECT json_agg(row_to_json(r)) FROM (
    SELECT namespace,index_id FROM kb_active_index ORDER BY namespace) r), '[]'::json),
  'active_documents', COALESCE((SELECT json_agg(row_to_json(r)) FROM (
    SELECT a.namespace,d.index_id,d.document_id,d.version,d.status,d.scope,d.tenant_id,
      d.title,d.text,d.source_kind,d.content_hash,
      (SELECT count(*) FROM kb_chunks c WHERE c.index_id=d.index_id
        AND c.document_id=d.document_id AND c.version=d.version) AS chunks
    FROM kb_active_index a JOIN kb_documents d ON d.index_id=a.index_id
    ORDER BY a.namespace,d.document_id,d.version) r), '[]'::json),
  'duplicate_documents', (SELECT count(*) FROM (
    SELECT index_id,document_id,version FROM kb_documents
    GROUP BY index_id,document_id,version HAVING count(*)>1) r),
  'duplicate_chunks', (SELECT count(*) FROM (
    SELECT index_id,document_id,version,chunk_id FROM kb_chunks
    GROUP BY index_id,document_id,version,chunk_id HAVING count(*)>1) r)
);
"""


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def build_corpora(raw, document_id):
    """Append only a synthetic document; keep original source records identical."""
    documents = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not documents or any(not isinstance(item, dict) for item in documents):
        raise ValueError("Исходный корпус должен содержать JSON-объекты документов")
    if any(item.get("document_id") == document_id for item in documents):
        raise ValueError("Идентификатор тестового документа уже есть в исходном корпусе")
    first = {
        "document_id": document_id, "version": 1,
        "title": "Учебный экспорт проекта «Лазурный компас»",
        "text": "Правило тестового проекта «Лазурный компас»: учебный экспорт хранится 7 дней, затем удаляется. "
                "Правило применяется только к синтетическому примеру обновления документа.",
        "scope": "public", "tenant_id": None, "status": "current", "source_kind": "manual",
    }
    second = {**first, "version": 2, "text": first["text"].replace("7 дней", "11 дней")}

    def encode(items):
        return "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)

    return {
        "v1": encode([*documents, first]),
        "v2": encode([*documents, {**first, "status": "obsolete"}, second]),
        "document_v1": first, "document_v2": second,
    }


def active_document_rows(snapshot, document_id):
    return [row for row in snapshot.get("active_documents", [])
            if row.get("namespace") == NAMESPACE and row.get("document_id") == document_id]


def write_summary(directory, record):
    status = "ПРОЙДЕНО" if record["passed"] else "НЕ ПРОЙДЕНО"
    lines = ["# Обновление документа: " + status, "",
             "Команда повторения из папки проекта: `make demo-update`.", "",
             "Каждый запуск создаёт отдельную оценочную БД и две копии корпуса. "
             "Тестовый документ добавляется только в эти копии.", "",
             "- База: `" + str(record.get("database", "не создана")) + "`.",
             "- Документ: `" + record["document_id"] + "`.",
             "- Протокол: `" + record["protocol_sha256"] + "`.",
             "- SHA-256 исходного корпуса: `" + record["source_corpus_sha256"] + "`.",
             "- Вызовы LLM: " + str(record.get("llm_calls", "не удалось подтвердить")) + ".", "",
             "## Последовательность", "",
             "1. Индексация `corpus-v1.jsonl`: синтетический документ версии 1 имеет статус current и срок 7 дней.",
             "2. Обычный HTTP-поиск `/knowledge/search` возвращает версию 1.",
             "3. Индексация `corpus-v2.jsonl`: версия 1 становится obsolete, версия 2 — current со сроком 11 дней.",
             "4. Поиск по тому же вопросу и по прежнему тексту возвращает версию 2; версия 1 отсутствует в ответах поиска.",
             "5. Повторная индексация второй копии оставляет прежние ID индекса, строки документов и число фрагментов.",
             "6. Проверяются неизменность исходного корпуса и отсутствие запросов агента.", "",
             "## Проверки", "", "| Проверка | Результат | Доказательство |", "|---|---|---|"]
    for item in record["checks"]:
        evidence = str(item.get("evidence", "result.json")).replace("|", "\\|")
        lines.append("| " + item["name"] + " | " + ("OK" if item["passed"] else "FAIL") + " | " + evidence + " |")
    lines += ["", "## Сохранённые данные", "",
              "`result.json` содержит итог и привязку к протоколу; `commands.json` — порядок фактических действий. "
              "Файлы `*-state.json` содержат состояние оценочной БД, а `*-knowledge.json` — фактические строки "
              "активного индекса и SQL-подсчёты документов и фрагментов. "
              "Ответы поиска лежат в `search-*.json`, экспорт трасс — в `traces/`.", "",
              "Архивные индексы и устаревшие фрагменты могут храниться в PostgreSQL. "
              "Их исключение из обычного поиска проверяется фильтром current, фактическими результатами "
              "и переключением активного индекса. Значение сходства не используется как оценка качества ответа LLM.", ""]
    if record.get("error"):
        lines += ["## Причина остановки", "", str(record["error"]["message"]), ""]
    (directory / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run_demo(root):
    root = Path(root).resolve()
    protocol = require_protocol(root)
    source = root / "data/knowledge.jsonl"
    raw = source.read_bytes()
    source_hash = checksum(raw)
    directory = new_run_dir(root, "demo_update", "baseline")
    document_id = "TEST-DOC-" + uuid4().hex[:12]
    record = {
        "format": FORMAT, "started_at": timestamp(), "finished_at": None,
        "protocol_sha256": protocol["protocol_sha256"], "config": "baseline",
        "document_id": document_id, "source_corpus_sha256": source_hash,
        "checks": [], "stages": {}, "trace_exports": [], "commands": [], "passed": False,
        "llm_calls": None, "error": None,
    }
    stack = None

    def check(name, condition, evidence):
        record["checks"].append({"name": name, "passed": bool(condition), "evidence": evidence})
        print(("OK: " if condition else "FAIL: ") + name)
        atomic_json(directory / "result.json", record)

    def save_state(label):
        state = stack.state()  # verifies this DB belongs to the locked evaluation stack
        knowledge = stack._json_sql(KNOWLEDGE_SQL, stack.database)
        if not isinstance(knowledge, dict):
            raise ValueError("Некорректный SQL-снимок индекса")
        atomic_json(directory / (label + "-state.json"), state)
        atomic_json(directory / (label + "-knowledge.json"), knowledge)
        record["stages"][label] = {
            "state_path": label + "-state.json", "knowledge_path": label + "-knowledge.json",
            "counts": state.get("counts"), "index_totals": knowledge.get("totals"),
        }
        return state, knowledge

    try:
        corpora = build_corpora(raw.decode("utf-8"), document_id)
        for version in ("v1", "v2"):
            (directory / ("corpus-" + version + ".jsonl")).write_text(corpora[version], encoding="utf-8")
        record["corpus_copies"] = {
            version: {"path": "corpus-" + version + ".jsonl", "sha256": checksum(corpora[version].encode("utf-8"))}
            for version in ("v1", "v2")
        }
        check("Исходный корпус совпадает с зафиксированным протоколом",
              protocol.get("source_hashes", {}).get("data/knowledge.jsonl") == source_hash, "result.json")
        with EvalStack(root) as stack:
            metadata = stack.prepare()
            verify_stack(protocol, metadata)
            record["stack"] = metadata
            record["database"] = stack.new_case("baseline", "document-update-" + document_id)
            settings = stack.client_settings()
            client = Client(root, "alice", base_url=settings["base_url"], settings=settings["values"])
            record["server_configuration"] = verify_server_profile(client, protocol, "baseline")
            record["commands"].append({"operation": "new_case", "profile": "baseline", "database": stack.database})
            before_state, before = save_state("before")
            check("Отдельная БД не содержит тестового документа",
                  not active_document_rows(before, document_id), "before-knowledge.json")

            def seed(version, label):
                command = {"operation": "seed_knowledge", "database": stack.database,
                           "argv_in_app": ["python", "-m", "app.knowledge", "seed"],
                           "stdin_path": "corpus-" + version + ".jsonl"}
                record["commands"].append(command)
                result = json.loads(stack.seed_knowledge(corpora[version]))
                if not isinstance(result, dict):
                    raise ValueError("Индексация вернула некорректный JSON")
                atomic_json(directory / (label + "-seed.json"), result)
                return result

            def search(label, query, version, index_id):
                body = {"query": query, "top_k": 5}
                record["commands"].append({"operation": "http", "method": "POST", "path": "/knowledge/search",
                                           "user": "alice", "database": stack.database, "body": body})
                response = client.json_request("/knowledge/search", body, timeout=90)
                path = "search-" + label + ".json"
                atomic_json(directory / path, response)
                result = response.get("result", {})
                fragments = result.get("fragments", [])
                matched = [item for item in fragments if item.get("document_id") == document_id]
                expected_text = corpora["document_v" + str(version)]["text"]
                check(label + ": нужная версия найдена обычным поиском",
                      bool(matched) and all(item.get("version") == version and item.get("status") == "current"
                      and isinstance(item.get("text"), str) and bool(item["text"])
                      and item["text"] in expected_text for item in matched), path)
                check(label + ": выдача содержит только действующие версии",
                      result.get("filters", {}).get("status") == "current"
                      and all(item.get("status") == "current" for item in fragments), path)
                check(label + ": поиск использует активированный индекс", result.get("index_id") == index_id, path)
                trace = export_trace(client, response.get("trace_id"), directory / "traces", settings["jaeger_url"])
                exported = {"label": label, "trace_id": response.get("trace_id"), "ok": trace.get("ok"),
                            "path": str(Path(trace["path"]).relative_to(directory)) if trace.get("path") else None,
                            "error": trace.get("error")}
                record["trace_exports"].append(exported)
                check(label + ": трасса поиска экспортирована", trace.get("ok") is True,
                      exported["path"] or path)

            first_seed = seed("v1", "v1")
            first_state, first = save_state("v1")
            first_rows = active_document_rows(first, document_id)
            check("SQL: версия 1 активна, её фрагменты сохранены",
                  len(first_rows) == 1 and first_rows[0].get("version") == 1
                  and first_rows[0].get("status") == "current" and first_rows[0].get("chunks", 0) > 0,
                  "v1-knowledge.json")
            search("v1", QUERY, 1, first_seed.get("index_id"))

            second_seed = seed("v2", "v2")
            second_state, second = save_state("v2")
            second_rows = active_document_rows(second, document_id)
            check("SQL: версия 1 устарела, версия 2 активна и имеет новое содержание",
                  len(second_rows) == 2
                  and {(row.get("version"), row.get("status")) for row in second_rows} == {(1, "obsolete"), (2, "current")}
                  and all(row.get("text") == corpora["document_v" + str(row["version"])]["text"]
                          and row.get("chunks", 0) > 0 for row in second_rows), "v2-knowledge.json")
            check("Активный индекс переключился на новую версию корпуса",
                  isinstance(second_seed.get("index_id"), str) and second_seed["index_id"] != first_seed.get("index_id")
                  and any(item.get("namespace") == NAMESPACE and item.get("index_id") == second_seed["index_id"]
                          for item in second.get("active_indexes", [])), "v2-seed.json; v2-knowledge.json")
            search("v2-same-question", QUERY, 2, second_seed.get("index_id"))
            search("v2-old-text", corpora["document_v1"]["text"], 2, second_seed.get("index_id"))

            repeated_seed = seed("v2", "repeated")
            final_state, repeated = save_state("repeated")
            check("Повторный seed возвращает unchanged и прежний индекс",
                  repeated_seed.get("status") == "unchanged" and repeated_seed.get("index_id") == second_seed.get("index_id"),
                  "v2-seed.json; repeated-seed.json")
            check("Повторный seed не изменил строки документов и число фрагментов",
                  second == repeated and repeated.get("duplicate_documents") == 0 and repeated.get("duplicate_chunks") == 0,
                  "v2-knowledge.json; repeated-knowledge.json")
            request_rows = [state.get("requests") for state in (before_state, first_state, second_state, final_state)]
            no_llm = all(rows == [] for rows in request_rows)
            record["llm_calls"] = 0 if no_llm else None
            check("Демонстрация не создавала запросы агента и не вызывала LLM", no_llm,
                  "before-state.json; v1-state.json; v2-state.json; repeated-state.json")
            check("Диалоги, память, обращения и операции записи не изменились",
                  all(before_state.get(key) == final_state.get(key)
                      for key in ("dialogs", "messages", "memories", "proposals", "tickets", "ticket_operations")),
                  "before-state.json; repeated-state.json")
    except (ClientError, StackError, OSError, ValueError, TypeError, KeyError) as error:
        message = str(error)
        record["error"] = {"code": getattr(error, "code", "demo_failed"),
                           "message": stack.safe(message) if stack is not None else message}
    finally:
        try:
            record["source_corpus_sha256_after"] = checksum(source.read_bytes())
        except OSError:
            record["source_corpus_sha256_after"] = None
        check("Исходный корпус для baseline и candidate остался неизменным",
              record["source_corpus_sha256_after"] == source_hash, "result.json")
        record["finished_at"] = timestamp()
        record["passed"] = record["error"] is None and bool(record["checks"]) and all(item["passed"] for item in record["checks"])
        atomic_json(directory / "commands.json", record["commands"])
        atomic_json(directory / "result.json", record)
        write_summary(directory, record)
    return directory, record


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        directory, result = run_demo(root)
    except (ClientError, StackError, OSError, ValueError) as error:
        print("Проверка не запущена: " + str(error), file=sys.stderr)
        return 1
    print("Результат: " + str((directory / "result.json").relative_to(root.resolve())))
    print("Разбор: " + str((directory / "README.md").relative_to(root.resolve())))
    if result["error"]:
        print("Остановка: " + result["error"]["message"], file=sys.stderr)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
