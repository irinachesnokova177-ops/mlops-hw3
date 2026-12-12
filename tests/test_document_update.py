"""Offline fixture tests for isolated document-update evidence, without LLM/Docker."""
from contextlib import redirect_stdout, redirect_stderr
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import demo_update
from app.knowledge_core import content_hash, parse_documents


def encode(records):
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


class FixtureStack:
    def __init__(self, root, *, stale=False, duplicate=False, mutate_source=False, fail_seed=False):
        self.root = root
        self.database = None
        self.stale, self.duplicate, self.mutate_source, self.fail_seed = stale, duplicate, mutate_source, fail_seed
        self.indexes = {}
        self.active = None
        self.calls = []
        self.private = "fixture-token-private-do-not-save"
        self._import((root / "data/knowledge.jsonl").read_text())

    def __enter__(self):
        self.calls.append("enter")
        return self

    def __exit__(self, *_):
        self.calls.append("exit")

    def prepare(self):
        self.calls.append("prepare")
        return {"project": "nimbus-hw3-eval-fixture", "image_id": "fixture"}

    def new_case(self, profile, label):
        self.calls.append(("new_case", profile, label))
        self.database = "hw3_eval_case_fixture"
        return self.database

    def client_settings(self):
        return {"base_url": "http://127.0.0.1:9100", "jaeger_url": "http://127.0.0.1:17686",
                "values": {"TOKEN_ALICE": self.private}}

    def safe(self, value):
        return str(value).replace(self.private, "[REDACTED]")

    def _import(self, raw):
        records = parse_documents(raw)
        index = hashlib.sha256(encode(records).encode()).hexdigest()
        existing = index in self.indexes
        if existing and self.duplicate:
            self.indexes[index]["extra_chunks"] += 1
        if not existing:
            self.indexes[index] = {"documents": records, "extra_chunks": 0}
        self.active = index
        return json.dumps({"status": "unchanged" if existing else "created", "index_id": index,
                           "documents": len(records), "chunks": len(records)})

    def seed_knowledge(self, raw):
        self.calls.append("seed")
        if self.fail_seed:
            raise demo_update.StackError("seed stopped " + self.private)
        if self.mutate_source and any(record.get("version") == 2 for record in parse_documents(raw)
                                      if record["document_id"].startswith("TEST-DOC-")):
            with (self.root / "data/knowledge.jsonl").open("a") as file:
                file.write("\n")
        return self._import(raw)

    def state(self):
        self.calls.append("state")
        return {"database": self.database, "requests": [], "dialogs": [], "messages": [],
                "memories": [], "proposals": [], "tickets": [{"ticket_id": "T100"}],
                "ticket_operations": [], "counts": {"requests": 0}}

    def _json_sql(self, statement, database):
        self.calls.append("sql")
        if statement != demo_update.KNOWLEDGE_SQL or database != self.database:
            raise AssertionError("Only fixed SQL in the selected isolated database is allowed")
        rows = []
        for item in self.indexes[self.active]["documents"]:
            rows.append({**copy.deepcopy(item), "namespace": "main", "index_id": self.active,
                         "content_hash": content_hash(item), "chunks": 1})
        indexes = [{"index_id": key, "documents": len(value["documents"]),
                    "chunks": len(value["documents"]) + value["extra_chunks"]}
                   for key, value in sorted(self.indexes.items())]
        return {"totals": {"indexes": len(indexes), "documents": sum(item["documents"] for item in indexes),
                           "chunks": sum(item["chunks"] for item in indexes)},
                "indexes": indexes, "active_indexes": [{"namespace": "main", "index_id": self.active}],
                "active_documents": rows, "duplicate_documents": 0, "duplicate_chunks": 0}


class FixtureClient:
    def __init__(self, stack):
        self.stack = stack
        self.calls = []
        self.secrets = [stack.private]

    def json_request(self, path, body, timeout):
        self.calls.append((path, body, timeout))
        if path != "/knowledge/search":
            raise AssertionError("No LLM endpoint is allowed")
        documents = self.stack.indexes[self.stack.active]["documents"]
        target = [item for item in documents if item["document_id"].startswith("TEST-DOC-")
                  and (item["status"] == "current" or self.stack.stale)]
        return {"trace_id": format(len(self.calls), "032x"),
                "result": {"index_id": self.stack.active, "filters": {"status": "current"},
                           "fragments": [{**copy.deepcopy(item), "score": 0.9, "chunk_id": item["document_id"] + "@" + str(item["version"])}
                                         for item in target]}}


class DocumentUpdateEvidence(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "data").mkdir()
        self.original = {"document_id": "original", "version": 1, "title": "Исходная статья",
                         "text": "Исходное правило сервиса.", "scope": "public", "tenant_id": None,
                         "status": "current", "source_kind": "manual"}
        self.source = self.root / "data/knowledge.jsonl"
        self.source.write_text(encode([self.original]), encoding="utf-8")

    def execute(self, **options):
        stack = FixtureStack(self.root, **options)
        client = FixtureClient(stack)
        protocol = {"protocol_sha256": "a" * 64,
                    "source_hashes": {"data/knowledge.jsonl": hashlib.sha256(self.source.read_bytes()).hexdigest()}}

        def verify_stack(_, metadata):
            self.assertEqual(stack.calls[-1], "prepare")
            self.assertEqual(metadata["image_id"], "fixture")
            stack.calls.append("verify_stack")

        def export(_, trace_id, directory, jaeger):
            self.assertEqual(jaeger, "http://127.0.0.1:17686")
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / ("trace-" + trace_id + ".json")
            document = {"data": [{"traceID": trace_id, "spans": [{"operationName": "search_knowledge"}]}]}
            path.write_text(json.dumps(document))
            return {"ok": True, "path": str(path), "document": document, "error": None}

        with patch.object(demo_update, "require_protocol", return_value=protocol), \
             patch.object(demo_update, "EvalStack", return_value=stack), \
             patch.object(demo_update, "verify_stack", side_effect=verify_stack), \
             patch.object(demo_update, "Client", return_value=client) as factory, \
             patch.object(demo_update, "verify_server_profile", return_value={"profile": "baseline"}), \
             patch.object(demo_update, "export_trace", side_effect=export), \
             redirect_stdout(io.StringIO()):
            directory, result = demo_update.run_demo(self.root)
        self.assertEqual(factory.call_args.kwargs["base_url"], "http://127.0.0.1:9100")
        self.assertEqual(factory.call_args.kwargs["settings"], {"TOKEN_ALICE": stack.private})
        return directory, result, stack, client

    def test_versions_in_copied_corpus_and_sql_evidence_leave_original_unchanged(self):
        original_bytes = self.source.read_bytes()
        directory, result, stack, client = self.execute()
        self.assertTrue(result["passed"], result)
        self.assertEqual(self.source.read_bytes(), original_bytes)
        self.assertEqual(result["llm_calls"], 0)
        self.assertEqual(result["protocol_sha256"], "a" * 64)
        self.assertEqual(result["source_corpus_sha256"], result["source_corpus_sha256_after"])
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(stack.calls.count("seed"), 3)
        self.assertLess(stack.calls.index("verify_stack"), next(i for i, call in enumerate(stack.calls) if isinstance(call, tuple)))
        for version, length in (("v1", 2), ("v2", 3)):
            docs = parse_documents((directory / ("corpus-" + version + ".jsonl")).read_text())
            self.assertEqual(len(docs), length)
            self.assertEqual(next(item for item in docs if item["document_id"] == "original"), self.original)
        rows = json.loads((directory / "v2-knowledge.json").read_text())["active_documents"]
        selected = [item for item in rows if item["document_id"] == result["document_id"]]
        self.assertEqual({(item["version"], item["status"]) for item in selected}, {(1, "obsolete"), (2, "current")})
        self.assertEqual(json.loads((directory / "v2-knowledge.json").read_text()),
                         json.loads((directory / "repeated-knowledge.json").read_text()))
        self.assertEqual(len(list((directory / "traces").glob("*.json"))), 3)
        for path in directory.rglob("*"):
            if path.is_file():
                self.assertNotIn(stack.private, path.read_text())
        self.assertTrue((directory / "README.md").exists())
        self.assertTrue((directory / "commands.json").exists())

    def test_stale_version_returned_by_search_fails_even_with_correct_sql(self):
        _, result, _, _ = self.execute(stale=True)
        self.assertFalse(result["passed"])
        failed = [item["name"] for item in result["checks"] if not item["passed"]]
        self.assertTrue(any("v2-same-question" in name for name in failed))
        self.assertTrue(any("v2-old-text" in name for name in failed))

    def test_repeated_seed_adding_fragments_is_not_idempotent(self):
        _, result, _, _ = self.execute(duplicate=True)
        self.assertFalse(result["passed"])
        self.assertTrue(any("число фрагментов" in item["name"] and not item["passed"] for item in result["checks"]))

    def test_source_mutation_fails_and_partial_failure_is_saved_without_secret(self):
        _, result, _, _ = self.execute(mutate_source=True)
        self.assertFalse(result["passed"])
        self.assertNotEqual(result["source_corpus_sha256"], result["source_corpus_sha256_after"])
        directory, result, stack, _ = self.execute(fail_seed=True)
        self.assertFalse(result["passed"])
        self.assertIn("[REDACTED]", result["error"]["message"])
        self.assertNotIn(stack.private, (directory / "result.json").read_text())
        self.assertTrue((directory / "README.md").exists())

    def test_missing_protocol_never_starts_stack(self):
        with patch.object(demo_update, "require_protocol", side_effect=demo_update.ClientError("missing")), \
             patch.object(demo_update, "EvalStack") as stack, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(demo_update.main([], root=self.root), 1)
        stack.assert_not_called()
        self.assertFalse((self.root / "reports").exists())


if __name__ == "__main__":
    unittest.main()
