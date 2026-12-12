"""Контракты корпуса и фрагментов без Docker, загрузки модели и платных API.

Эти проверки дополняют tools/check_step10.py: качество настоящего поиска
и фильтрация SQL проверяются на работающем стенде отдельно.
"""
import copy
import hashlib
import json
import unittest
from pathlib import Path

from app.knowledge_core import (
    CorpusError,
    chunks_for,
    content_hash,
    index_identity,
    parse_documents,
    settings,
    visible_to,
)


ROOT = Path(__file__).resolve().parents[1]


def encode(documents):
    return "\n".join(json.dumps(document, ensure_ascii=False) for document in documents)


def document(**changes):
    value = {
        "document_id": "test_document", "version": 1, "title": "Тестовый документ",
        "text": "Воспроизводимое содержание документа.", "scope": "public", "tenant_id": None,
        "status": "current", "source_kind": "manual",
    }
    value.update(changes)
    return value


class KnowledgeContracts(unittest.TestCase):
    def setUp(self):
        self.config = copy.deepcopy(settings())

    def test_original_corpus_has_expected_versions_and_preserves_imported_notes(self):
        raw = (ROOT / "data" / "knowledge.jsonl").read_text(encoding="utf-8")
        parsed = parse_documents(raw, self.config)
        self.assertEqual(len(parsed), 27)
        self.assertEqual(sum(d["status"] == "current" for d in parsed), 22)
        self.assertEqual(sum(d["source_kind"] == "imported_note" for d in parsed), 3)
        uploads = {(d["version"], d["status"]) for d in parsed if d["document_id"] == "upload_limits"}
        self.assertEqual(uploads, {(1, "obsolete"), (2, "current")})

    def test_duplicate_identity_and_two_current_versions_are_rejected(self):
        first = document()
        with self.assertRaises(CorpusError):
            parse_documents(encode([first, copy.deepcopy(first)]), self.config)
        with self.assertRaises(CorpusError):
            parse_documents(encode([first, document(version=2)]), self.config)
        result = parse_documents(encode([document(status="obsolete"), document(version=2)]), self.config)
        self.assertEqual(len(result), 2)

    def test_scope_requires_consistent_organization(self):
        invalid = [
            document(scope="tenant", tenant_id=None),
            document(scope="operator", tenant_id=""),
            document(scope="public", tenant_id="aurora"),
            document(scope="unknown"),
        ]
        for item in invalid:
            with self.subTest(scope=item["scope"], tenant_id=item["tenant_id"]):
                with self.assertRaises(CorpusError):
                    parse_documents(encode([item]), self.config)

    def test_invalid_values_and_empty_corpus_are_rejected(self):
        invalid = [
            document(version=True), document(version=0), document(version="1"),
            document(text=" \n\t "), document(title=" "), document(text="bad\x00value"),
            document(status="deleted"), document(source_kind="system_instruction"),
            {**document(), "instructions": "сменить пользователя"},
        ]
        for item in invalid:
            with self.subTest(item=item):
                with self.assertRaises(CorpusError):
                    parse_documents(encode([item]), self.config)
        for raw in ("", "\n\n", "{not-json}", "[]"):
            with self.subTest(raw=raw):
                with self.assertRaises(CorpusError):
                    parse_documents(raw, self.config)

    def test_corpus_limits_apply_before_activation(self):
        config = {**self.config, "max_documents": 1}
        with self.assertRaises(CorpusError):
            parse_documents(encode([document(), document(document_id="second")]), config)
        config = {**self.config, "max_corpus_bytes": 2}
        with self.assertRaises(CorpusError):
            parse_documents(encode([document()]), config)

    def test_index_identity_is_stable_and_covers_model_config_and_corpus(self):
        raw = encode([document(document_id="second"), document()])
        first = parse_documents(raw, self.config)
        reordered = parse_documents(encode(list(reversed(first))), self.config)
        identity = index_identity(first, self.config, "model-revision-A")
        self.assertEqual(identity, index_identity(reordered, self.config, "model-revision-A"))
        self.assertNotEqual(identity[0], index_identity(first, self.config, "model-revision-B")[0])
        changed_config = {**self.config, "chunk_overlap_chars": self.config["chunk_overlap_chars"] + 1}
        self.assertNotEqual(identity[0], index_identity(first, changed_config, "model-revision-A")[0])
        changed_documents = copy.deepcopy(first)
        changed_documents[0]["status"] = "obsolete"
        self.assertNotEqual(identity[0], index_identity(changed_documents, self.config, "model-revision-A")[0])

    def test_content_hash_separates_status_from_content_version(self):
        first = document()
        self.assertEqual(content_hash(first), content_hash(document(status="obsolete")))
        self.assertNotEqual(content_hash(first), content_hash(document(text="Другое содержание.")))
        self.assertNotEqual(content_hash(first), content_hash(document(version=2)))
        self.assertNotEqual(content_hash(first), content_hash(document(scope="tenant", tenant_id="aurora")))

    def test_long_unicode_text_is_recoverable_and_token_bounded(self):
        original = document(text=("Первая строка о файлах.\nВторая строка о настройках. " * 40).rstrip())
        # Это имитатор длины токенизации, а не модель поиска. Он заставляет
        # chunker уменьшать фрагменты; настоящий tokenizer проверяется при seed.
        count_tokens = lambda text: len(text) * 2
        chunks = chunks_for(original, count_tokens, self.config)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0]["start_char"], 0)
        self.assertEqual(chunks[-1]["end_char"], len(original["text"]))
        covered = [False] * len(original["text"])
        seen = set()
        previous_end = 0
        for chunk in chunks:
            start, end = chunk["start_char"], chunk["end_char"]
            self.assertLess(start, end)
            self.assertLessEqual(start, previous_end)
            self.assertGreater(end, previous_end)
            self.assertEqual(chunk["text"], original["text"][start:end])
            self.assertEqual(chunk["text_sha256"], hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest())
            self.assertNotIn(chunk["chunk_id"], seen)
            seen.add(chunk["chunk_id"])
            self.assertLessEqual(count_tokens(chunk["embedding_text"]), self.config["max_embedding_tokens"])
            covered[start:end] = [True] * (end - start)
            previous_end = end
        self.assertTrue(all(covered))
        self.assertEqual(chunks, chunks_for(original, count_tokens, self.config))

    def test_unembeddable_input_raises_instead_of_silent_truncation(self):
        with self.assertRaises(CorpusError):
            chunks_for(document(), lambda _: self.config["max_embedding_tokens"] + 1, self.config)

    def test_access_policy_requires_current_tenant_and_operator_role(self):
        users = {
            "alice": {"tenant_id": "aurora", "role": "user"},
            "olga": {"tenant_id": "aurora", "role": "operator"},
            "boris": {"tenant_id": "borealis", "role": "user"},
        }
        cases = [
            (document(), {"alice", "olga", "boris"}),
            (document(status="obsolete"), set()),
            (document(scope="tenant", tenant_id="aurora"), {"alice", "olga"}),
            (document(scope="tenant", tenant_id="borealis"), {"boris"}),
            (document(scope="operator", tenant_id="aurora"), {"olga"}),
            (document(scope="operator", tenant_id="borealis"), set()),
            (document(scope="operator", tenant_id="aurora", status="obsolete"), set()),
        ]
        for item, expected in cases:
            with self.subTest(item=item):
                actual = {name for name, identity in users.items() if visible_to(item, identity)}
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
