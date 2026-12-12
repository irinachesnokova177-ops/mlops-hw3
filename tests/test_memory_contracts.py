"""Pure memory tests run on the Mac without third-party packages or model calls."""
import unittest
from uuid import uuid4

from app import memory_core as core


class MemoryContracts(unittest.TestCase):
    def setUp(self):
        self.owner = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        self.row = {"memory_id": str(uuid4()), "memory_key": "client_os", "value": "Linux",
                    "version": 2, "vector_version": 2, "deleted": False,
                    "user_id": "alice", "tenant_id": "aurora", "score": .82,
                    "model_fingerprint": "current", "created_at": "2026-12-12", "updated_at": "2026-12-12"}

    def test_keys_values_and_versions_are_bounded(self):
        self.assertEqual(core.key("client_os"), "client_os")
        self.assertEqual(core.text(" Linux "), "Linux")
        for value in ("", "a/b", "../x", "ключ", "x" * 81):
            with self.subTest(key=value), self.assertRaises(ValueError):
                core.key(value)
        for value in ("", "  ", "x" * 501, "a\x00b", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                core.text(value)
        for value in (-1, True, "1", 1.5, 2147483647):
            with self.subTest(version=value), self.assertRaises(ValueError):
                core.expected_version(value)

    def test_old_deleted_foreign_and_wrong_model_vectors_are_rejected(self):
        self.assertTrue(core.valid_match(self.row, self.owner, "current"))
        changes = ({"vector_version": 1}, {"deleted": True}, {"user_id": "anton"},
                   {"tenant_id": "borealis"}, {"model_fingerprint": "old"}, {"value": None},
                   {"score": float("nan")}, {"score": float("inf")}, {"version": True})
        for change in changes:
            with self.subTest(change=change):
                row = {**self.row, **change}
                self.assertFalse(core.valid_match(row, self.owner, "current"))
                self.assertEqual(core.context_memories([row], self.owner, "current"), [])

    def test_operator_does_not_gain_access_to_other_users_memory(self):
        operator = {"user_id": "olga", "tenant_id": "aurora", "role": "operator"}
        self.assertEqual(core.context_memories([self.row], operator, "current"), [])

    def test_public_tombstones_never_contain_old_value_or_owner(self):
        result = core.record({**self.row, "deleted": True, "value": "old private value"})
        self.assertIsNone(result["value"])
        self.assertNotIn("user_id", result)
        self.assertNotIn("tenant_id", result)
        self.assertEqual(result["memory_id"], self.row["memory_id"])

    def test_context_uses_source_value_and_preserves_version(self):
        row = {**self.row, "vector_text": "injected stale text"}
        result = core.context_memories([row], self.owner, "current")[0]
        self.assertEqual(result["value"], "Linux")
        self.assertEqual(result["version"], 2)
        self.assertNotIn("vector_text", result)
        self.assertNotIn("user_id", result)
        self.assertGreater(core.config()["context_max_bytes"], 0)
