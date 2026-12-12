"""Pure contracts for reviewable ticket content and an owner-bound confirmation."""
import copy
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from app import ticket_core as core


class TicketContracts(unittest.TestCase):
    def setUp(self):
        self.identity = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        self.key = "fixture-ticket-signing-key-0123456789"
        self.proposal = {"proposal_id": str(uuid4()), "version": 1, "service_id": "upload",
                         "subject": "  Медленная загрузка  ", "description": "Нужна помощь с загрузкой.", "priority": "P2"}
        self.body = core.write_payload(self.proposal)

    def test_content_is_normalized_and_confirmation_has_exact_scope(self):
        self.assertEqual(self.body["subject"], "Медленная загрузка")
        self.assertEqual(self.body["idempotency_key"], "proposal:" + self.proposal["proposal_id"])
        signature = core.confirmation_signature(self.identity, self.body, self.key)
        self.assertTrue(core.verify_confirmation(self.identity, self.body, signature, self.key))
        for changed in ({"user_id": "anton", "tenant_id": "aurora"},
                        {"user_id": "alice", "tenant_id": "borealis"}):
            self.assertFalse(core.verify_confirmation(changed, self.body, signature, self.key))
        for field, value in (("subject", "Другое обращение"), ("description", "Другой текст"),
                             ("service_id", "search"), ("priority", "P1"), ("proposal_version", 2)):
            with self.subTest(field=field):
                body = {**self.body, field: value}
                self.assertFalse(core.verify_confirmation(self.identity, body, signature, self.key))
        changed = {**self.body, "proposal_id": str(uuid4())}
        changed["idempotency_key"] = core.idempotency_key(changed["proposal_id"])
        self.assertFalse(core.verify_confirmation(self.identity, changed, signature, self.key))

    def test_hashes_are_stable_but_separate_content_from_proposal_identity(self):
        same = dict(reversed(list(self.body.items())))
        self.assertEqual(core.request_hash(self.identity, self.body), core.request_hash(self.identity, same))
        changed = {**self.proposal, "proposal_id": str(uuid4()), "version": 2}
        self.assertEqual(core.content_hash(self.proposal), core.content_hash(changed))
        self.assertNotEqual(core.request_hash(self.identity, self.body),
                            core.request_hash(self.identity, core.write_payload(changed)))

    def test_malformed_or_cross_scope_write_fields_are_rejected(self):
        for field, value in (("tenant_id", "foreign"), ("user_id", "foreign"),
                             ("url", "https://example.invalid"), ("confirmation", "yes")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                core.normalize_write({**self.body, field: value})
        for field, value in (("proposal_id", "bad"), ("proposal_version", True), ("proposal_version", 0),
                             ("proposal_version", "1"), ("idempotency_key", "arbitrary"),
                             ("service_id", "shell"), ("priority", "P0"), ("subject", " "),
                             ("subject", "x" * 301), ("description", "a\x00b"), ("description", "x" * 3001)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                core.normalize_write({**self.body, field: value})

    def test_no_import_time_key_and_invalid_signatures_never_verify(self):
        for signature in (None, "", "yes", "a" * 63, "A" * 64, "0" * 64):
            self.assertFalse(core.verify_confirmation(self.identity, self.body, signature, self.key))
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            core.confirmation_signature(self.identity, self.body)
        with patch.dict(os.environ, {"TICKET_API_KEY": self.key}, clear=True):
            self.assertEqual(core.confirmation_signature(self.identity, self.body),
                             core.confirmation_signature(self.identity, self.body, self.key))
        with self.assertRaises(RuntimeError):
            core.confirmation_signature(self.identity, self.body, "short")


if __name__ == "__main__":
    unittest.main()
