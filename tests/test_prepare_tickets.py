"""Private-key preparation never executes .env or publishes its values."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import prepare_tickets as prepare


class PrepareTicketKey(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / ".env"
        self.original = 'POSTGRES_PASSWORD=keep-this-password\nTOKEN_ALICE="literal-$(not-executed)"'
        self.path.write_text(self.original)

    def run_prepare(self, environ=None):
        output = io.StringIO()
        with redirect_stdout(output):
            result = prepare.prepare(self.root, {} if environ is None else environ)
        return result, output.getvalue()

    def test_generates_once_preserves_settings_and_never_prints_secret(self):
        changed, output = self.run_prepare()
        self.assertTrue(changed)
        first = self.path.read_text()
        self.assertTrue(first.startswith(self.original + "\n"))
        value = prepare.existing_key(first)
        prepare.validate(value)
        self.assertNotIn(value, output)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertFalse(self.run_prepare()[0])
        self.assertEqual(self.path.read_text(), first)

    def test_external_key_is_used_without_writing_it(self):
        changed, output = self.run_prepare({prepare.NAME: "k" * 43})
        self.assertFalse(changed)
        self.assertNotIn("k" * 43, output)
        self.assertEqual(self.path.read_text(), self.original)

    def test_invalid_and_duplicate_values_leave_file_unchanged(self):
        for extra in ("TICKET_API_KEY=short\n", "TICKET_API_KEY=" + "a" * 43 + "\nTICKET_API_KEY=" + "b" * 43 + "\n"):
            self.path.write_text(self.original + "\n" + extra)
            previous = self.path.read_bytes()
            with self.assertRaises(ValueError):
                self.run_prepare()
            self.assertEqual(self.path.read_bytes(), previous)

    def test_write_failure_preserves_original_and_removes_temporary(self):
        with patch.object(prepare.os, "replace", side_effect=OSError("controlled failure")):
            with self.assertRaises(OSError):
                self.run_prepare()
        self.assertEqual(self.path.read_text(), self.original)
        self.assertEqual(list(self.root.glob(".env-ticket-key-*")), [])


if __name__ == "__main__":
    unittest.main()
