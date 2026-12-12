"""Memory client tests: HTTP methods, optimistic versions and explicit commands."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = str(ROOT / "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
import chat
import memory


def record(value="инструкции для Linux", version=1, deleted=False):
    return {"memory_id": "11111111-1111-4111-8111-111111111111", "memory_key": "client_os",
            "value": value, "version": version, "deleted": deleted}


class MemoryCli(unittest.TestCase):
    def test_request_preserves_put_and_delete_json_body(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            root = Path(directory)
            (root / ".env").write_text("TOKEN_ALICE=memory-cli-secret\n")
            client = chat.Client(root, "alice")
            for method in ("PUT", "DELETE"):
                response = io.BytesIO(b'{"result":{}}')
                with patch.object(client.opener, "open", return_value=response) as opened:
                    client.json_request("/memories/client_os", {"expected_version": 7}, method=method)
                request = opened.call_args.args[0]
                self.assertEqual(request.get_method(), method)
                self.assertEqual(json.loads(request.data), {"expected_version": 7})
                self.assertEqual(request.get_header("Authorization"), "Bearer memory-cli-secret")
                self.assertTrue(response.closed)

    def test_save_creates_once_and_equal_existing_fact_is_not_rewritten(self):
        client = Mock()
        client.json_request.side_effect = [chat.ClientError("Не найден", status=404), {"result": record()}]
        result = memory.mutate(client, "save", "client_os", "инструкции для Linux")
        self.assertEqual(result["action"], "save")
        self.assertEqual(client.json_request.call_args.args[1], {"expected_version": 0, "value": "инструкции для Linux"})
        self.assertEqual(client.json_request.call_args.kwargs["method"], "PUT")
        client.reset_mock()
        client.json_request.side_effect = [{"result": record()}]
        self.assertEqual(memory.mutate(client, "save", "client_os", "инструкции для Linux")["action"], "unchanged")
        client.json_request.assert_called_once_with("/memories/client_os")

    def test_update_uses_read_version_and_never_retries_conflicting_write(self):
        client = Mock()
        client.json_request.side_effect = [{"result": record(version=7)}, chat.ClientError("Conflict", status=409)]
        with self.assertRaises(chat.ClientError) as raised:
            memory.mutate(client, "update", "client_os", "инструкции для macOS")
        self.assertEqual(raised.exception.code, "version_conflict")
        self.assertEqual(client.json_request.call_count, 2)
        self.assertEqual(client.json_request.call_args.args[1]["expected_version"], 7)

    def test_save_does_not_silently_replace_a_different_active_fact(self):
        client = Mock()
        client.json_request.return_value = {"result": record()}
        with self.assertRaises(chat.ClientError) as raised:
            memory.mutate(client, "save", "client_os", "инструкции для macOS")
        self.assertEqual(raised.exception.code, "exists")
        client.json_request.assert_called_once()

    def test_deleted_fact_can_be_explicitly_saved_again_at_known_version(self):
        client = Mock()
        client.json_request.side_effect = [{"result": record(None, 3, True)}, {"result": record("macOS", 4)}]
        result = memory.mutate(client, "save", "client_os", "macOS")
        self.assertEqual(result["record"]["version"], 4)
        self.assertEqual(client.json_request.call_args.args[1]["expected_version"], 3)
        client.json_request.side_effect = [{"result": record(None, 3, True)}]
        with self.assertRaises(chat.ClientError):
            memory.mutate(client, "update", "client_os", "macOS")

    def test_delete_uses_version_and_repeated_delete_is_noop(self):
        client = Mock()
        client.json_request.side_effect = [{"result": record(version=5)}, {"result": record(None, 6, True)}]
        result = memory.mutate(client, "delete", "client_os")
        self.assertEqual(result["record"]["value"], None)
        self.assertEqual(client.json_request.call_args.args[1], {"expected_version": 5})
        self.assertEqual(client.json_request.call_args.kwargs["method"], "DELETE")
        client.reset_mock()
        client.json_request.side_effect = [{"result": record(None, 6, True)}]
        self.assertEqual(memory.mutate(client, "delete", "client_os")["action"], "already_deleted")
        client.json_request.assert_called_once()

    def test_invalid_keys_and_values_are_rejected_before_network(self):
        client = Mock()
        for key in ("../other", "client_os?tenant=other", "ключ", "", "x" * 81):
            with self.subTest(key=key), self.assertRaises(chat.ClientError):
                memory.mutate(client, "save", key, "Linux")
        for value in ("", " ", "bad\x00value", "x" * 501):
            with self.subTest(value=value), self.assertRaises(chat.ClientError):
                memory.mutate(client, "save", "client_os", value)
        client.json_request.assert_not_called()

    def test_chat_memory_commands_use_explicit_api_without_model_calls(self):
        client = Mock()
        client.safe.side_effect = str
        client.json_request.side_effect = [chat.ClientError("missing", status=404), {"result": record()}]
        with redirect_stdout(io.StringIO()):
            memory.chat_command(client, "/remember client_os инструкции для Linux")
        client.ask.assert_not_called()
        self.assertEqual(client.json_request.call_args.args[0], "/memories/client_os")
        client.json_request.side_effect = [{"result": {"memories": [record()]}}]
        with redirect_stdout(io.StringIO()):
            memory.chat_command(client, "/memory Предпочтения об ОС")
        self.assertEqual(client.json_request.call_args.args[0], "/memories/search")
        self.assertEqual(client.json_request.call_args.args[1]["query"], "Предпочтения об ОС")

    def test_malformed_version_or_tombstone_is_not_used_for_write(self):
        client = Mock()
        for item in (record(version=True), record(version=0), record("старый текст", 2, True)):
            client.reset_mock()
            client.json_request.return_value = {"result": item}
            with self.assertRaises(chat.ClientError):
                memory.mutate(client, "update", "client_os", "macOS")
            client.json_request.assert_called_once()

    def test_user_argument_works_before_or_after_subcommand(self):
        for arguments in (["--user", "boris", "list"], ["list", "--user", "boris"]):
            with self.subTest(arguments=arguments), patch.object(memory, "Client") as cls, redirect_stdout(io.StringIO()):
                cls.return_value.json_request.return_value = {"result": {"memories": []}}
                self.assertEqual(memory.main(arguments, root=ROOT), 0)
                cls.assert_called_once_with(ROOT, "boris")


if __name__ == "__main__":
    unittest.main()
