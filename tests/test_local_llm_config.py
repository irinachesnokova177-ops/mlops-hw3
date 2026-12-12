"""Offline checks for local model pinning; no running server or key required."""
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit


SPEC = importlib.util.spec_from_file_location(
    "nimbus_local_llm_cli", Path(__file__).resolve().parents[1] / "tools/local_llm.py"
)
local = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(local)

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DIGEST = "1a" * 32
HARDWARE = {"system": "Darwin", "machine": "arm64", "os_version": "26.6.2",
            "memory_bytes": 25769803776, "chip": "Apple M5 Pro"}


class Response(io.BytesIO):
    def __init__(self, raw, *, status=200, headers=None):
        super().__init__(raw)
        self.status = status
        self.headers = headers or {"Content-Type": "application/json"}


class MetadataServer:
    def __init__(self):
        self.requests = []
        self.version = {"version": "0.40.22"}
        self.tags = {"models": [{"name": MODEL, "model": MODEL, "digest": DIGEST,
                                 "size": 2500000000}]}
        self.show = {
            "capabilities": ["completion", "tools"],
            "details": {"format": "gguf", "family": "qwen3", "parameter_size": "4.0B",
                        "quantization_level": "Q4_K_M", "parent_model": "/Users/PRIVATE/model"},
            "model_info": {"general.architecture": "qwen3", "qwen3.context_length": 262144,
                           "qwen3.block_count": 36, "tokenizer.ggml.tokens": ["PRIVATE_TEXT"]},
            "system": "DO_NOT_EXPORT_CUSTOM_SYSTEM_PROMPT",
            "template": "PRIVATE_TEMPLATE",
            "thinking": {"values": [False], "default": False},
        }

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        url = urlsplit(request.full_url)
        assert url.hostname == "127.0.0.1", "Unexpected destination"
        assert 0 < timeout <= local.REQUEST_TIMEOUT_SECONDS
        assert request.get_header("Authorization") is None
        if url.path == "/api/version":
            assert request.get_method() == "GET"
            body = self.version
        elif url.path == "/api/tags":
            assert request.get_method() == "GET"
            body = self.tags
        elif url.path == "/api/show":
            assert request.get_method() == "POST"
            assert json.loads(request.data) == {"model": MODEL, "verbose": False}
            body = self.show
        else:
            raise AssertionError("Generation, download and other endpoints are forbidden")
        return Response(json.dumps(body).encode())


class LocalModelProfile(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.server = MetadataServer()
        self.opener = Mock(open=self.server.open)
        self.patch_opener = patch.object(local, "build_opener", return_value=self.opener)
        self.patch_opener.start()
        self.patch_hardware = patch.object(local, "hardware_metadata", return_value=deepcopy(HARDWARE))
        self.patch_hardware.start()
        self.addCleanup(self.patch_hardware.stop)
        self.addCleanup(self.patch_opener.stop)
        self.addCleanup(self.temporary.cleanup)

    def configured(self):
        return local.configure(self.root, model=MODEL)

    def test_configure_pins_actual_model_and_saves_safe_readable_snapshot(self):
        with patch.dict(os.environ, {"LLM_API_KEY": "DO_NOT_EXPORT_API_SECRET"}):
            profile, snapshot = self.configured()
        active = self.root / "config/ollama.json"
        self.assertEqual(profile, json.loads(active.read_text()))
        self.assertEqual(profile, json.loads(snapshot.read_text()))
        self.assertEqual(profile["digest"], DIGEST)
        self.assertEqual(profile["server_version"], "0.40.22")
        self.assertEqual(profile["num_ctx"], 16384)
        self.assertEqual(profile["seed"], 42)
        self.assertEqual(profile["source"], "ollama_local")
        self.assertEqual(profile["hardware"], HARDWARE)
        self.assertEqual(profile["metadata"]["model_context_length"], 262144)
        self.assertRegex(profile["metadata"]["show_sha256"], r"^[0-9a-f]{64}$")
        for secret in ("PRIVATE", "DO_NOT_EXPORT", "/Users/"):
            self.assertNotIn(secret, active.read_text())
        self.assertEqual(active.stat().st_mode & 0o777, 0o644)
        self.assertEqual(len(self.server.requests), 4)
        self.assertEqual({urlsplit(req.full_url).path for req, _ in self.server.requests},
                         {"/api/version", "/api/tags", "/api/show"})
        handlers = local.build_opener.call_args.args
        self.assertEqual(handlers[0].proxies, {})
        self.assertIsInstance(handlers[1], local._NoRedirects)

    def test_check_is_read_only_and_accepts_only_same_digest_and_version(self):
        profile, snapshot = self.configured()
        original = (self.root / "config/ollama.json").read_bytes()
        before = set(self.root.rglob("*"))
        found, observed = local.check(self.root)
        self.assertEqual(found, profile)
        self.assertEqual(observed["digest"], DIGEST)
        self.assertEqual((self.root / "config/ollama.json").read_bytes(), original)
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_digest_or_server_drift_blocks_check_and_keeps_existing_profile(self):
        self.configured()
        original = (self.root / "config/ollama.json").read_bytes()
        self.server.tags["models"][0]["digest"] = "2b" * 32
        with self.assertRaisesRegex(local.ProfileError, "Digest"):
            local.check(self.root)
        self.server.tags["models"][0]["digest"] = DIGEST
        self.server.version["version"] = "0.40.23"
        with self.assertRaisesRegex(local.ProfileError, "Версия"):
            local.check(self.root)
        self.assertEqual((self.root / "config/ollama.json").read_bytes(), original)

    def test_missing_model_does_not_download_or_write_profile(self):
        self.server.tags["models"] = []
        with self.assertRaisesRegex(local.ProfileError, "ollama pull"):
            self.configured()
        self.assertFalse((self.root / "config").exists())
        self.assertFalse((self.root / "reports").exists())
        self.assertEqual(len(self.server.requests), 2)

    def test_short_digest_and_missing_required_capability_are_rejected(self):
        self.server.tags["models"][0]["digest"] = DIGEST[:12]
        with self.assertRaisesRegex(local.ProfileError, "полный SHA-256"):
            self.configured()
        self.server.tags["models"][0]["digest"] = "sha256:" + DIGEST
        for capabilities in (["completion"], ["tools"], [], [False]):
            with self.subTest(capabilities=capabilities):
                self.server.show["capabilities"] = capabilities
                with self.assertRaises(local.ProfileError):
                    self.configured()
        self.assertFalse((self.root / "config/ollama.json").exists())

    def test_remote_tag_or_remote_model_metadata_never_produces_local_profile(self):
        for model in ("qwen3:cloud", "qwen3:8b-cloud"):
            with self.subTest(model=model), self.assertRaises(local.ProfileError):
                local.configure(self.root, model=model)
        self.assertEqual(self.server.requests, [])
        self.server.tags["models"][0]["remote_host"] = "https://ollama.com"
        with self.assertRaisesRegex(local.ProfileError, "облако"):
            self.configured()
        self.server.tags["models"][0].pop("remote_host")
        self.server.show["remote_model"] = "qwen3:cloud"
        with self.assertRaisesRegex(local.ProfileError, "облако"):
            self.configured()
        self.assertFalse((self.root / "config/ollama.json").exists())

    def test_context_is_checked_against_policy_and_real_model_capacity(self):
        for context in (True, 0, 4095, 32769):
            with self.subTest(context=context), self.assertRaises(local.ProfileError):
                local.configure(self.root, model=MODEL, num_ctx=context)
        self.assertEqual(self.server.requests, [])
        self.server.show["model_info"]["qwen3.context_length"] = 8192
        with self.assertRaisesRegex(local.ProfileError, "максимальный контекст"):
            self.configured()

    def test_ambiguous_tags_and_invalid_sizes_are_rejected(self):
        self.server.tags["models"].append(deepcopy(self.server.tags["models"][0]))
        with self.assertRaisesRegex(local.ProfileError, "неоднозначный"):
            self.configured()
        self.server.tags["models"].pop()
        for size in (0, -1, True, "2500000000"):
            with self.subTest(size=size):
                self.server.tags["models"][0]["size"] = size
                with self.assertRaises(local.ProfileError):
                    self.configured()

    def test_network_failures_are_controlled_and_do_not_echo_response_or_secret(self):
        errors = [URLError("DO_NOT_EXPORT_API_SECRET"), socket.timeout("DO_NOT_EXPORT_API_SECRET"),
                  HTTPError(local.DEFAULT_HOST, 500, "DO_NOT_EXPORT_API_SECRET", {}, None)]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                self.opener.open = Mock(side_effect=error)
                stderr = io.StringIO()
                with patch("sys.stderr", stderr):
                    status = local.main(["configure", "--model", MODEL], root=self.root)
                self.assertEqual(status, 1)
                self.assertNotIn("DO_NOT_EXPORT", stderr.getvalue())
        self.assertFalse((self.root / "config/ollama.json").exists())

    def test_configuration_failure_preserves_existing_profile(self):
        self.configured()
        original = (self.root / "config/ollama.json").read_bytes()
        self.server.show["capabilities"] = ["completion"]
        with self.assertRaises(local.ProfileError):
            self.configured()
        self.assertEqual((self.root / "config/ollama.json").read_bytes(), original)

    def test_model_changed_during_inspection_is_not_pinned(self):
        self.configured()
        original = (self.root / "config/ollama.json").read_bytes()
        def finish_pull_during_show(request, timeout):
            response = self.server.open(request, timeout)
            if urlsplit(request.full_url).path == "/api/show":
                self.server.tags["models"][0]["digest"] = "ab" * 32
            return response
        self.opener.open = finish_pull_during_show
        with self.assertRaisesRegex(local.ProfileError, "изменилась во время проверки"):
            self.configured()
        self.assertEqual((self.root / "config/ollama.json").read_bytes(), original)

    def test_atomic_replace_failure_leaves_old_file_and_no_temporary_file(self):
        self.configured()
        active = self.root / "config/ollama.json"
        original = active.read_bytes()
        with patch.object(local.os, "replace", side_effect=OSError("simulated full disk")):
            with self.assertRaises(OSError):
                local._atomic_json(active, {"replacement": True})
        self.assertEqual(active.read_bytes(), original)
        self.assertFalse(list(active.parent.glob(".ollama-profile-*")))

    def test_profile_or_directory_symlink_is_not_followed_for_writing(self):
        outside = self.root / "outside"
        outside.mkdir()
        (self.root / "config").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(local.ProfileError, "символической ссылкой"):
            self.configured()
        self.assertEqual(list(outside.iterdir()), [])


class LocalModelTransportBounds(unittest.TestCase):
    def test_only_loopback_origins_are_accepted(self):
        self.assertEqual(local.normalize_host("http://localhost:11434/"), "http://localhost:11434")
        self.assertEqual(local.normalize_host("http://[::1]:11434"), "http://[::1]:11434")
        invalid = ["https://ollama.com", "http://192.168.1.1:11434", "http://example.test",
                   "http://user:secret@localhost:11434", "http://localhost:11434/api/chat",
                   "http://localhost:11434?key=secret", "http://localhost:11434/#fragment",
                   "http://localhost:99999", "file:///etc/passwd", "http://[invalid"]
        for host in invalid:
            with self.subTest(host=host), self.assertRaises(local.ProfileError):
                local.normalize_host(host)

    def test_redirects_are_rejected(self):
        with self.assertRaisesRegex(local.ProfileError, "перенаправлением"):
            local._NoRedirects().redirect_request(None, None, 302, "Found", {}, "https://ollama.com")

    def test_generation_endpoint_and_expired_deadline_do_not_open_network(self):
        with patch.object(local, "build_opener") as opener:
            with self.assertRaises(local.ProfileError):
                local.fetch_json(local.DEFAULT_HOST, "/api/chat", payload={"model": MODEL})
            with self.assertRaises(local.ProfileError):
                local.fetch_json(local.DEFAULT_HOST, "/api/tags", deadline=0)
            opener.assert_not_called()

    def test_oversized_wrong_content_type_or_invalid_json_is_rejected(self):
        responses = [
            Response(b"{}", headers={"Content-Type": "application/json", "Content-Length": str(local.MAX_RESPONSE_BYTES + 1)}),
            Response(b"x" * (local.MAX_RESPONSE_BYTES + 1)),
            Response(b"{}", headers={"Content-Type": "text/html"}),
            Response(b'{"version":"one","version":"two"}'),
            Response(b'{"number":NaN}'),
            Response(b'[]'),
            Response(b'{"error":"PRIVATE_BODY"}'),
        ]
        for index, response in enumerate(responses):
            with self.subTest(index=index), patch.object(local, "build_opener", return_value=Mock(open=Mock(return_value=response))):
                with self.assertRaises(local.ProfileError) as raised:
                    local.fetch_json(local.DEFAULT_HOST, "/api/version")
                self.assertNotIn("PRIVATE_BODY", str(raised.exception))

    def test_mac_hardware_snapshot_has_capacity_and_no_machine_identity(self):
        results = [Mock(stdout="25769803776\n"), Mock(stdout="Apple M5 Pro\n")]
        with patch.object(local.platform, "system", return_value="Darwin"), \
             patch.object(local.platform, "machine", return_value="arm64"), \
             patch.object(local.platform, "mac_ver", return_value=("26.6.2", (), "")), \
             patch.object(local.subprocess, "run", side_effect=results) as run:
            self.assertEqual(local.hardware_metadata(), HARDWARE)
        self.assertEqual([call.args[0] for call in run.call_args_list],
                         [["/usr/sbin/sysctl", "-n", "hw.memsize"],
                          ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]])


if __name__ == "__main__":
    unittest.main()
