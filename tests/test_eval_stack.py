"""Offline isolation contracts for the separate evaluation Docker controller."""
from contextlib import redirect_stdout, redirect_stderr
import io
import copy
import json
import os
from pathlib import Path
import sys
import re
import tempfile
import unittest
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import eval_stack


class EvalStackContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def values(self):
        return {**{name: "fixture-" + name.lower() + "-" + "a" * 40 for name in eval_stack.SECRET_KEYS},
                "NIMBUS_EVAL_IMAGE": "nimbus-hw3-eval:" + "b" * 64,
                "NIMBUS_MODEL_VOLUME": "normal-project-modeldata",
                "NIMBUS_DB_NAME": "hw3_eval_case_123", "NIMBUS_AGENT_CONFIG": "baseline"}

    def test_database_guard_and_lock_stop_before_subprocess(self):
        stack = eval_stack.EvalStack(self.root)
        with patch.object(eval_stack.subprocess, "run") as run:
            with self.assertRaises(eval_stack.StackError):
                stack.prepare()
            with stack:
                for value in ("nimbus", "postgres; DROP DATABASE nimbus", "other_project", "hw3_eval_../normal"):
                    with self.subTest(value=value), self.assertRaises(eval_stack.StackError):
                        stack._sql("SELECT 1;", value)
            run.assert_not_called()

    def test_second_runner_cannot_switch_database_during_active_run(self):
        with eval_stack.EvalStack(self.root):
            with self.assertRaises(eval_stack.StackError):
                with eval_stack.EvalStack(self.root):
                    self.fail("second process lock accepted")
        with eval_stack.EvalStack(self.root) as stack:
            self.assertIsNotNone(stack._lock)

    def test_eval_env_is_private_and_preserves_separate_normal_secrets(self):
        normal = self.root / ".env"
        normal.write_text("POSTGRES_PASSWORD=normal-project-secret\n")
        with eval_stack.EvalStack(self.root) as stack:
            stack.values = self.values()
            stack._save_env()
            first = stack.env_path.read_bytes()
            self.assertEqual(stack.env_path.stat().st_mode & 0o777, 0o600)
            with patch.object(stack, "_command") as command:
                stack.values = {}
                stack._load_or_create_secrets()
                command.assert_not_called()
            self.assertEqual(stack.values, self.values())
            self.assertEqual(stack.env_path.read_bytes(), first)
            self.assertEqual(normal.read_text(), "POSTGRES_PASSWORD=normal-project-secret\n")

    def test_missing_secret_file_with_existing_eval_volume_is_not_recreated(self):
        with eval_stack.EvalStack(self.root) as stack, patch.object(stack, "_command", return_value="existing_evaldbdata\n"):
            with self.assertRaises(eval_stack.StackError):
                stack._load_or_create_secrets()
            self.assertFalse(stack.env_path.exists())

    def test_compose_uses_explicit_project_and_clears_exported_normal_values(self):
        with eval_stack.EvalStack(self.root) as stack, patch.object(stack, "_command", return_value="") as command, \
             patch.dict(os.environ, {"TOKEN_ALICE": "normal-secret", "POSTGRES_PASSWORD": "normal-pass", "NIMBUS_AGENT_CONFIG": "candidate"}):
            stack._compose(["ps"])
            args = command.call_args.args[0]
            self.assertEqual(args[:4], ["docker", "compose", "--project-name", stack.project])
            self.assertIn(str(self.root / "compose.eval.yaml"), args)
            self.assertIn(str(self.root / "config/eval.env"), args)
            environment = command.call_args.kwargs["environment"]
            self.assertTrue(eval_stack.ENV_KEYS.isdisjoint(environment))

    def test_new_attempts_clone_distinct_databases_without_deleting_previous_data(self):
        with eval_stack.EvalStack(self.root) as stack:
            stack._prepared = True
            stack.template = "hw3_eval_tpl_123"
            stack.manifest = {"template_fingerprint": "a" * 64}
            observations = []
            with patch.object(stack, "_stop_runtime", side_effect=lambda: observations.append("stop")), \
                 patch.object(stack, "_assert_owned", return_value={}), \
                 patch.object(stack, "_sql", side_effect=lambda sql, *a, **k: observations.append(sql) or ""), \
                 patch.object(stack, "_write_metadata") as metadata, \
                 patch.object(stack, "_activate") as activate:
                first = stack.new_case("baseline", "scenario attempt 1")
                second = stack.new_case("candidate", "scenario attempt 2")
            self.assertNotEqual(first, second)
            self.assertTrue(first.startswith("hw3_eval_case_"))
            self.assertEqual(observations[0], "stop")
            statements = [text for text in observations if text.startswith("CREATE")]
            self.assertEqual(len(statements), 2)
            self.assertTrue(all('TEMPLATE "hw3_eval_tpl_123"' in sql for sql in statements))
            self.assertFalse(any(word in " ".join(observations) for word in ("DROP", "TRUNCATE", "DELETE")))
            self.assertEqual(activate.call_args.args, (second, "candidate"))
            self.assertEqual(metadata.call_args.args[1]["role"], "case")

    def test_foreign_database_marker_cannot_be_activated(self):
        with eval_stack.EvalStack(self.root) as stack:
            with patch.object(stack, "_metadata", return_value={"project": "somebody-else", "role": "case"}), \
                 patch.object(stack, "_compose") as compose:
                with self.assertRaises(eval_stack.StackError):
                    stack._activate("hw3_eval_case_other", "baseline")
                compose.assert_not_called()

    def test_invalid_stale_vector_or_arbitrary_app_command_never_reaches_db(self):
        with eval_stack.EvalStack(self.root) as stack, patch.object(stack, "_require_case"), \
             patch.object(stack, "_sql") as sql, patch.object(stack, "_compose") as compose:
            with self.assertRaises(eval_stack.StackError):
                stack.restore_memory_vector({"memory_id": "bad"})
            for module, args in (("os", ["write"]), ("app.memory", ["rebuild", ";drop"]), ("app.knowledge", ["delete"])):
                with self.subTest(module=module), self.assertRaises(eval_stack.StackError):
                    stack.run_app(module, args)
            sql.assert_not_called()
            compose.assert_not_called()

    def test_state_contains_proof_fields_without_write_grants_or_full_vectors(self):
        fixture = {key: [] for key in ("dialogs", "messages", "requests", "memories", "memory_owners", "memory_vectors",
                    "proposals", "ticket_operations", "domain_state", "fault_counters", "indexes", "active_indexes")}
        with eval_stack.EvalStack(self.root) as stack, patch.object(stack, "_assert_owned", return_value={}), \
             patch.object(stack, "_json_sql", return_value=fixture) as query:
            stack.database = "hw3_eval_case_123"
            result = stack.state()
            sql = query.call_args.args[0]
            self.assertIn("agent_requests", sql)
            self.assertIn("source_deleted", sql)
            self.assertIn("domain_ticket_operations", sql)
            self.assertNotIn("lease_token", sql)
            self.assertNotIn("X-Nimbus-Confirmation", sql)
            self.assertIn("md5(v.embedding::text)", sql)
            self.assertEqual(result["counts"]["tickets"], 0)

    def test_client_settings_keep_secret_values_out_of_public_manifest(self):
        with eval_stack.EvalStack(self.root) as stack, patch.object(stack, "_require_case"):
            stack.values = self.values()
            stack.manifest = {"project": stack.project}
            settings = stack.client_settings()
            self.assertEqual(settings["base_url"], "http://127.0.0.1:9100")
            self.assertEqual(set(settings["values"]), eval_stack.SECRET_KEYS)
            raw = json.dumps(stack.manifest)
            self.assertTrue(all(value not in raw for value in settings["values"].values()))
            self.assertEqual(stack.safe({"value": settings["values"]["TOKEN_ALICE"]}), {"value": "[СКРЫТО]"})

    def test_shutdown_without_resources_is_noop_and_missing_env_with_resources_refuses(self):
        with eval_stack.EvalStack(self.root) as stack, patch.object(stack, "_command", return_value="") as command, \
             patch.object(stack, "_compose") as compose:
            result = stack.shutdown()
            self.assertEqual(result["status"], "absent")
            self.assertFalse(stack.env_path.exists())
            compose.assert_not_called()
            self.assertEqual(command.call_count, 2)
        with eval_stack.EvalStack(self.root) as stack, patch.object(stack, "_command", side_effect=["container-id\n", "eval-db\n"]), \
             patch.object(stack, "_compose") as compose:
            with self.assertRaises(eval_stack.StackError):
                stack.shutdown(delete_data=True)
            self.assertFalse(stack.env_path.exists())
            compose.assert_not_called()

    def test_shutdown_preserves_data_unless_explicitly_requested_and_never_prepares(self):
        with eval_stack.EvalStack(self.root) as stack:
            stack.values = self.values()
            stack._save_env()
            old = stack.env_path.read_bytes()
            with patch.object(stack, "_command", return_value="owned-resource\n"), \
                 patch.object(stack, "_compose", return_value="") as compose, patch.object(stack, "prepare") as prepare:
                down = stack.shutdown()
                self.assertEqual(compose.call_args.args[0], ["down"])
                self.assertFalse(down["data_deleted"])
                cleaned = stack.shutdown(delete_data=True)
                self.assertEqual(compose.call_args.args[0], ["down", "--volumes"])
                self.assertTrue(cleaned["data_deleted"])
                self.assertFalse(cleaned["external_model_volume_deleted"])
                prepare.assert_not_called()
            self.assertEqual(stack.env_path.read_bytes(), old)

    def test_clean_cli_requires_explicit_delete_flag_before_accessing_docker(self):
        with patch.object(eval_stack, "EvalStack") as stack, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                eval_stack.main(["clean"], root=self.root)
            self.assertEqual(error.exception.code, 2)
            stack.assert_not_called()

    def test_interrupted_template_resumes_and_later_cases_clone_clean_initial_state(self):
        for name, content in {"compose.eval.yaml": "services: {}", "config/ollama.json": json.dumps({"model": "qwen3:fixture"}),
                              "data/service_state.json": "{}", "data/knowledge.jsonl": "{}",
                              "app/model_config.json": "{}", "app/search_config.json": "{}"}.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        backend = {"databases": {}, "interrupt_seed": True, "commands": []}
        outer = self
        class Stack(eval_stack.EvalStack):
            def _normal_runtime(self):
                return "sha256:" + "b" * 64, "nimbus-hw3-eval:" + "b" * 64, "normal-models"
            def _command(self, args, **kwargs):
                if args == ["sysctl", "-n", "hw.memsize"]:
                    return "25769803776\n"
                if args == ["sysctl", "-n", "machdep.cpu.brand_string"]:
                    return "Apple test CPU\n"
                outer.assertEqual(args[:3], ["docker", "volume", "ls"])
                return ""
            def _compose(self, args, **kwargs):
                backend["commands"].append(list(args))
                if args[-3:] == ["-m", "app.knowledge", "seed"] and backend["interrupt_seed"]:
                    backend["interrupt_seed"] = False
                    raise eval_stack.StackError("Controlled first seed interruption")
                return ""
            def _sql(self, statement, database="postgres", **kwargs):
                if statement.startswith("SELECT count(*) FROM pg_database"):
                    target = statement.split("'")[1]
                    return "1" if target in backend["databases"] else "0"
                if statement.startswith("CREATE DATABASE"):
                    names = re.findall(r'"([a-z0-9_]+)"', statement)
                    backend["databases"][names[0]] = copy.deepcopy(backend["databases"][names[1]]) if len(names) == 2 else {
                        "counts": {"dialogs": 0, "requests": 0, "memories": 0, "proposals": 0, "writes": 0}}
                    return ""
                raise AssertionError("Unexpected SQL " + statement)
            def _write_metadata(self, database, value):
                backend["databases"][database]["metadata"] = copy.deepcopy(value)
            def _json_sql(self, statement, database=None):
                row = backend["databases"][database or self.database]
                if statement.startswith("SELECT body FROM eval_metadata"):
                    return copy.deepcopy(row["metadata"])
                if "count(*) FROM agent_dialogs" in statement:
                    return dict(row["counts"])
                if "kb_active_index" in statement:
                    return [{"index_id": "same-precomputed-index"}]
                raise AssertionError("Unexpected JSON SQL " + statement)
        with redirect_stdout(io.StringIO()), Stack(self.root) as first:
            with self.assertRaises(eval_stack.StackError):
                first.prepare()
            template = first.template
            self.assertEqual(backend["databases"][template]["metadata"]["role"], "preparing")
        with patch.object(eval_stack.platform, "system", return_value="Darwin"), redirect_stdout(io.StringIO()), Stack(self.root) as second:
            manifest = second.prepare()
            self.assertEqual(manifest["hardware"]["memory_bytes"], 25769803776)
            self.assertEqual(manifest["hardware"]["cpu"], "Apple test CPU")
            self.assertEqual(manifest["template_database"], template)
            self.assertEqual(backend["databases"][template]["metadata"]["role"], "template")
            case1 = second.new_case("baseline", "first attempt")
            backend["databases"][case1]["counts"]["memories"] = 5
            case2 = second.new_case("candidate", "second attempt")
            self.assertNotEqual(case1, case2)
            self.assertEqual(second.database, case2)
            self.assertEqual(backend["databases"][case2]["counts"]["memories"], 0)
            self.assertEqual(backend["databases"][case1]["counts"]["memories"], 5)
            self.assertEqual(backend["databases"][template]["counts"]["memories"], 0)


if __name__ == "__main__":
    unittest.main()
