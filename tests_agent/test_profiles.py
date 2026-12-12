"""Version selection and read-only preview use actual configuration code."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from opentelemetry.trace import NoOpTracer

from app import agent, release_profiles


class Profiles(unittest.TestCase):
    def test_only_declared_prompt_and_version_metadata_differ(self):
        baseline, first = agent.configuration("baseline")
        candidate, second = agent.configuration("candidate")
        allowed = {"release_profile", "config_version", "prompt_version", "profile_spec_sha256",
                   "prompt_sha256", "configuration_sha256"}
        self.assertEqual({k: v for k, v in baseline.items() if k not in allowed},
                         {k: v for k, v in candidate.items() if k not in allowed})
        self.assertTrue(second.startswith(first))
        self.assertIn("search_knowledge", second[len(first):])
        self.assertLessEqual(len(second.encode()), 6000)
        self.assertNotEqual(baseline["configuration_sha256"], candidate["configuration_sha256"])

    def test_baseline_default_explicit_preview_and_runtime_override(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True), \
                patch.object(release_profiles, "ACTIVE_PATH", Path(directory) / "active.json"):
            self.assertEqual(release_profiles.selected_name(), "baseline")
            release_profiles.ACTIVE_PATH.write_text('{"profile":"candidate"}')
            self.assertEqual(release_profiles.selected_name(), "candidate")
            os.environ["NIMBUS_AGENT_CONFIG"] = "baseline"
            self.assertEqual(release_profiles.selected_name(), "baseline")
            self.assertEqual(release_profiles.selected_name("candidate"), "candidate")
            self.assertEqual(json.loads(release_profiles.ACTIVE_PATH.read_text())["profile"], "candidate")

    def test_arbitrary_path_or_invalid_switch_file_rejected(self):
        with self.assertRaises(ValueError):
            release_profiles.selected_name("../../config/secret")
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True), \
                patch.object(release_profiles, "ACTIVE_PATH", Path(directory) / "active.json"):
            release_profiles.ACTIVE_PATH.write_text('{"profile":"baseline","secret":"x"}')
            with self.assertRaises(ValueError):
                release_profiles.selected_name()


class Preview(unittest.IsolatedAsyncioTestCase):
    async def test_preview_requires_auth_and_does_not_call_llm_or_storage(self):
        async def identity(path, authorization):
            if authorization != "Bearer fixture-token":
                raise HTTPException(401, "Нет доступа")
            return {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        app = FastAPI()
        app.include_router(agent.create_agent_router(NoOpTracer(), identity))
        with patch.object(agent, "local_profile", return_value=({"source": "ollama_local", "model": "fixture"}, None)), \
                patch.object(agent, "local_llm_health", side_effect=AssertionError("No LLM health call")), \
                patch.object(agent.agent_state, "claim", side_effect=AssertionError("No storage mutation")):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                self.assertEqual((await client.get("/agent/config")).status_code, 401)
                response = await client.get("/agent/config?profile=candidate", headers={"Authorization": "Bearer fixture-token"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["result"]["profile"], "candidate")
                self.assertNotIn("fixture-token", response.text)
                invalid = await client.get("/agent/config?profile=unknown", headers={"Authorization": "Bearer fixture-token"})
                self.assertEqual(invalid.status_code, 422)


if __name__ == "__main__":
    unittest.main()
