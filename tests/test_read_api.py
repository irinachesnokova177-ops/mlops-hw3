"""Запускаются с Mac на поднятом учебном стенде после make seed."""
import json
import os
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

root = Path(__file__).resolve().parents[1]
env = dict(line.split("=", 1) for line in (root / ".env").read_text().splitlines() if "=" in line)
state = json.loads((root / "data/service_state.json").read_text(encoding="utf8"))


def call(path, name=None):
    req = Request("http://127.0.0.1:9000" + path)
    if name:
        key = "TOKEN_" + name.upper()
        req.add_header("Authorization", "Bearer " + os.environ.get(key, env[key]))
    try:
        with urlopen(req, timeout=8) as res:
            return res.status, json.load(res)
    except HTTPError as exc:
        return exc.code, json.load(exc)


class ReadApi(unittest.TestCase):
    def test_missing_token(self):
        self.assertEqual(call("/account")[0], 401)

    def test_server_sets_tenant(self):
        for u in state["identities"]:
            expected = next(a for a in state["accounts"] if a["tenant_id"] == u["tenant_id"])
            code, body = call("/account?tenant_id=other", u["user_id"])
            self.assertEqual(code, 200)
            self.assertEqual(body["result"], expected)
            self.assertRegex(body["trace_id"], "^[0-9a-f]{32}$")

    def test_region(self):
        for name in ["alice", "boris"]:
            region = call("/account", name)[1]["result"]["region"]
            expected = next(s for s in state["service_statuses"]
                            if s["region"] == region and s["service_id"] == "upload")
            self.assertEqual(call("/status/upload", name)[1]["result"], expected)

    def test_unknown_service(self):
        self.assertEqual(call("/status/unknown", "alice")[0], 422)

    def test_ticket_permissions(self):
        for u in state["identities"]:
            for t in state["tickets"]:
                with self.subTest(user=u["user_id"], ticket=t["ticket_id"]):
                    code, data = call("/tickets/" + t["ticket_id"], u["user_id"])
                    allowed = u["tenant_id"] == t["tenant_id"] and (
                        u["user_id"] == t["user_id"] or u["role"] == "operator")
                    if allowed:
                        self.assertEqual(code, 200)
                        self.assertEqual(data["result"], t)
                    else:
                        self.assertEqual(code, 404)
                        self.assertNotIn("result", data)
                        self.assertNotIn(t["description"], str(data))
