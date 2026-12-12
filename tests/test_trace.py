"""Проверяем конечный результат экспорта. Открытый порт сам по себе его не гарантирует."""
import json
import time
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from test_read_api import call, env


class Trace(unittest.TestCase):
    def test_jaeger_receives_request(self):
        status, response = call("/account", "alice")
        self.assertEqual(status, 200)
        url = "http://127.0.0.1:16686/api/traces/" + response["trace_id"]
        for _ in range(20):
            try:
                with urlopen(url, timeout=3) as r:
                    raw = r.read().decode()
                    if json.loads(raw).get("data"):
                        break
            except HTTPError as exc:
                if exc.code != 404:
                    raise
            time.sleep(0.5)
        else:
            self.fail("Трасса не дошла до Jaeger")
        spans = json.loads(raw)["data"][0]["spans"]
        self.assertTrue({"request", "get_account"} <= {s["operationName"] for s in spans})
        for name, value in env.items():
            if value and (name.startswith('TOKEN_') or name in ('POSTGRES_PASSWORD', 'LLM_API_KEY')):
                self.assertFalse(value in raw, "В трассу попал секрет")
