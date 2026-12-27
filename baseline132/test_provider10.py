import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock
import astra10 as a
import correction10 as c
from gear_api_check import red_square


class ProviderTests(TestCase):
    def test_key_isolation(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "openai-only"}, clear=True):
            with self.assertRaisesRegex(ValueError, "MOONSHOT_API_KEY"):
                a.config()
        with mock.patch.dict(os.environ, {"MOONSHOT_API_KEY": "kimi-only", "GEAR_PROVIDER": "openai"}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                a.config()
        with mock.patch.dict(os.environ, {"MOONSHOT_API_KEY": "kimi", "GEAR_CHAT_URL": "https://sample.invalid"}, clear=True):
            with self.assertRaisesRegex(ValueError, "GEAR_KEY"):
                a.config(correction=True)

    def test_kimi_normalizer(self):
        with mock.patch.dict(os.environ, {"MOONSHOT_API_KEY": "dummy"}, clear=True):
            cfg = a.config()
            self.assertEqual(cfg.endpoint, "https://api.moonshot.cn/v1/chat/completions")
            payload = a.normalize(cfg, {"model": "gpt-5.2", "temperature": .1, "top_p": .8,
                                      "max_tokens": 2000, "messages": [{"role":"user","content":"test"}],
                                      "response_format": {"type":"json_object"}})
            self.assertEqual(payload["model"], "kimi-k3.1-pro")
            self.assertNotIn("temperature", payload)
            self.assertNotIn("top_p", payload)
            self.assertNotIn("max_tokens", payload)
            self.assertEqual(payload["reasoning_effort"], "high")
            self.assertEqual(payload["max_completion_tokens"], 12000)
            self.assertIn("JSON", payload["messages"][0]["content"])

    def test_mock_sdk_and_budget(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ,
            {"MOONSHOT_API_KEY":"never-log-this", "GEAR_USAGE_LOG":str(Path(d)/"usage.jsonl"), "GEAR_MAX_CALLS":"1"}, clear=True):
            seen = []
            def create(**data):
                seen.append(data)
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop")],
                    model="kimi-k3.1-pro", usage={"prompt_tokens":9,"completion_tokens":3})
            raw = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            client = a.BoundedClient(raw,a.config())
            client.chat.completions.create(model="wrong", temperature=.5, max_tokens=10, messages=[])
            with self.assertRaisesRegex(RuntimeError,"BUDGET"):
                client.chat.completions.create(messages=[])
            self.assertEqual(len(seen),1)
            self.assertEqual(seen[0]["model"],"kimi-k3.1-pro")
            self.assertNotIn("temperature",seen[0])
            log = (Path(d)/"usage.jsonl").read_text()
            self.assertNotIn("never-log-this",log)
            rows = [json.loads(l) for l in log.splitlines()]
            self.assertEqual(rows[1]["usage"]["completion_tokens"],3)

    def test_correction_http_with_official_config(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ,
            {"MOONSHOT_API_KEY":"fake-key", "GEAR_USAGE_LOG":str(Path(d)/"usage.jsonl")}, clear=True):
            conn = mock.Mock()
            resp = conn.getresponse.return_value
            resp.status=200
            resp.read.return_value=json.dumps({"model":"kimi-k3.1-pro","usage":{"completion_tokens":10},
                "choices":[{"finish_reason":"stop","message":{"content":"{\"delta\":{}}"}}]}).encode()
            with mock.patch.object(c.http.client,"HTTPSConnection",return_value=conn) as https:
                self.assertEqual(c.request_json({"task":"Return JSON"},[red_square()],cap=2048),{"delta":{}})
            self.assertEqual(https.call_args.args[0],"api.moonshot.cn")
            request = conn.request.call_args.args
            self.assertEqual(request[1],"/v1/chat/completions")
            payload=json.loads(request[2])
            self.assertEqual(payload["max_completion_tokens"],2048)
            self.assertEqual(payload["reasoning_effort"],"high")
            self.assertEqual(payload["messages"][0]["content"][1]["type"],"image_url")
            self.assertNotIn("fake-key",(Path(d)/"usage.jsonl").read_text())

    def test_openai_settings(self):
        with mock.patch.dict(os.environ,{"GEAR_PROVIDER":"openai","OPENAI_API_KEY":"test"},clear=True):
            cfg = a.config()
            self.assertEqual(cfg.model,"gpt-6.3-astra")
            self.assertEqual(cfg.endpoint,"https://api.openai.com/v1/chat/completions")
            self.assertNotIn("temperature",a.normalize(cfg,{"temperature":.2}))
