"""Offline provider contract tests: no paid requests, network or real keys."""
from __future__ import annotations

import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from skill2lora.platform.provider_teacher import (
    PROVIDER_URLS, ProviderTeacher, TeacherError,
)

SCHEMA = {
    "type": "object",
    "properties": {"result": {"type": "string"}},
    "required": ["result"],
    "additionalProperties": False,
}
RESULT = {
    "status": "completed",
    "output": [{"type": "message",
                "content": [{"type": "output_text", "text": '{"result":"ok"}'}]}],
    "usage": {
        "input_tokens": 21, "output_tokens": 7, "total_tokens": 28,
        "input_tokens_details": {"cached_tokens": 4},
    },
}


class ProviderTests(unittest.TestCase):
    def ask(self, provider, effort="low"):
        captured = []
        teacher = ProviderTeacher(
            provider=provider,
            model="deepseek-flash" if provider == "deepseek" else "test-openai",
            effort=effort, max_output_tokens=1800,
            transport=lambda body: (captured.append(body), RESULT)[1],
        )
        result = teacher.ask(instructions="Rules are authoritative", user="Task",
                             schema=SCHEMA, schema_name="reply")
        self.assertEqual(result, {"result": "ok"})
        self.assertEqual(teacher.last_usage["total_tokens"], 28)
        self.assertEqual(teacher.model.split(":", 1)[0], provider)
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_openai_json_schema_and_model_provenance(self):
        body = self.ask("openai", "medium")
        self.assertEqual(body["reasoning"], {"effort": "medium"})
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertIs(body["store"], False)
        self.assertNotIn("api_key", body)

    def test_deepseek_json_schema_and_thinking_controls(self):
        for requested, effective in (("none", "none"), ("low", "low"),
                                     ("medium", "high")):
            with self.subTest(requested=requested):
                body = self.ask("deepseek", requested)
                self.assertEqual(body["reasoning"], {"effort": effective})
                self.assertNotIn("strict", body["text"]["format"])
                self.assertEqual(body["text"]["format"]["schema"], SCHEMA)
                self.assertNotIn("store", body)
                self.assertIn("exactly one valid JSON object", body["instructions"])

    def test_urls_are_fixed_and_credentials_are_headers_only(self):
        self.assertEqual(set(PROVIDER_URLS), {"openai", "deepseek"})
        sent = []
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def read(self, *_): return json.dumps(RESULT).encode("utf8")
        def capture(req, timeout):
            sent.append(req)
            return FakeResponse()
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "sk-openai-never-echo",
            "DEEPSEEK_API_KEY": "ds-deepseek-never-echo",
        }), patch("urllib.request.urlopen", capture):
            for provider in ("openai", "deepseek"):
                teacher = ProviderTeacher(provider, "example-model", effort="low")
                self.assertEqual(teacher.ask(
                    instructions="system", user="task",
                    schema=SCHEMA, schema_name="reply")["result"], "ok")
        self.assertEqual(len(sent), 2)
        for provider, req in zip(("openai", "deepseek"), sent):
            self.assertEqual(req.full_url, PROVIDER_URLS[provider])
            value = req.get_header("Authorization")
            self.assertTrue(value.startswith("Bearer "))
            self.assertNotIn(value[7:], req.data.decode("utf8"))
            self.assertNotIn("api_key", req.data.decode("utf8"))

    def test_error_messages_never_echo_provider_body_or_key(self):
        token = "ds-TOPSECRET"
        def deny(req, timeout):
            raise urllib.error.HTTPError(
                req.full_url, 401, "unauthorized", {},
                io.BytesIO(("Echo " + token).encode()))
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": token}), \
             patch("urllib.request.urlopen", deny):
            teacher = ProviderTeacher("deepseek", "deepseek-flash")
            with self.assertRaises(TeacherError) as exc:
                teacher.ask(instructions="system", user="task",
                            schema=SCHEMA, schema_name="reply")
            self.assertIn("HTTP 401", str(exc.exception))
            self.assertNotIn(token, str(exc.exception))

    def test_missing_key_and_unsupported_provider(self):
        with self.assertRaises(ValueError):
            ProviderTeacher("https://untrusted.example", "model")
        with patch.dict(os.environ, {}, clear=True):
            model = ProviderTeacher("deepseek", "deepseek-flash")
            with self.assertRaisesRegex(TeacherError, "credential not configured"):
                model.ask(instructions="system", user="task",
                          schema=SCHEMA, schema_name="reply")

    def test_incomplete_response_preserves_reported_usage(self):
        incomplete = {
            **RESULT,
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 1000, "output_tokens": 3000,
                      "total_tokens": 4000},
        }
        model = ProviderTeacher(
            "deepseek", "deepseek-v4-pro", effort="low",
            transport=lambda _: incomplete)
        with self.assertRaisesRegex(TeacherError, "max_output_tokens"):
            model.ask(instructions="plan", user="skill",
                      schema=SCHEMA, schema_name="skill_analysis")
        self.assertEqual(model.last_usage["total_tokens"], 4000)

    def test_single_complete_fenced_json_is_accepted(self):
        fenced = {
            **RESULT,
            "output": [{"type":"message", "content":[
                {"type":"output_text", "text": '```json\n{"result":"ok"}\n```'}]}],
        }
        model = ProviderTeacher(
            "deepseek", "deepseek-v4-pro", transport=lambda _: fenced)
        self.assertEqual(model.ask(
            instructions="json", user="task", schema=SCHEMA,
            schema_name="reply"), {"result":"ok"})

    def test_blank_and_malformed_json_remain_unverified(self):
        for payload, message in [
            ("     ", "blank JSON"),
            ('{"result":}', "invalid JSON at line"),
            ('Here is my answer: {"result":"ok"}', "invalid JSON at line"),
        ]:
            with self.subTest(payload=payload):
                output = {
                    **RESULT, "output": [{"type":"message","content":[
                        {"type":"output_text","text":payload}]}],
                }
                model = ProviderTeacher(
                    "deepseek", "deepseek-v4-pro", transport=lambda _: output)
                with self.assertRaisesRegex(TeacherError, message):
                    model.ask(instructions="json", user="task",
                              schema=SCHEMA, schema_name="reply")
                self.assertEqual(model.invalid_output, payload)
                self.assertEqual(model.last_usage["total_tokens"], 28)

    def test_truncated_scenario_json_reports_usage_not_contents(self):
        broken = '{"cases":[{"prompt":"A task with a diff"'
        result = {
            **RESULT,
            "output": [{"type":"message", "content":[
                {"type":"output_text", "text":broken}]}],
            "usage":{"input_tokens": 1300, "output_tokens": 5000,
                     "total_tokens":6300},
        }
        teacher = ProviderTeacher(
            "deepseek", "deepseek-flash",
            max_output_tokens=5000, transport=lambda _: result)
        with self.assertRaises(TeacherError) as caught:
            teacher.ask(instructions="JSON only", user="scenario",
                        schema=SCHEMA, schema_name="skill_natural_cases")
        self.assertIn("near end", str(caught.exception))
        self.assertIn("output tokens 5000/5000", str(caught.exception))
        self.assertNotIn("A task with a diff", str(caught.exception))
        self.assertEqual(teacher.invalid_output, broken)
        self.assertEqual(teacher.last_usage["total_tokens"], 6300)

    def test_incomplete_response_is_rejected(self):
        bad = {**RESULT, "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
        model = ProviderTeacher("deepseek", "deepseek-flash", transport=lambda _: bad)
        with self.assertRaises(TeacherError):
            model.ask(instructions="system", user="task",
                      schema=SCHEMA, schema_name="reply")


if __name__ == "__main__":
    unittest.main()
