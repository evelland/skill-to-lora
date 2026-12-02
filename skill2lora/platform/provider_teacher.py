"""Provider-neutral JSON-schema teacher for Stage 3/3.1.

Supported providers are explicitly allowlisted. The browser selects a provider;
it cannot supply arbitrary API URLs. API keys are read only from the child
worker's process environment and are never included in model request bodies,
artifacts, logs or status responses.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from skill2lora.stage3_teacher import TeacherError, _extract_text

PROVIDER_URLS = {
    "openai": "https://api.openai.com/v1/responses",
    "deepseek": "https://api.deepseek.com/responses",
}
PROVIDER_ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}


class ProviderTeacher:
    """The existing research functions use only .ask, .model and .last_usage."""

    def __init__(self, provider: str, model: str, effort="low",
                 max_output_tokens=3000, timeout=240, transport=None):
        if provider not in PROVIDER_URLS:
            raise ValueError("Unsupported model provider")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model identifier required")
        if effort not in ("none", "low", "medium"):
            raise ValueError("Reasoning effort must be none, low, or medium")
        self.provider = provider
        self.api_model = model
        # Provenance is unambiguous even if providers reuse model names.
        self.model = f"{provider}:{model}"
        self.effort = effort
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout
        self._transport = transport
        self.last_usage: dict = {}
        self.invalid_output: str | None = None

    def _request_body(self, *, instructions: str, user: str, schema: dict,
                      schema_name: str) -> dict:
        format_spec = {
            "type": "json_schema", "name": schema_name, "schema": schema,
        }
        if self.provider == "openai":
            format_spec["strict"] = True
        body = {
            "model": self.api_model,
            "instructions": instructions,
            "input": [{"role": "user", "content": user}],
            "max_output_tokens": self.max_output_tokens,
            "text": {"format": format_spec},
        }
        if self.provider == "openai":
            body["store"] = False
            if self.effort != "none":
                body["reasoning"] = {"effort": self.effort}
        else:
            # DeepSeek's JSON-mode guidance requires a clear JSON instruction.
            # Keep that explicit even when the transport supplies json_schema.
            body["instructions"] += (
                "\nReturn exactly one valid JSON object conforming to the schema. "
                "Do not add prose, markdown fences, or explanatory text."
            )
            # DeepSeek Responses accepts none/low/high/max; medium maps to high.
            body["reasoning"] = {
                "effort": "high" if self.effort == "medium" else self.effort
            }
        return body

    def ask(self, *, instructions: str, user: str, schema: dict,
            schema_name: str) -> dict:
        body = self._request_body(instructions=instructions, user=user,
                                  schema=schema, schema_name=schema_name)
        if self._transport is not None:
            result = self._transport(body)
        else:
            key = os.environ.get(PROVIDER_ENV_KEYS[self.provider], "")
            if not key.strip():
                raise TeacherError(
                    f"{self.provider} API credential not configured for this job"
                )
            req = urllib.request.Request(
                PROVIDER_URLS[self.provider],
                data=json.dumps(body, ensure_ascii=False).encode("utf8"),
                method="POST",
                headers={"Authorization": "Bearer " + key,
                         "Content-Type": "application/json"},
            )
            # One explicit user-authorized request per logical call. Transient
            # HTTP errors are surfaced instead of hidden, potentially billable retries.
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    result = json.load(resp)
            except urllib.error.HTTPError as exc:
                # Do not echo provider response bodies or reflected credentials.
                raise TeacherError(
                    f"{self.provider} request failed: HTTP {exc.code}") from None
            except (TimeoutError, urllib.error.URLError):
                raise TeacherError(
                    f"{self.provider} connection error") from None
        if not isinstance(result, dict):
            raise TeacherError("Provider returned an invalid response")
        # Preserve chargeable token counts even when generation is incomplete.
        self.last_usage = result.get("usage") or {}
        output = _extract_text(result)
        clean = output.strip().lstrip("\ufeff").strip()
        if not clean:
            self.invalid_output = output
            raise TeacherError(
                "Provider returned blank JSON text (may be JSON-mode suppression)")
        # Accept exactly one complete JSON Markdown fence, never arbitrary
        # surrounding model prose or a syntactically incomplete object.
        fenced = re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
            clean, re.IGNORECASE | re.DOTALL,
        )
        if fenced:
            clean = fenced.group(1).strip()
        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError as exc:
            self.invalid_output = output
            # Structured-output transports may return a completed-but-broken
            # JSON object. Avoid claiming truncation without provider evidence.
            # Save the entire original response to the private diagnostics file
            # via BudgetedTeacher; expose only length/usage in the error.
            near_end = exc.pos >= max(0, len(clean) - 32)
            output_used = self.last_usage.get("output_tokens")
            used = output_used if isinstance(output_used, int) else "unknown"
            raise TeacherError(
                f"Provider returned invalid JSON at line {exc.lineno}, "
                f"column {exc.colno} ({len(clean)} characters; "
                f"{'near end' if near_end else 'mid-response'}; "
                f"output tokens {used}/{self.max_output_tokens}). "
                "The original response was saved locally for inspection.") from None
        if not isinstance(parsed, dict):
            self.invalid_output = output
            raise TeacherError("Provider returned a non-object JSON response")
        return parsed
