"""Cloud teacher transport for Stage 3. Standard library only; no credentials saved.

Uses the OpenAI Responses API with strict JSON-schema outputs. No tools are
exposed to the teacher. Calls are explicit and billed to the user's API key.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

RESPONSES_URL = 'https://api.openai.com/v1/responses'


def strict_object(properties: dict) -> dict:
    return {'type': 'object', 'properties': properties,
            'required': list(properties), 'additionalProperties': False}


def string_schema() -> dict:
    return {'type': 'string'}


def list_of(schema: dict) -> dict:
    return {'type': 'array', 'items': schema}


RULE_SCHEMA = strict_object({'id': string_schema(), 'requirement': string_schema(),
                             'source_quote': string_schema()})
PLAN_SCHEMA = strict_object({
    'name': string_schema(), 'goal': string_schema(),
    'output_mode': {'type': 'string', 'enum': ['json', 'text', 'code']},
    'output_contract': string_schema(), 'output_keys': list_of(string_schema()),
    'rules': list_of(RULE_SCHEMA), 'failure_modes': list_of(string_schema()),
    'success_criteria': list_of(string_schema()),
    'ambiguous_points': list_of(string_schema()),
})
CASE_SCHEMA = strict_object({
    'prompt': string_schema(),
    'bucket': {'type': 'string', 'enum': ['normal', 'paraphrase', 'composition',
                                      'boundary', 'override', 'counterfactual']},
    'rule_ids': list_of(string_schema()),
    'state_facts': list_of(string_schema()),
    'pair_tag': string_schema(),
})
CASES_SCHEMA = strict_object({'cases': list_of(CASE_SCHEMA)})
ANSWER_SCHEMA = strict_object({'answer': string_schema(), 'uncertainties': list_of(string_schema())})
JUDGE_DIAGNOSTIC_SCHEMA = strict_object({
    'kind': {'type': 'string', 'enum': [
        'incorrect_conclusion', 'unsupported_claim', 'missing_required_behavior',
        'inadequate_evidence', 'incomplete_test_plan', 'presentation_only']},
    'severity': {'type': 'string', 'enum': ['material', 'minor']},
    'rule_ids': list_of(string_schema()),
    'evidence': string_schema(),
    'recommendation': string_schema(),
})
JUDGE_SCHEMA = strict_object({
    'passes': {'type': 'boolean'}, 'critical_violation': {'type': 'boolean'},
    'rule_coverage': list_of(string_schema()),
    'violations': list_of(string_schema()),
    'diagnostic_findings': list_of(JUDGE_DIAGNOSTIC_SCHEMA),
    'rationale': string_schema(),
})


class TeacherError(RuntimeError):
    pass


def _extract_text(payload: dict) -> str:
    if payload.get('status') != 'completed':
        raise TeacherError(f"Response did not complete: {payload.get('status')}, "
                           f"details={payload.get('incomplete_details')}")
    parts = []
    for item in payload.get('output', []):
        if item.get('type') == 'message':
            for content in item.get('content', []):
                if content.get('type') == 'output_text':
                    parts.append(content.get('text', ''))
                elif content.get('type') == 'refusal':
                    raise TeacherError('Teacher refused to generate the requested output')
    if not parts:
        raise TeacherError('No completed text in API response')
    return ''.join(parts)


class OpenAITeacher:
    def __init__(self, model: str, effort='medium', max_output_tokens=6000,
                 timeout=240, transport=None):
        if not model.strip():
            raise ValueError('Explicit model identifier required')
        self.model = model
        self.effort = effort
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout
        self._transport = transport
        self.last_usage = {}

    def ask(self, *, instructions: str, user: str, schema: dict, schema_name: str) -> dict:
        key = os.environ.get('OPENAI_API_KEY', '')
        if not key and self._transport is None:
            raise TeacherError('OPENAI_API_KEY is not set. No API request was made.')
        body = {
            'model': self.model,
            'store': False,
            'instructions': instructions,
            'input': [{'role': 'user', 'content': user}],
            'reasoning': {'effort': self.effort},
            'max_output_tokens': self.max_output_tokens,
            'text': {'format': {'type': 'json_schema', 'name': schema_name,
                                'strict': True, 'schema': schema}},
        }
        if self._transport is not None:
            result = self._transport(body)
        else:
            data = json.dumps(body, ensure_ascii=False).encode('utf8')
            req = urllib.request.Request(
                RESPONSES_URL, data=data, method='POST',
                headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as response:
                        result = json.load(response)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                        time.sleep(2 ** attempt)
                        continue
                    detail = exc.read(500).decode('utf8', errors='replace')
                    raise TeacherError(f'Responses API HTTP {exc.code}: {detail}') from exc
                except (TimeoutError, urllib.error.URLError) as exc:
                    if attempt < 3:
                        time.sleep(2 ** attempt)
                        continue
                    raise TeacherError(f'Responses API connection failed: {exc}') from exc
        text = _extract_text(result)
        try:
            answer = json.loads(text)
        except ValueError as exc:
            raise TeacherError('Teacher returned unparsable JSON despite structured output') from exc
        if not isinstance(answer, dict):
            raise TeacherError('Teacher returned a non-object JSON value')
        self.last_usage = result.get('usage') or {}
        return answer
