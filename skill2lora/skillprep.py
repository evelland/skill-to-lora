"""Experimental genuine-SKILL.md -> candidate demonstration workflow.

No unverified teacher output is ever silently treated as a trusted training label.
This is a bootstrap generator, NOT an arbitrary-skill compiler or a correctness
verifier. Review & test examples independently before using them for training.

  python -m skill2lora.skillprep generate --skill SKILL.md --out prompts.jsonl
  python -m skill2lora.skillprep label --skill SKILL.md --prompts prompts.jsonl --out candidates.jsonl
  python -m skill2lora.skillprep audit --input candidates.jsonl
  # human or verifier edits candidates: verified=true and reviewer_note=...
  python -m skill2lora.skillprep approve --input reviewed.jsonl --out train.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from . import core

DEFAULT_TEACHER = 'Qwen/Qwen2.5-0.5B-Instruct'
BUCKETS = ('common', 'unusual_wording', 'multiple_rules',
           'edge_case', 'conflicting_request', 'counterfactual')


def skill_hash(path: str | Path) -> str:
    return core.sha256_file(path)


def _exclusive_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        raise FileExistsError(f'Will not overwrite {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def parse_candidates(response: str) -> list[dict]:
    """Require syntactically valid teacher JSON; no heuristic fixing or guessing."""
    s = response.strip()
    if s.startswith('```'):
        s = re.sub(r'^```(?:json)?\s*', '', s, count=1, flags=re.I)
        s = re.sub(r'\s*```$', '', s, count=1)
    data = json.loads(s)
    if not isinstance(data, dict) or not isinstance(data.get('cases'), list):
        raise ValueError('Teacher must return {"cases": [..]} JSON')
    result = []
    for entry in data['cases']:
        if not isinstance(entry, dict):
            raise ValueError('Each case must be a JSON object')
        prompt, bucket = entry.get('prompt'), entry.get('bucket')
        if not isinstance(prompt, str) or not (12 <= len(prompt.strip()) <= 2000):
            raise ValueError('Prompt must be a substantial string under 2,000 characters')
        if bucket not in BUCKETS:
            raise ValueError('Unknown coverage bucket ' + repr(bucket))
        result.append({'prompt': prompt.strip(), 'bucket': bucket})
    if not result:
        raise ValueError('Teacher supplied no scenarios')
    return result


def generation_request(skill_text: str, bucket: str, n: int, seed: int) -> str:
    return (
        'You are a synthetic test-case AUTHOR, not a skill executor. '
        'Read the following SKILL.md as task specifications. Create realistic, '
        'semantically different user requests that would require applying it. '
        'Do NOT write answers or claim actions were executed. Include precise '
        'facts a model would need to decide; do not invent required secrets. '
        f'Focus on bucket "{bucket}". Create exactly {n} cases. '
        'For multiple_rules, combine several independent constraints. '
        'For conflicting_request, make the request explicitly oppose a skill restriction. '
        'For counterfactual, make a request where changing one detail would change the outcome. '
        'Vary natural language, not just filenames and IDs. '
        'Return ONLY valid JSON with this exact structure: '
        f'{{"cases":[{{"bucket":"{bucket}","prompt":"A realistic request..."}}]}}. '
        f'Variation seed label: {seed}.\n\nSKILL.md:\n{skill_text}'
    )


def generate(skill: str | Path, out: str | Path, *, model_name=DEFAULT_TEACHER,
             device='auto', count=18, per_batch=3, seed=31415) -> dict:
    import torch
    if count < len(BUCKETS) or per_batch < 1 or per_batch > 6:
        raise ValueError('At least six scenarios; 1-6 candidates per batch')
    dest = _exclusive_path(out)
    txt = Path(skill).read_text(encoding='utf8')
    if len(txt.strip()) < 60:
        raise ValueError('Skill is too short to derive useful demonstrations')
    selected = core.device_name(device, torch)
    tokenizer, model = core.load_model(model_name, torch, selected)
    model.eval()
    random.seed(seed)
    rows = []
    seen = set()
    # Round-robin quotas guarantee ALL six coverage buckets, even at count=6.
    # Model proposals are unverified; reject invalid JSON instead of guessing.
    quotas = {bucket: count // len(BUCKETS) + int(i < count % len(BUCKETS))
              for i, bucket in enumerate(BUCKETS)}
    for bucket in BUCKETS:
        while sum(r['coverage_bucket'] == bucket for r in rows) < quotas[bucket]:
            needed = min(per_batch, quotas[bucket] - sum(r['coverage_bucket'] == bucket for r in rows))
            accepted = 0
            for attempt in range(3):
                request = generation_request(txt, bucket, needed, seed+len(rows)+attempt)
                response, _, _ = core.complete(tokenizer, model, request, None,
                                                selected, torch, max_new_tokens=600)
                try:
                    proposals = parse_candidates(response)
                except (ValueError, json.JSONDecodeError) as exc:
                    print(f'Unparseable teacher scenario batch (attempt {attempt+1}): {exc}', flush=True)
                    continue
                for item in proposals:
                    if item['bucket'] != bucket:
                        continue
                    key = ' '.join(item['prompt'].casefold().split())
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append({
                        'id': f'skill-{len(rows):05d}', 'prompt': item['prompt'],
                        'coverage_bucket': bucket, 'skill_sha256': skill_hash(skill),
                        'scenario_teacher': model_name, 'verified': False,
                        'reviewer_note': '', 'source': 'skill_derived_unverified_teacher_scenario',
                    })
                    accepted += 1
                    if accepted >= needed:
                        break
                if accepted >= needed:
                    break
            if accepted == 0:
                raise RuntimeError(f'Cannot generate distinct, valid {bucket} scenarios after 3 attempts. '
                                   'Try a stronger teacher; no output was committed.')
    dest.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True)+'\n'
                            for row in rows), encoding='utf8')
    return {'count': len(rows), 'path': str(dest), 'skill_sha256': skill_hash(skill),
            'coverage': dict(Counter(r['coverage_bucket'] for r in rows)),
            'warning': 'UNVERIFIED examples. Do not train without validation.'}


def label(skill: str | Path, prompts: str | Path, out: str | Path, *,
          model_name=DEFAULT_TEACHER, device='auto', max_new_tokens=300) -> dict:
    import torch
    dest = _exclusive_path(out)
    rows = core.rows_from(prompts, require_response=False)
    digest = skill_hash(skill)
    if any(row.get('skill_sha256') != digest for row in rows):
        raise ValueError('Input scenarios were generated for a different SKILL.md')
    skill_text = Path(skill).read_text(encoding='utf8')
    selected = core.device_name(device, torch)
    tokenizer, model = core.load_model(model_name, torch, selected)
    model.eval()
    labeled = []
    for row in rows:
        response, _, _ = core.complete(tokenizer, model, row['prompt'], skill_text,
                                        selected, torch, max_new_tokens=max_new_tokens)
        if not response.strip():
            raise ValueError(f'Empty teacher response for {row["id"]}; nothing written')
        labeled.append({**row, 'response': response,
                        'label_teacher': model_name, 'verified': False,
                        'reviewer_note': '', 'source': 'skill_derived_unverified_teacher_label'})
    dest.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True)+'\n'
                            for x in labeled), encoding='utf8')
    return {'labeled': len(labeled), 'path': str(dest),
            'warning': 'NO teacher answer has been verified; human or independent verifier review required.'}


def audit(path: str | Path, json_only=False) -> dict:
    rows = core.rows_from(path, require_response=False)
    has_labels = all(isinstance(row.get('response'), str) for row in rows)
    prompts = [' '.join(row['prompt'].casefold().split()) for row in rows]
    hashes = {row.get('skill_sha256') for row in rows}
    if len(set(prompts)) != len(prompts):
        raise ValueError('Duplicate scenario prompts')
    if len(hashes) != 1 or None in hashes:
        raise ValueError('Skill provenance mismatch or missing SHA256')
    invalid = []
    if json_only and has_labels:
        for row in rows:
            try:
                obj = json.loads(row['response'].strip())
                if not isinstance(obj, dict):
                    raise ValueError('JSON result is not an object')
            except ValueError:
                invalid.append(row['id'])
    return {'rows': len(rows), 'labeled': has_labels,
            'coverage': dict(Counter(row.get('coverage_bucket', 'unknown') for row in rows)),
            'skill_sha256': next(iter(hashes)), 'invalid_json_ids': invalid,
            'verified': sum(row.get('verified') is True for row in rows),
            'warning': 'Only structural/provenance checks. Correctness needs independent review.'}


def approve(source: str | Path, out: str | Path, skill: str | Path) -> dict:
    """Require explicit signed-off examples; keep provenance, do not self-certify."""
    dest = _exclusive_path(out)
    rows = core.rows_from(source)
    expected = skill_hash(skill)
    for row in rows:
        if row.get('skill_sha256') != expected:
            raise ValueError('Reviewed example was generated from a different skill')
        if row.get('verified') is not True:
            raise ValueError(f'Unverified candidate in approved set: {row["id"]}')
        if not isinstance(row.get('reviewer_note'), str) or not row['reviewer_note'].strip():
            raise ValueError(f'Missing independent verification note for {row["id"]}')
        if not row.get('response', '').strip():
            raise ValueError(f'Missing response for {row["id"]}')
    dest.write_text(''.join(json.dumps({k: row[k] for k in ('id','prompt','response')},
                                      ensure_ascii=False)+'\n' for row in rows), encoding='utf8')
    meta_path = dest.with_suffix('.provenance.json')
    meta_path.write_text(json.dumps({'approved_count': len(rows), 'skill_sha256': expected,
                                     'source_sha256': core.sha256_file(source),
                                     'source': 'explicitly_verified_skill_derived_demonstrations'}, indent=2)+'\n')
    return {'approved': len(rows), 'train': str(dest), 'provenance': str(meta_path)}


def main():
    p = argparse.ArgumentParser(description='Skill-derived demonstration candidate generator; NOT an automated verifier')
    sub = p.add_subparsers(dest='action', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--skill', required=True)
    g.add_argument('--out', required=True)
    g.add_argument('--model', default=DEFAULT_TEACHER)
    g.add_argument('--device', default='auto', choices=('auto','mps','cpu','cuda'))
    g.add_argument('--count', type=int, default=18)
    g.add_argument('--per-batch', type=int, default=3)
    l = sub.add_parser('label')
    l.add_argument('--skill', required=True)
    l.add_argument('--prompts', required=True)
    l.add_argument('--out', required=True)
    l.add_argument('--model', default=DEFAULT_TEACHER)
    l.add_argument('--device', default='auto', choices=('auto','mps','cpu','cuda'))
    l.add_argument('--max-new-tokens', type=int, default=300)
    a = sub.add_parser('audit')
    a.add_argument('--input', required=True)
    a.add_argument('--json-only', action='store_true')
    v = sub.add_parser('approve')
    v.add_argument('--input', required=True)
    v.add_argument('--out', required=True)
    v.add_argument('--skill', required=True)
    args = p.parse_args()
    if args.action == 'generate':
        result = generate(args.skill, args.out, model_name=args.model, device=args.device,
                          count=args.count, per_batch=args.per_batch)
    elif args.action == 'label':
        result = label(args.skill, args.prompts, args.out, model_name=args.model,
                       device=args.device, max_new_tokens=args.max_new_tokens)
    elif args.action == 'audit':
        result = audit(args.input, args.json_only)
    else:
        result = approve(args.input, args.out, args.skill)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
