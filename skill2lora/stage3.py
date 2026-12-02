"""Stage 3 CLI. Strong cloud teacher -> reviewed demonstrations -> local 3B adapter.

No remote API calls are performed unless an explicit analyze/propose/demonstrate/
verify/score-eval command is invoked. These require OPENAI_API_KEY.
"""
from __future__ import annotations

import argparse
import json
from . import stage3_data as d
from . import stage3_train as t
from .stage3_teacher import OpenAITeacher

DEFAULT_TEACHER = 'gpt-6.2-astra'
DEFAULT_JUDGE = 'gpt-6.2-sol'


def main():
    p = argparse.ArgumentParser(description='Stage 3: verified, skill-derived LoRA training data')
    sub = p.add_subparsers(dest='command', required=True)

    def common(command, *, model=DEFAULT_TEACHER):
        q = sub.add_parser(command)
        q.add_argument('--skill', required=True, help='Local SKILL.md; never auto-fetches external files')
        q.add_argument('--plan', required=True) if command != 'analyze' else None
        q.add_argument('--out', required=True)
        if command in ('analyze', 'propose', 'demonstrate', 'verify'):
            q.add_argument('--model', default=model)
            q.add_argument('--effort', default='medium', choices=('low', 'medium', 'high', 'xhigh'))
        return q

    common('analyze')
    q = common('propose')
    q.add_argument('--count', type=int, default=24)
    q.add_argument('--per-batch', type=int, default=4)
    q.add_argument('--resume', action='store_true')
    q = common('import-cases')
    q.add_argument('--input', required=True)
    q = common('demonstrate')
    q.add_argument('--input', required=True)
    q.add_argument('--resume', action='store_true')
    q = common('verify', model=DEFAULT_JUDGE)
    q.add_argument('--input', required=True)
    q.add_argument('--resume', action='store_true')
    q.add_argument('--allow-same-model', action='store_true')
    q = sub.add_parser('review-template')
    q.add_argument('--input', required=True); q.add_argument('--out', required=True)
    q = common('approve')
    q.add_argument('--input', required=True); q.add_argument('--allow-rejected', action='store_true')
    q = common('audit')
    q.add_argument('--input', required=True)
    q = common('split')
    q.add_argument('--input', required=True); q.add_argument('--seed', type=int, default=42)
    q = common('train')
    q.add_argument('--split', required=True)
    q.add_argument('--base-model', default=t.MODEL_3B)
    q.add_argument('--device', default='auto', choices=('auto','cpu','mps','cuda'))
    q.add_argument('--epochs', type=int, default=3)
    q.add_argument('--min-train', type=int, default=32)
    q.add_argument('--max-length', type=int, default=768)
    q = common('evaluate')
    q.add_argument('--split', required=True)
    q.add_argument('--adapter', required=True)
    q.add_argument('--device', default='auto', choices=('auto','cpu','mps','cuda'))
    q.add_argument('--max-new-tokens', type=int, default=240)
    q = common('score-eval', model=DEFAULT_JUDGE)
    q.add_argument('--input', required=True)
    q.add_argument('--resume', action='store_true')
    a = p.parse_args()
    result = None
    if a.command == 'analyze':
        result = d.analyze(a.skill, a.out, OpenAITeacher(a.model, a.effort))
    elif a.command == 'propose':
        result = d.propose(a.skill, a.plan, a.out, OpenAITeacher(a.model, a.effort),
                           count=a.count, per_batch=a.per_batch, resume=a.resume)
    elif a.command == 'import-cases':
        result = d.import_cases(a.skill, a.plan, a.input, a.out)
    elif a.command == 'demonstrate':
        result = d.demonstrate(a.skill, a.plan, a.input, a.out,
                               OpenAITeacher(a.model, a.effort), resume=a.resume)
    elif a.command == 'verify':
        result = d.verify(a.skill, a.plan, a.input, a.out,
                          OpenAITeacher(a.model, a.effort), resume=a.resume,
                          allow_same_model=a.allow_same_model)
    elif a.command == 'review-template':
        result = d.review_template(a.input, a.out)
    elif a.command == 'approve':
        result = d.approve(a.skill, a.plan, a.input, a.out,
                           allow_rejected=a.allow_rejected)
    elif a.command == 'audit':
        result = d.audit(a.input, a.plan, a.skill)
    elif a.command == 'split':
        result = d.split_approved(a.input, a.out, a.plan, a.skill, seed=a.seed)
    elif a.command == 'train':
        result = t.fit(a.split, a.skill, a.plan, a.out, model_name=a.base_model,
                       device=a.device, epochs=a.epochs,
                       min_train=a.min_train, max_length=a.max_length)
    elif a.command == 'evaluate':
        result = t.evaluate(a.split, a.skill, a.plan, a.adapter, a.out,
                            device=a.device, max_new_tokens=a.max_new_tokens)
    elif a.command == 'score-eval':
        result = t.score_eval(a.input, a.skill, a.plan, a.out,
                              OpenAITeacher(a.model, a.effort), resume=a.resume)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
