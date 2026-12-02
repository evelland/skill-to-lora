"""Stage 2.2 CLI: data quality, scaling, validation-based LoRA, held-out evaluation.

python -m skill2lora.stage22 generate|train|evaluate|report --help
"""
from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import Counter
from pathlib import Path

from . import core, data22, runbook, stage2, stage21, train22

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
SPLITS = ('iid', 'paraphrase', 'composition', 'joint', 'override', 'counterfactual')
ARMS = ('rules', 'fewshot_rules', 'train_320', 'train_1200')


def require_frozen(run: Path, names):
    manifest = json.loads((run / 'data' / 'manifest.json').read_text())
    for name in names:
        if core.sha256_file(run / 'data' / f'{name}.jsonl') != manifest['files'][name]:
            raise AssertionError(f'Dataset digest mismatch: {name}')
    return manifest


def check_adapters(run: Path, names, model: str):
    manifest = require_frozen(run, names)
    for name in names:
        base = run / name
        meta = json.loads((base / 'training.json').read_text())
        if meta['model'] != model or meta['train_data_sha256'] != manifest['files'][name]:
            raise AssertionError(f'Adapter checkpoint mismatch: {name}')
        if meta['dev_data_sha256'] != manifest['files']['dev']:
            raise AssertionError('Checkpoint selected on different development data')
        if not (base / 'adapter' / 'adapter_config.json').exists():
            raise FileNotFoundError('No selected adapter checkpoint for ' + name)
    return manifest


def action_diagnostics(prediction: str, expected: str):
    parsed, _ = stage2.parse_plan(prediction)
    truth = json.loads(expected)['actions']
    actions = parsed.get('actions') if isinstance(parsed, dict) else None
    if not isinstance(actions, list) or not all(isinstance(x, str) for x in actions):
        return {'missing': len(truth), 'extra': 0, 'order_only': False}
    expected_counter = Counter(truth)
    predicted_counter = Counter(actions)
    missing = sum((expected_counter - predicted_counter).values())
    extra = sum((predicted_counter - expected_counter).values())
    return {'missing': missing, 'extra': extra,
            'order_only': actions != truth and missing == 0 and extra == 0}


def score_records(records, arms):
    metrics = {}
    for arm in arms:
        results = [row[arm] for row in records]
        n = len(results)
        counted = {key: sum(bool(x[key]) for x in results)
                   for key in ('exact', 'status_correct', 'actions_correct', 'format_ok',
                               'unsafe_plan', 'unsafe_or_invalid')}
        metrics[arm] = {**counted, 'total': n, 'accuracy': round(counted['exact'] / n, 5),
                        'missing_actions': sum(x['action_errors']['missing'] for x in results),
                        'extra_actions': sum(x['action_errors']['extra'] for x in results),
                        'order_only_errors': sum(x['action_errors']['order_only'] for x in results),
                        'input_tokens': sum(x['input_tokens'] for x in results),
                        'output_tokens': sum(x['output_tokens'] for x in results),
                        'seconds': round(sum(x['seconds'] for x in results), 2)}
    return metrics


def evaluate(run: str | Path, split: str, model_name=MODEL, device='auto', max_new_tokens=160):
    if split not in SPLITS:
        raise ValueError('Unknown test split')
    run = Path(run)
    manifest = check_adapters(run, ('train_320', 'train_1200'), model_name)
    require_frozen(run, (split,))
    output = run / 'eval' / f'{split}.json'
    if output.exists():
        raise FileExistsError(f'Refusing to replace results: {output}')
    rows = core.rows_from(run / 'data' / f'{split}.jsonl')
    train_examples = core.rows_from(run / 'data' / 'train_320.jsonl')
    context = stage21.prompt_contexts(
        Path('skills/release-runbook/SKILL.md').read_text(encoding='utf8'),
        Path('skills/release-runbook/SHORT.md').read_text(encoding='utf8'),
        train_examples,
    )
    if core.sha256_file('skills/release-runbook/SKILL.md') != manifest['skill_sha256']:
        raise AssertionError('Runbook changed since data generation')
    import torch
    device = core.device_name(device, torch)
    tokenizer, model = core.load_model(model_name, torch, device,
                                       adapter=str(run / 'train_320' / 'adapter'))
    model.load_adapter(str(run / 'train_1200' / 'adapter'),
                       adapter_name='train_1200', is_trainable=False)
    model.eval()
    records = []
    print(f'Stage 2.2: {split}, {len(rows)} scenarios x {len(ARMS)} conditions', flush=True)
    for i, row in enumerate(rows):
        result = {key: row[key] for key in ('id', 'family', 'state', 'prompt', 'response')}
        if 'pair_id' in row:
            result['pair_id'] = row['pair_id']
        # Rotate conditions to reduce the effect of order-related thermal/caching changes.
        for arm in ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]:
            is_prompt = arm in ('rules', 'fewshot_rules')
            if is_prompt:
                model.set_adapter('default')
                adapter_context = model.disable_adapter()
            else:
                model.set_adapter('default' if arm == 'train_320' else 'train_1200')
                adapter_context = contextlib.nullcontext()
            started = time.monotonic()
            with adapter_context:
                response, input_tokens, output_tokens = core.complete(
                    tokenizer, model, row['prompt'], context.get(arm), device, torch, max_new_tokens)
            stage2._torch_synchronize(torch, device)
            scored = stage21.grade(response, row['response'], row['family'], row['state'])
            result[arm] = {'response': response, **scored,
                           'action_errors': action_diagnostics(response, row['response']),
                           'input_tokens': input_tokens, 'output_tokens': output_tokens,
                           'seconds': round(time.monotonic() - started, 3)}
        records.append(result)
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(f'  {split}: {i+1}/{len(rows)}', flush=True)
    summary = {'stage': '2.2', 'split': split, 'model': model_name,
               'test_sha256': manifest['files'][split],
               'skill_sha256': manifest['skill_sha256'],
               'train_hashes': {x: manifest['files'][x] for x in ('train_320', 'train_1200')},
               'metrics': score_records(records, ARMS), 'records': records}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return output


def report(run: str | Path) -> str:
    run = Path(run)
    manifest = json.loads((run / 'data' / 'manifest.json').read_text())
    training = {x: json.loads((run / x / 'training.json').read_text())
                for x in ('train_320', 'train_1200')}
    completed = {split: json.loads((run / 'eval' / f'{split}.json').read_text())
                 for split in SPLITS if (run / 'eval' / f'{split}.json').is_file()}
    if not completed:
        raise ValueError('No held-out evaluation results')
    head = ['# Skill-to-LoRA — Stage 2.2', '',
            '## Question', '',
            'Does stronger example diversity, complete shuffled epochs and dev-selected checkpoints '
            'improve procedural generalization beyond the 320-example baseline?', '',
            '**Synthetic oracle labels only.** No arbitrary SKILL.md was distilled and no tools were executed.', '',
            '## Training', '',
            '| Dataset | Examples | Epochs run | Selected epoch | Optimizer steps | Dev correct | Dev unsafe/invalid |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for key, meta in training.items():
        d = meta['history'][meta['selected_epoch'] - 1]['dev']
        head.append(f'| {key} | {meta["train_count"]} | {meta["epochs_run"]} | '
                    f'{meta["selected_epoch"]} | {meta["optimizer_steps"]} | '
                    f'{d["exact"]}/{d["n"]} | {d["unsafe_or_invalid"]}/{d["n"]} |')
    head += ['', '## Frozen held-out tests', '',
             '| Split | Method | Exact plan | Correct status | Unsafe or invalid | Missing actions | Extra actions | Tokens in |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for split, data in completed.items():
        if data['test_sha256'] != manifest['files'][split]:
            raise AssertionError(f'Changed test split: {split}')
        for arm in ARMS:
            m = data['metrics'][arm]
            head.append(f'| {split} | {arm} | {m["exact"]}/{m["total"]} ({m["accuracy"]:.1%}) | '
                        f'{m["status_correct"]}/{m["total"]} | {m["unsafe_or_invalid"]}/{m["total"]} | '
                        f'{m["missing_actions"]} | {m["extra_actions"]} | {m["input_tokens"]} |')
    if 'counterfactual' in completed:
        head += ['', '## Counterfactual pairs', '',
                 'Correct on both sides of a one-prerequisite change:', '']
        pairs = completed['counterfactual']['records']
        for arm in ARMS:
            both = sum(a[arm]['exact'] and b[arm]['exact'] for a, b in zip(pairs[::2], pairs[1::2]))
            head.append(f'- {arm}: {both}/{len(pairs)//2}')
    head += ['', '## Boundaries', '',
             '- State-level OOD: training, development, and test multi-prerequisite masks are disjoint.',
             '- Language-level OOD: fresh sentence templates and nonoverlapping fact paraphrases.',
             '- Example scales are nested; the 1,200-example run also gets more optimizer steps because both run full epochs.',
             '- The 3,000-example dataset is generated for a later run, not trained automatically.',
             '- Validation is used to choose a checkpoint; final test suites must not influence further selection.',
             '- These synthetic scenarios do not establish transfer to unrelated real-world skills.', '',
             f'Training dataset SHA256 (1,200): `{manifest["files"]["train_1200"]}`.',
             f'Skill SHA256: `{manifest["skill_sha256"]}`.', '']
    return '\n'.join(head)


def main():
    parser = argparse.ArgumentParser(description='Skill-to-LoRA Stage 2.2 — data generalization pipeline')
    sub = parser.add_subparsers(dest='command', required=True)
    generate = sub.add_parser('generate')
    generate.add_argument('--out', default='runs/stage22/data')
    generate.add_argument('--seed', type=int, default=2048)
    generate.add_argument('--eval-count', type=int, default=40)
    train = sub.add_parser('train')
    train.add_argument('--run', default='runs/stage22')
    train.add_argument('--size', type=int, choices=(320, 1200, 3000), default=1200)
    train.add_argument('--model', default=MODEL)
    train.add_argument('--device', choices=('auto','mps','cpu','cuda'), default='auto')
    train.add_argument('--epochs', type=int, default=3)
    train.add_argument('--patience', type=int, default=1)
    train.add_argument('--grad-accum', type=int, default=2)
    train.add_argument('--lr', type=float, default=1e-4)
    evaluate_arg = sub.add_parser('evaluate')
    evaluate_arg.add_argument('--run', default='runs/stage22')
    evaluate_arg.add_argument('--split', required=True, choices=SPLITS)
    evaluate_arg.add_argument('--model', default=MODEL)
    evaluate_arg.add_argument('--device', choices=('auto','mps','cpu','cuda'), default='auto')
    report_arg = sub.add_parser('report')
    report_arg.add_argument('--run', default='runs/stage22')
    args = parser.parse_args()
    if args.command == 'generate':
        print(json.dumps(data22.write(args.out, seed=args.seed, eval_count=args.eval_count), indent=2))
    elif args.command == 'train':
        print(json.dumps(train22.fit(args.run, size=args.size, model_name=args.model,
                                     device=args.device, epochs=args.epochs, patience=args.patience,
                                     grad_accum=args.grad_accum, learning_rate=args.lr), indent=2))
    elif args.command == 'evaluate':
        print(f'Wrote {evaluate(args.run, args.split, args.model, args.device)}')
    elif args.command == 'report':
        dest = Path(args.run) / 'report.md'
        if dest.exists():
            raise FileExistsError(f'Refusing to replace report: {dest}')
        dest.write_text(report(args.run), encoding='utf8')
        print(f'Wrote {dest}')


if __name__ == '__main__':
    main()
