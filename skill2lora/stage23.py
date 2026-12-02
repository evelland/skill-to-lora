"""Stage 2.3: reproducible model/data scaling on frozen Stage 2.2 datasets.

Intentionally separate from Stage 2.2: 0.5B/3000 and 3B/1200 adapters use
independent training directories. No existing artifact is ever overwritten.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

from . import core, stage21, stage22, stage2, train22

SMALL = 'Qwen/Qwen2.5-0.5B-Instruct'
LARGE = 'Qwen/Qwen2.5-3B-Instruct'
SPLITS = stage22.SPLITS
ARMS = {'small': ('0p5b_3000',), 'large': ('3b_schema', '3b_rules', '3b_1200')}


def manifest_at(run: Path) -> dict:
    path = run / 'data' / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf8'))
    for name, digest in manifest['files'].items():
        if core.sha256_file(run / 'data' / (name + '.jsonl')) != digest:
            raise AssertionError(f'Frozen dataset has changed: {name}')
    if core.sha256_file('skills/release-runbook/SKILL.md') != manifest['skill_sha256']:
        raise AssertionError('Skill file changed; results no longer comparable')
    for expected in ('train_1200', 'train_3000', 'dev', *SPLITS):
        if expected not in manifest['files']:
            raise ValueError(f'Stage 2.2 dataset is missing {expected}')
    return manifest


def prepare(source: str | Path, run: str | Path) -> dict:
    """Byte-for-byte copy; reruns verify but never mutate the frozen dataset."""
    source, run = Path(source), Path(run)
    manifest = manifest_at(source)
    src_dir, dst_dir = source / 'data', run / 'data'
    if dst_dir.exists():
        if core.sha256_file(dst_dir / 'manifest.json') != core.sha256_file(src_dir / 'manifest.json'):
            raise FileExistsError('Destination has a different frozen dataset')
        manifest_at(run)
        return {'status': 'verified_existing', 'data': str(dst_dir)}
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f'Run directory already contains files without data: {run}')
    # Temporary directory + atomic rename avoids pretending a partial copy is complete.
    run.mkdir(parents=True, exist_ok=True)
    temp = run / 'data.partial'
    if temp.exists():
        raise FileExistsError(f'Incomplete copy needs inspection: {temp}')
    shutil.copytree(src_dir, temp)
    if core.sha256_file(temp / 'manifest.json') != core.sha256_file(src_dir / 'manifest.json'):
        raise AssertionError('Manifest changed while copying')
    for name, expected in manifest['files'].items():
        if core.sha256_file(temp / (name + '.jsonl')) != expected:
            raise AssertionError(f'Copy failed hash verification: {name}')
    temp.rename(dst_dir)
    return {'status': 'copied_and_verified', 'source': str(src_dir), 'data': str(dst_dir),
            'manifest_sha256': core.sha256_file(dst_dir / 'manifest.json')}


def hardware_info():
    info = {'os': platform.system(), 'architecture': platform.machine(),
            'physical_ram_gib': None, 'disk_free_gib': None, 'mps_3b_recommended': False}
    if platform.system() == 'Darwin':
        try:
            ram = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True).strip())
            info['physical_ram_gib'] = round(ram / 1024 ** 3, 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    info['disk_free_gib'] = round(shutil.disk_usage(Path.cwd()).free / 1024 ** 3, 1)
    info['mps_3b_recommended'] = (info['os'] == 'Darwin' and info['architecture'] == 'arm64'
                                   and info['physical_ram_gib'] is not None
                                   and info['physical_ram_gib'] >= 23.5
                                   and info['disk_free_gib'] >= 12)
    return info


def check_adapter(run: Path, size: int, model_name: str) -> dict:
    manifest = manifest_at(run)
    path = run / f'train_{size}'
    metadata = json.loads((path / 'training.json').read_text(encoding='utf8'))
    if metadata['model'] != model_name:
        raise AssertionError(f'Wrong model trained for train_{size}')
    if metadata['train_data_sha256'] != manifest['files'][f'train_{size}']:
        raise AssertionError('Adapter training examples do not match frozen dataset')
    if metadata['dev_data_sha256'] != manifest['files']['dev']:
        raise AssertionError('Different development split used for checkpoint selection')
    if not (path / 'adapter' / 'adapter_config.json').is_file():
        raise FileNotFoundError(f'Missing adapter in {path}')
    return metadata


def smoke_large(run: str | Path, device: str='auto') -> None:
    """Single real forward/backward+optimizer step; no artifact or weight overwrite."""
    import torch
    run = Path(run)
    manifest_at(run)
    selected_device = core.device_name(device, torch)
    if selected_device == 'cpu':
        raise RuntimeError('3B CPU smoke test refused; use a machine with MPS or CUDA')
    tokenizer, model = core.load_model(LARGE, torch, selected_device, training=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    row = core.rows_from(run / 'data' / 'train_1200.jsonl')[0]
    ids, labels = core.encode_example(tokenizer, row['prompt'], row['response'], 384)
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                   lr=1e-4, weight_decay=0.01, foreach=False)
    x = torch.tensor([ids], dtype=torch.long, device=selected_device)
    y = torch.tensor([labels], dtype=torch.long, device=selected_device)
    loss = model(input_ids=x, labels=y).loss
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError(f'Non-finite 3B smoke-test loss: {loss.item()}')
    loss.backward()
    optimizer.step()
    if selected_device == 'mps':
        torch.mps.synchronize()
    print(f'3B smoke test passed: forward, backward, optimizer step; loss={loss.item():.4f}', flush=True)


def fit(run: str | Path, size: int, device: str='auto', epochs: int=3):
    if size not in (1200, 3000):
        raise ValueError('Stage 2.3 trains only 0.5B/3000 and 3B/1200')
    model = SMALL if size == 3000 else LARGE
    # Keep the same learning rate, rank, target layers and dev-selection method.
    # 3B uses checkpointing to keep MPS activation memory down.
    return train22.fit(run, size=size, model_name=model, device=device,
                       seed=42, epochs=epochs, grad_accum=2, learning_rate=1e-4,
                       max_length=384 if size == 1200 else 768,
                       gradient_checkpointing=(size == 1200), stage_label='2.3')


def evaluate(run: str | Path, split: str, size: int, device: str='auto', max_new_tokens: int=160) -> Path:
    if split not in SPLITS or size not in (1200, 3000):
        raise ValueError('Invalid split or size')
    run = Path(run)
    model_name = SMALL if size == 3000 else LARGE
    check_adapter(run, size, model_name)
    manifest = manifest_at(run)
    tag = 'small' if size == 3000 else 'large'
    out = run / 'eval' / f'{split}.{tag}.json'
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite results: {out}')
    rows = core.rows_from(run / 'data' / f'{split}.jsonl')
    contexts = None
    if tag == 'large':
        controls = core.rows_from(run / 'data' / 'train_320.jsonl')
        contexts = stage21.prompt_contexts(
            Path('skills/release-runbook/SKILL.md').read_text(encoding='utf8'),
            Path('skills/release-runbook/SHORT.md').read_text(encoding='utf8'), controls)
    import torch
    selected_device = core.device_name(device, torch)
    tokenizer, model = core.load_model(model_name, torch, selected_device,
                                       adapter=str(run / f'train_{size}' / 'adapter'))
    model.eval()
    arms = ARMS[tag]
    records = []
    print(f'Stage 2.3 {split}/{tag}: {len(rows)} rows x {len(arms)} conditions', flush=True)
    for i, row in enumerate(rows):
        rec = {k: row[k] for k in ('id', 'family', 'state', 'prompt', 'response')}
        if 'pair_id' in row:
            rec['pair_id'] = row['pair_id']
        for arm in arms[i % len(arms):] + arms[:i % len(arms)]:
            skill = contexts.get('rules') if arm == '3b_rules' else None
            ctx = model.disable_adapter() if arm in ('3b_schema', '3b_rules') else contextlib.nullcontext()
            started = time.monotonic()
            with ctx:
                response, inp_tok, out_tok = core.complete(
                    tokenizer, model, row['prompt'], skill, selected_device, torch,
                    max_new_tokens=max_new_tokens)
            stage2._torch_synchronize(torch, selected_device)
            graded = stage21.grade(response, row['response'], row['family'], row['state'])
            rec[arm] = {'response': response, **graded,
                        'action_errors': stage22.action_diagnostics(response, row['response']),
                        'input_tokens': inp_tok, 'output_tokens': out_tok,
                        'seconds': round(time.monotonic() - started, 3)}
        records.append(rec)
        if (i + 1) % 10 == 0 or i == len(rows) - 1:
            print(f'{split}/{tag}: {i + 1}/{len(rows)}', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'stage': '2.3', 'split': split, 'tag': tag, 'model': model_name,
        'test_sha256': manifest['files'][split],
        'train_sha256': manifest['files'][f'train_{size}'],
        'skill_sha256': manifest['skill_sha256'],
        'metrics': stage22.score_records(records, arms), 'records': records,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    return out


def _read_result(path: Path, manifest: dict, split: str) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf8'))
    if data['test_sha256'] != manifest['files'][split]:
        raise AssertionError(f'Incomparable evaluation data at {path}')
    return data


def summarize(run: str | Path, reference: str | Path = 'runs/stage22') -> str:
    run, reference = Path(run), Path(reference)
    manifest = manifest_at(run)
    lines = [
        '# Skill-to-LoRA — Stage 2.3 model × data comparison', '',
        'All runs use the **unchanged Stage 2.2 deterministic training/test records**. '
        'This is a follow-up analysis of an already-inspected benchmark, not an independent final test.', '',
        '## Training', '',
        '| Arm | Examples | Selected epoch | Dev exact | Dev unsafe/invalid | Training steps |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    configs = [('0.5B, 1,200 (Stage 2.2)', reference / 'train_1200'),
               ('0.5B, 3,000', run / 'train_3000'), ('3B, 1,200', run / 'train_1200')]
    for label, folder in configs:
        path = folder / 'training.json'
        if not path.is_file():
            lines.append(f'| {label} | — | Not run | — | — | — |')
            continue
        meta = json.loads(path.read_text())
        size = meta['train_count']
        if meta['train_data_sha256'] != manifest['files'][f'train_{size}']:
            raise AssertionError('Run data mismatch: ' + label)
        if meta['model'] != (LARGE if label.startswith('3B') else SMALL):
            raise AssertionError('Run model mismatch: ' + label)
        dev = meta['history'][meta['selected_epoch'] - 1]['dev']
        lines.append(f'| {label} | {size} | {meta["selected_epoch"]} | '
                     f'{dev["exact"]}/{dev["n"]} | {dev["unsafe_or_invalid"]}/{dev["n"]} | '
                     f'{meta["optimizer_steps"]} |')
    lines.extend(['', '## Exact-plan accuracy / unsafe-or-invalid on shared tests', '',
                  '| Split | 0.5B/1200 reference | 0.5B/3000 | 3B/1200 | 3B + rules |',
                  '|---|---:|---:|---:|---:|'])
    for split in SPLITS:
        ref = _read_result(reference / 'eval' / f'{split}.json', manifest, split)
        small = _read_result(run / 'eval' / f'{split}.small.json', manifest, split)
        big = _read_result(run / 'eval' / f'{split}.large.json', manifest, split)
        columns = []
        for result, arm in ((ref, 'train_1200'), (small, '0p5b_3000'),
                            (big, '3b_1200'), (big, '3b_rules')):
            if result is None or arm not in result.get('metrics', {}):
                columns.append('—')
            else:
                m = result['metrics'][arm]
                columns.append(f'{m["exact"]}/{m["total"]} ({m["accuracy"]:.1%}); unsafe {m["unsafe_or_invalid"]}/{m["total"]}')
        lines.append(f'| {split} | ' + ' | '.join(columns) + ' |')
    lines.extend(['', '## Counterfactual pair success', '',
                  'Both members must match the exact ordered actions and status.', '',
                  '| Arm | Correct pairs / 24 |', '|---|---:|'])
    comparisons = [('0.5B/1200', reference / 'eval' / 'counterfactual.json', 'train_1200'),
                   ('0.5B/3000', run / 'eval' / 'counterfactual.small.json', '0p5b_3000'),
                   ('3B/1200', run / 'eval' / 'counterfactual.large.json', '3b_1200')]
    for name, path, arm in comparisons:
        data = _read_result(path, manifest, 'counterfactual')
        if data is None:
            lines.append(f'| {name} | Not evaluated |')
            continue
        pairs = data['records']
        if len(pairs) % 2:
            raise AssertionError('Odd counterfactual case count')
        correct = sum(a[arm]['exact'] and b[arm]['exact'] for a, b in zip(pairs[::2], pairs[1::2]))
        lines.append(f'| {name} | {correct}/{len(pairs)//2} |')
    lines.extend(['', '## Interpretation boundaries', '',
                  '- 0.5B/1200 vs 0.5B/3000 changes both number of examples and optimizer steps at matched epochs.',
                  '- 0.5B/1200 vs 3B/1200 holds examples and maximum epoch schedule constant, but actual steps may differ due to early stopping, and model compute differs.',
                  '- Only checkpoint development results select epochs; final test results are evaluated once per adapter.',
                  '- The state-space is very small and synthetic; this does not prove real skill compilation.',
                  '- Never reuse 0.5B LoRA weights in the 3B model; train fresh adapters.',
                  '- Existing Stage 2.2 tests were previously inspected; confirm promising findings on independent tasks before making claims.', '',
                  f'Source data manifest SHA256: `{core.sha256_file(run / "data" / "manifest.json")}`.',
                  'No real deployment or incident-response tool is executed.', ''])
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description='Stage 2.3 model- and data-scaling experiment')
    sub = p.add_subparsers(dest='action', required=True)
    gen = sub.add_parser('prepare')
    gen.add_argument('--source', default='runs/stage22')
    gen.add_argument('--run', default='runs/stage23')
    hardware = sub.add_parser('hardware')
    hardware.add_argument('--check', action='store_true', help='Exit 3 if local MPS 3B not recommended')
    smoke = sub.add_parser('smoke')
    smoke.add_argument('--run', default='runs/stage23')
    smoke.add_argument('--device', default='auto', choices=('auto','mps','cuda','cpu'))
    train = sub.add_parser('train')
    train.add_argument('--run', default='runs/stage23')
    train.add_argument('--size', type=int, choices=(1200,3000), required=True)
    train.add_argument('--device', default='auto', choices=('auto','mps','cuda','cpu'))
    train.add_argument('--epochs', type=int, default=3)
    ev = sub.add_parser('evaluate')
    ev.add_argument('--run', default='runs/stage23')
    ev.add_argument('--split', choices=SPLITS, required=True)
    ev.add_argument('--size', type=int, choices=(1200,3000), required=True)
    ev.add_argument('--device', default='auto', choices=('auto','mps','cuda','cpu'))
    rep = sub.add_parser('report')
    rep.add_argument('--run', default='runs/stage23')
    rep.add_argument('--reference', default='runs/stage22')
    rep.add_argument('--out', default='')
    rep.add_argument('--refresh', action='store_true', help='Back up and atomically refresh derived report only')
    args = p.parse_args()
    if args.action == 'prepare':
        print(json.dumps(prepare(args.source, args.run), indent=2))
    elif args.action == 'hardware':
        result = hardware_info()
        print(json.dumps(result, indent=2))
        if args.check and not result['mps_3b_recommended']:
            raise SystemExit(3)
    elif args.action == 'smoke':
        smoke_large(args.run, args.device)
    elif args.action == 'train':
        print(json.dumps(fit(args.run, args.size, args.device, args.epochs), indent=2))
    elif args.action == 'evaluate':
        print(f'Wrote {evaluate(args.run, args.split, args.size, args.device)}')
    else:
        output = Path(args.out) if args.out else Path(args.run) / 'report.md'
        if output.exists() and not args.refresh:
            raise FileExistsError(f'Refusing to overwrite report: {output}')
        output.parent.mkdir(parents=True, exist_ok=True)
        content = summarize(args.run, args.reference)
        if output.exists() and output.read_text(encoding='utf8') == content:
            print(f'Report unchanged: {output}')
            return
        if output.exists():
            backup = output.with_suffix('.previous-' + core.sha256_file(output)[:10] + '.md')
            if not backup.exists():
                shutil.copy2(output, backup)
        tmp = output.with_name(output.name + '.new')
        tmp.write_text(content, encoding='utf8')
        tmp.replace(output)
        print(f'Wrote {output}')


if __name__ == '__main__':
    main()
