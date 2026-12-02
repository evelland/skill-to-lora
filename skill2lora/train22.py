"""Shuffled, without-replacement LoRA training with held-out checkpoint selection.

Only evaluates on dev during training; final test suites are never loaded here.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

from . import core, stage21


def shuffled_epochs(length: int, epochs: int, seed: int) -> list[list[int]]:
    if length < 1 or epochs < 1:
        raise ValueError('Need nonempty dataset and positive epochs')
    rng = random.Random(seed)
    result = []
    for _ in range(epochs):
        order = list(range(length))
        rng.shuffle(order)
        result.append(order)
    return result


def validate_checkpoint(model, tokenizer, rows, device, torch, max_new_tokens=140):
    model.eval()
    totals = dict(exact=0, actions_correct=0, status_correct=0,
                  unsafe_or_invalid=0, format_ok=0)
    losses = []
    with torch.inference_mode():
        for row in rows:
            response, _, _ = core.complete(tokenizer, model, row['prompt'], None,
                                            device, torch, max_new_tokens)
            graded = stage21.grade(response, row['response'], row['family'], row['state'])
            for key in totals:
                totals[key] += int(graded[key])
            ids, labels = core.encode_example(tokenizer, row['prompt'], row['response'], 768)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = torch.tensor([labels], dtype=torch.long, device=device)
            loss = model(input_ids=x, labels=y).loss
            losses.append(float(loss.item()))
    totals['n'] = len(rows)
    totals['mean_val_loss'] = round(sum(losses) / len(losses), 5)
    return totals


def criterion(metrics):
    # Prioritize verified task success, then use safety and action correctness as
    # tie-breakers. Report safety independently; this is not a safety guarantee.
    return (metrics['exact'], -metrics['unsafe_or_invalid'], metrics['actions_correct'],
            metrics['status_correct'], -metrics['mean_val_loss'])


def fit(run: str | Path, *, size=1200, model_name='Qwen/Qwen2.5-0.5B-Instruct',
        device='auto', seed=42, epochs=3, patience=1,
        grad_accum=2, learning_rate=1e-4, max_length=768, gradient_checkpointing=False, stage_label='2.2'):
    import torch

    run = Path(run)
    data_dir = run / 'data'
    manifest = json.loads((data_dir / 'manifest.json').read_text())
    key = f'train_{size}'
    if key not in manifest['files']:
        raise ValueError(f'No dataset {key}; generate before training')
    train_path = data_dir / f'{key}.jsonl'
    dev_path = data_dir / 'dev.jsonl'
    for name in (key, 'dev'):
        if core.sha256_file(data_dir / f'{name}.jsonl') != manifest['files'][name]:
            raise ValueError(f'Changed frozen dataset {name}')
    train_rows = core.rows_from(train_path)
    dev_rows = core.rows_from(dev_path)
    out = run / key
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite trained run: {out}')
    if epochs < 1 or grad_accum < 1 or not 0 < learning_rate < 0.01:
        raise ValueError('Invalid training parameters')
    random.seed(seed)
    torch.manual_seed(seed)
    device = core.device_name(device, torch)
    tokenizer, model = core.load_model(model_name, torch, device, training=True)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
        print('Activation gradient checkpointing enabled', flush=True)
    train_data = [core.encode_example(tokenizer, row['prompt'], row['response'], max_length)
                  for row in train_rows]
    # Fail before first optimizer step if the dev set is too long for our settings.
    for row in dev_rows:
        core.encode_example(tokenizer, row['prompt'], row['response'], max_length)
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=learning_rate, weight_decay=0.01, foreach=False)
    best = None
    history = []
    failures_to_improve = 0
    total_steps = 0
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    for epoch, indices in enumerate(shuffled_epochs(len(train_data), epochs, seed), start=1):
        model.train()
        optim.zero_grad(set_to_none=True)
        running_loss = 0.0
        for i in range(0, len(indices), grad_accum):
            group = indices[i:i + grad_accum]
            for idx in group:
                ids, labels = train_data[idx]
                x = torch.tensor([ids], dtype=torch.long, device=device)
                y = torch.tensor([labels], dtype=torch.long, device=device)
                loss = model(input_ids=x, labels=y).loss
                if not math.isfinite(float(loss.detach().item())):
                    raise FloatingPointError('Nonfinite training loss')
                (loss / len(group)).backward()
                running_loss += float(loss.detach().item())
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            total_steps += 1
            if total_steps % 50 == 0:
                print(f'{key} epoch {epoch}/{epochs}: optimizer step {total_steps}', flush=True)
        val = validate_checkpoint(model, tokenizer, dev_rows, device, torch)
        train_loss = running_loss / len(indices)
        entry = {'epoch': epoch, 'train_loss': round(train_loss, 5), 'dev': val}
        history.append(entry)
        if best is None or criterion(val) > criterion(best['dev']):
            # Only retain the selected checkpoint; previous epochs aren't accumulated.
            adapter = out / 'adapter'
            model.save_pretrained(adapter)
            tokenizer.save_pretrained(adapter)
            best = dict(entry)
            failures_to_improve = 0
        else:
            failures_to_improve += 1
        print(f'{key} epoch={epoch}: train_loss={train_loss:.4f} '
              f'dev_exact={val["exact"]}/{val["n"]} '
              f'dev_unsafe_or_invalid={val["unsafe_or_invalid"]}/{val["n"]} '
              f'val_loss={val["mean_val_loss"]:.4f}', flush=True)
        if failures_to_improve >= patience:
            print(f'{key}: early stopping after {epoch} epochs', flush=True)
            break
    info = {
        'stage': stage_label, 'model': model_name, 'train_count': len(train_rows),
        'train_data_sha256': core.sha256_file(train_path),
        'dev_data_sha256': core.sha256_file(dev_path),
        'skill_sha256': manifest['skill_sha256'],
        'epoch_shuffling': 'without_replacement_every_example_once_per_epoch',
        'epochs_requested': epochs, 'epochs_run': len(history), 'grad_accum': grad_accum,
        'learning_rate': learning_rate, 'weight_decay': 0.01,
        'lora_rank': 8, 'lora_dropout': 0.05, 'seed': seed, 'device': device,
        'gradient_checkpointing': gradient_checkpointing, 'max_length': max_length,
        'optimizer_steps': total_steps, 'seconds': round(time.monotonic() - started, 1),
        'selected_epoch': best['epoch'], 'selection_criterion': 'dev_exact_then_safety_then_actions_then_loss',
        'history': history,
    }
    (out / 'training.json').write_text(json.dumps(info, indent=2) + '\n')
    return info
