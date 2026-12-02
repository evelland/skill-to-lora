"""Training and evaluation core. Dependencies loaded lazily for offline tests."""
from __future__ import annotations
import contextlib
import hashlib
import json
import random
import time
from pathlib import Path

SYSTEM = "You are a precise assistant. Follow the user's instruction. When a task requests JSON, output only JSON."


def rows_from(path, require_response=True):
    items = [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines() if x.strip()]
    if not items:
        raise ValueError(f"Empty input: {path}")
    if any(not isinstance(x.get("prompt"), str) or not x["prompt"].strip() for x in items):
        raise ValueError("All rows need a nonempty prompt string")
    if require_response and any(not isinstance(x.get("response"), str) for x in items):
        raise ValueError("Training and evaluation rows require string response labels")
    ids = [x.get("id", i) for i, x in enumerate(items)]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate record IDs")
    return items


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_json_equal(prediction, expected):
    """No JSON fences, prefatory text, or extra keys allowed."""
    try:
        p = json.loads(prediction.strip())
        e = json.loads(expected.strip())
        return isinstance(p, dict) and p == e
    except (ValueError, TypeError):
        return False


def make_messages(prompt, skill=None):
    system = SYSTEM if skill is None else SYSTEM + "\n\nApply this skill exactly:\n" + skill
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def rendered_prompt(tokenizer, prompt, skill=None):
    return tokenizer.apply_chat_template(
        make_messages(prompt, skill), tokenize=True, add_generation_prompt=True)


def encode_example(tokenizer, prompt, response, max_length=512):
    prompt_ids = rendered_prompt(tokenizer, prompt)
    answer_ids = tokenizer.encode(response, add_special_tokens=False)
    end = tokenizer.eos_token_id
    if end is None:
        raise ValueError("Tokenizer must define eos_token_id")
    tokens = prompt_ids + answer_ids + [end]
    if len(tokens) > max_length:
        raise ValueError(f"Example is {len(tokens)} tokens; max_length={max_length}")
    labels = [-100] * len(prompt_ids) + answer_ids + [end]
    assert len(tokens) == len(labels) and any(v != -100 for v in labels)
    return tokens, labels


def device_name(choice, torch):
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if choice == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available; use --device cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; use --device cpu")
    return choice


def load_model(model_name, torch, device, adapter=None, training=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    tok = AutoTokenizer.from_pretrained(model_name)
    base = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32, attn_implementation="eager")
    base.config.use_cache = not training
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    elif training:
        cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                         task_type=TaskType.CAUSAL_LM, target_modules=["q_proj", "v_proj"])
        model = get_peft_model(base, cfg)
    else:
        model = base
    model.to(device)
    return tok, model


def train(data, model_name, output, device="auto", seed=42, steps=60,
          learning_rate=2e-4, grad_accum=4, max_length=512):
    import torch
    if min(steps, grad_accum, max_length) <= 0:
        raise ValueError("Invalid training steps, accumulation, or max length")
    rows = rows_from(data)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite adapter: {output}")
    random.seed(seed)
    torch.manual_seed(seed)
    device = device_name(device, torch)
    tokenizer, model = load_model(model_name, torch, device, training=True)
    encoded = [encode_example(tokenizer, r["prompt"], r["response"], max_length)
               for r in rows]
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=learning_rate)
    rng = random.Random(seed)
    losses = []
    start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    for step in range(steps):
        step_loss = 0.0
        for _ in range(grad_accum):
            ids, labels = encoded[rng.randrange(len(encoded))]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            targets = torch.tensor([labels], dtype=torch.long, device=device)
            loss = model(input_ids=inp, labels=targets).loss
            (loss / grad_accum).backward()
            step_loss += float(loss.detach().item()) / grad_accum
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(round(step_loss, 5))
        if (step + 1) % 10 == 0 or step == steps - 1:
            print(f"step {step + 1}/{steps}: loss={step_loss:.4f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    metadata = {"model": model_name, "train_data_sha256": sha256_file(data),
                "train_count": len(rows), "steps": steps, "grad_accum": grad_accum,
                "learning_rate": learning_rate, "seed": seed, "device": device,
                "seconds": round(time.monotonic() - start, 2),
                "loss_first": losses[0], "loss_last": losses[-1],
                "method": "LoRA response-only supervised next-token objective"}
    (output / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def complete(tokenizer, model, prompt, skill, device, torch, max_new_tokens):
    ids = rendered_prompt(tokenizer, prompt, skill)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp),
                             max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(out[0, inp.shape[-1]:], skip_special_tokens=True).strip()
    return response, len(ids), int(out.shape[-1] - inp.shape[-1])


def summarize_records(records):
    result = {}
    for arm in ("base", "full_skill", "adapter"):
        scored = [r[arm] for r in records]
        result[arm] = {
            "exact_json": sum(x["correct"] for x in scored),
            "total": len(scored),
            "accuracy": round(sum(x["correct"] for x in scored) / len(scored), 5),
            "input_tokens": sum(x["input_tokens"] for x in scored),
            "output_tokens": sum(x["output_tokens"] for x in scored),
            "seconds": round(sum(x["seconds"] for x in scored), 3),
        }
    return result


def evaluate(test, skill_file, model_name, adapter, output, device="auto", max_new_tokens=96):
    import torch
    data = rows_from(test)
    skill = Path(skill_file).read_text(encoding="utf8")
    device = device_name(device, torch)
    tokenizer, model = load_model(model_name, torch, device, adapter=adapter)
    model.eval()
    result_rows = []
    for i, r in enumerate(data, 1):
        arms = {}
        for arm in ("base", "full_skill", "adapter"):
            t0 = time.monotonic()
            disabled = arm != "adapter"
            ctx = model.disable_adapter() if disabled else contextlib.nullcontext()
            with ctx:
                response, in_tok, out_tok = complete(
                    tokenizer, model, r["prompt"], skill if arm == "full_skill" else None,
                    device, torch, max_new_tokens)
            arms[arm] = {"response": response, "correct": strict_json_equal(response, r["response"]),
                         "input_tokens": in_tok, "output_tokens": out_tok,
                         "seconds": time.monotonic() - t0}
        result_rows.append({"id": r.get("id", i), "family": r.get("family"),
                            "expected": r["response"], "prompt": r["prompt"], **arms})
        if i % 10 == 0 or i == len(data):
            print(f"evaluated {i}/{len(data)}", flush=True)
    summary = summarize_records(result_rows)
    report = {"model": model_name, "adapter": str(adapter), "test_sha256": sha256_file(test),
              "skill_sha256": sha256_file(skill_file), "metrics": summary,
              "caveat": "Synthetic task labels; matched exact-JSON metric; not evidence of general skill compilation.",
              "rows": result_rows}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {output}")
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def distill(prompts, skill_file, model_name, output, device="auto", max_new_tokens=96):
    """For other SKILL.md files: label user-supplied prompt examples with a skill-guided teacher.

    These labels are unverified model generations, NOT ground truth. Hold out
    separate prompts and validate downstream independently before making claims.
    """
    import torch
    items = rows_from(prompts, require_response=False)
    skill = Path(skill_file).read_text(encoding="utf8")
    device = device_name(device, torch)
    tok, model = load_model(model_name, torch, device)
    model.eval()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite data: {output}")
    labelled = []
    for i, item in enumerate(items):
        response, _, _ = complete(tok, model, item["prompt"], skill, device, torch, max_new_tokens)
        if not response:
            raise RuntimeError(f"Empty teacher response at {i}")
        labelled.append({"id": item.get("id", i), "prompt": item["prompt"],
                         "response": response, "source": "unverified_skill_guided_teacher"})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labelled))
    return len(labelled)


def markdown_report(report):
    """Human-readable summary; never call a syntactic smoke test a skill result."""
    m = report["metrics"]
    lines = [
        "# Skill-to-LoRA evaluation", "",
        f"Base model: `{report['model']}`",
        f"Adapter: `{report['adapter']}`", "",
        "| Inference condition | Exact JSON | Accuracy | Input tokens | Output tokens | Elapsed seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, title in (("base", "Base, no skill"), ("full_skill", "Base + full SKILL.md"), ("adapter", "LoRA, no skill text")):
        r = m[arm]
        lines.append(
            f"| {title} | {r['exact_json']}/{r['total']} | "
            f"{100*r['accuracy']:.1f}% | {r['input_tokens']} | "
            f"{r['output_tokens']} | {r['seconds']:.1f} |")
    lines.extend(["", "## Interpretation", "",
        "The adapter wins only if its held-out task quality is comparable to or "
        "better than the full-skill baseline at lower recurring inference cost.",
        "This synthetic demo is not evidence of general SWE-agent skill transfer.",
        "Elapsed seconds are device-specific; full economics require adding training and serving costs.",
        "", f"Source test SHA256: `{report['test_sha256']}`",
        f"Skill SHA256: `{report['skill_sha256']}`", ""])
    return "\n".join(lines)
