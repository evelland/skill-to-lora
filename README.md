# Skill-to-LoRA, minimal demo

**Compile a procedural `SKILL.md` into a small Qwen LoRA adapter, then measure whether it actually beats plain prompting.**

Inspired by [Zhang & Qi, *Skill-to-LoRA* (2026)](https://arxiv.org/abs/2606.16769). Independent educational implementation; not an official reproduction. No claims of improved performance until the real model-backed evaluation is run.

## What it does

The built-in demo uses an **inbox-triage skill**: route security/support/billing/general messages, set urgency and human escalation, and output exactly three JSON fields. The dataset generator supplies **known-answer synthetic labels** to make the first test deterministic. A generic teacher-distillation command also labels custom examples using the full text of any `SKILL.md`.

Each evaluation uses the same test cases and the same underlying model:

1. **No skill**: base model, no skill text.
2. **Full skill**: base model with complete `SKILL.md` in the system prompt.
3. **LoRA**: base model with fine-tuned adapter, **without skill text**.

Outputs include exact JSON task accuracy, model input/output token counts, wall time, and individual predictions. The adapter must be judged against the *full-skill* and *no-skill* baselines. We do not count training cost as inference savings.

## Publish as a new GitHub repo (one-time)

The supplied ZIP is a **new project** and does not include the old ModelGuard source. GitHub's connected integration cannot create repositories directly in this environment. After unpacking the ZIP, on a Mac with `gh` installed and authenticated (`brew install gh`, `gh auth login`), run:

```bash
bash scripts/publish.sh
```

This creates `evelland/skill-to-lora` as a **private** repository by default. To make it public, use `VISIBILITY=public bash scripts/publish.sh` instead. Publishing cannot be fully unattended without the one-time GitHub authentication.

## One-command, unattended run on an Apple Silicon Mac

From the repository root, run the following once; it sets up Python, runs offline tests, generates data, trains the adapter, compares the three baselines, and writes a Markdown report:

```bash
nohup caffeinate -dimsu bash scripts/demo.sh > skill2lora-run.log 2>&1 &
```

The command is specific to macOS (`caffeinate` prevents sleep). It uses the MPS device automatically when available, otherwise CPU. Check progress with `tail -f skill2lora-run.log`. Results appear in `runs/demo/report.md` and `runs/demo/comparison.json`. The first run downloads the model, so network access and disk space are required. Running it does not guarantee a successful accuracy result. For a pipeline-only smoke check, run `STEPS=2 RUN_DIR=runs/smoke bash scripts/demo.sh`.

## Run on an Apple Silicon Mac (individual steps)

Requires Python 3.10–3.12, enough available RAM for an unquantized 0.5B model, and internet access for initial model downloads.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v

# Offline preparation; no model downloads
python -m skill2lora generate-demo

# Actual LoRA training: downloads Qwen on first run
python -m skill2lora train --device mps --steps 60

# Before/after evaluation on held-out synthetic messages
python -m skill2lora evaluate --device mps

# Inspect results
python -c 'import json; print(json.dumps(json.load(open("runs/demo/comparison.json"))["metrics"], indent=2))'
```

**For a quick smoke test**, use `--steps 2 --out runs/smoke/adapter` on the training command, then specify `--adapter runs/smoke/adapter --out runs/smoke/comparison.json` for evaluation. This checks the machinery, **not** learned capability.

Use `--device auto` to select MPS/CUDA/CPU automatically. CPU will be much slower. The Qwen2.5-0.5B-Instruct default is intentionally small and already familiar to the original ModelGuard project.

Every output directory refuses to overwrite existing results. Use a fresh `--out` path for repeat experiments.

## Use your own skill

For a custom `SKILL.md`, supply a JSONL input set of **unlabelled** training prompts, e.g.:

```json
{"id":"train-001", "prompt":"Classify this request: ..."}
{"id":"train-002", "prompt":"Classify this other request: ..."}
```

Then run:

```bash
python -m skill2lora distill --skill path/to/SKILL.md --prompts my_train_prompts.jsonl --out runs/custom/train.jsonl --device mps
python -m skill2lora train --data runs/custom/train.jsonl --out runs/custom/adapter --device mps
```

`distill` uses the **same small local model as the teacher by default**, with skill text provided in the system prompt. For stronger demonstrations, use `--model` to choose a more capable teacher, then train the student with `--model` pointing to the smaller model you want to compile the skill into. Teacher outputs are *unverified*. They should be checked or filtered, and you must independently prepare held-out test cases with trusted expected responses.

Custom-skill evaluation currently assumes **strict JSON responses** and a held-out JSONL with `prompt`, `response`, and `id` fields. This is a narrow prototype, not a universal metric for arbitrary skills.

## What would make the demo interesting?

- On unseen examples, LoRA approaches or beats **full-skill** performance while reducing runtime prompt-token cost.
- Skill content is meaningfully procedural; it isn't merely memorizing a few lookup pairs.
- The adapter doesn't simply overfit examples or reduce output correctness.
- Training effort and evaluation are reproducible on a consumer computer.

If a condensed prompt performs just as well, or full-skill prompting is already better, **that is a useful negative result**. The next baseline should be a condensed-skill prompt rather than training more adapters.

## Limitations

- The included demo is synthetic and simple: it tests the pipeline, not general SWE-agent skill transfer.
- The current generic route needs user-supplied example prompts and independent labels for evaluation; it does not automatically synthesize arbitrary skill scenarios.
- Strict exact JSON matching is appropriate for the demo but inadequate for many multi-turn agent workflows.
- No GPU run was executed when this repo was authored. Model-backed performance is deliberately unclaimed.
- LoRA on 0.5B models may not learn all skill behaviors; memory and training time depend on hardware.

## Repo layout

```text
skill2lora/                 # generator + LoRA training/eval CLI
skills/inbox-triage/SKILL.md
tests/                      # offline correctness and leakage checks
.github/workflows/ci.yml     # free, offline PR checks
```

The implementation is intentionally dependency-light and has no dashboard, experiment database, autonomous agent orchestrator, or managed training service.
