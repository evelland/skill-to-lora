# Stage 3.1 source handoff and integration boundary

**Status (PR #5):** The original Stage 2, 2.1, 2.2, 2.3, 3 and 3.1 Python research modules, shell scripts, offline tests, and original `release-runbook` and `patch-review` fixtures have now been imported on `feature/stage31-source-handoff`. They are **not in main until this PR is merged**. Existing `skill2lora/core.py`, platform API, web app, and original demo have not been replaced.

The existing localhost website still invokes `core.distill` with manually uploaded prompts. **It does not invoke the Stage 3.1 pipeline.** The static Vercel deployment does not run models. The original Stage 3.1 research CLI is separate.

## Check the imported code without billable calls

```bash
python -m unittest discover -s tests -v
python -m skill2lora.stage3 --help
python -m skill2lora.stage31 --help
python -m skill2lora.platform.stage31_intake --help
```

GitHub CI uses Python 3.11 without model dependencies. The tests mock model inference, judge calls, and local workers; they do **not** verify real cloud model access, MPS training, teacher quality, or a full live Stage 3.1 run. Actual training and local inference require the optional `teacher` dependencies; cloud Stage 3/3.1 generation requires an explicit `OPENAI_API_KEY`, model availability, and a budget.

## Actual Stage 3/3.1 research workflow

Read `scripts/stage3.sh` and `scripts/stage31.sh` for the exact command sequences. They include user approval pauses and do not start training in Stage 3.1. In brief:

1. `stage3 analyze`: extract source-grounded rules into `plan.json`, then manually review.
2. `stage31 dimensions`: derive dimensions and universal rule references, then manually review.
3. `stage31 propose`: create coverage-aware scenarios and controlled counterfactual pairs.
4. `stage3 demonstrate` and `stage3 verify`: generate candidate answers and model-judge checks.
5. `stage31 verify-pairs` and `stage31 screen`: perform the pair-specific judgment and deterministic quality screen.
6. `stage31 audit` and `stage3 review-template`: inspect coverage and prepare explicit human review.

The `Stage 3.1` dimensions reference hotfix is included in the imported source. Model-judge agreement is **not** human approval or independent ground truth. A real live-model smoke run of this merged source has not been run in GitHub CI.

## Optional read-only dataset intake check

Once a genuine Stage 3.1 run exists, inspect its artifact provenance with:

```bash
python -m skill2lora.platform.stage31_intake \
    --checked runs/stage31/checked.jsonl \
    --plan runs/stage3/plan.json
```

Use the actual paths for the matching run. This check rejects malformed IDs, missing responses, mismatched hashes and rule references, invalid verifier flags, and false human approvals; it warns on incomplete counterfactual pairs. It does not generate data, execute the verifier, or certify semantic correctness. Full Stage 3.1 quality and coverage accounting is in `stage31 audit`.

## Reimporting original research files (if necessary)

`scripts/import_stage31.py` accepts a trusted local directory or ZIP and uses a narrow allowlist covering the original modules, research tests, scripts, `generalization.py`, and both runbook fixtures. **Its default mode is read-only** and it refuses to overwrite differing files unless `--replace` is explicitly provided.

```bash
python scripts/import_stage31.py ~/Downloads/skill-to-lora
# Only after inspecting the dry-run output:
python scripts/import_stage31.py ~/Downloads/skill-to-lora --apply
```

Do not overwrite `core.py` or platform code with an older archived copy. Never commit `runs/`, adapters or API credentials. The import and existing experiments are preserved on this PR.

## Remaining integration work (Issue #4)

The following are **not implemented** in the local website:

- A bounded Stage 3.1 job adapter running `plan → dimensions → scenarios → demonstrate → verify → screen` in an isolated worker.
- Phase-specific progress and approval gates for the plan and dimensions.
- Durable and resumable jobs with model/token budgets and cost confirmation.
- Automatic import of checked/screened candidates into the web review queue, with provenance and counterfactual grouping preserved.
- Independent held-out agent-task evaluation and authenticated hosted jobs.

Keep PR #5 separate from the later UI/backend integration PR until its interface is designed and validated. Localhost is not a production authorization boundary for an internet-facing service.
