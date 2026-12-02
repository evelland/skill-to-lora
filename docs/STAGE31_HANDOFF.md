# Stage 3.1 source handoff and intake (draft)

This is the **first, non-destructive integration step** after PR #3. The actual Stage 3/3.1 generator and independent verifier are in the earlier local research checkout/archives; they are **not** in the canonical GitHub repository yet.

Do not substitute `core.distill` for Stage 3.1 or invent `verifier.passed`. The existing web data tab can already import the real `checked.jsonl` / `screened.jsonl` files.

## Import the actual implementation, not a rewrite

The source most recently used for research was `~/Downloads/skill-to-lora` and an archived `skill-to-lora-stage31-reference-fix.zip`. The latter addressed Stage 3.1 dimensions' `universal_requirements` references to plan rule IDs.

From your canonical `skill-to-lora-platform` checkout on this feature branch:

```bash
# Inspect without changing files:
python scripts/import_stage31.py ~/Downloads/skill-to-lora

# After reviewing source paths, copy only recognized research source and tests:
python scripts/import_stage31.py ~/Downloads/skill-to-lora --apply

# Or, if using the corrected archive:
python scripts/import_stage31.py ~/Downloads/skill-to-lora-stage31-reference-fix.zip
python scripts/import_stage31.py ~/Downloads/skill-to-lora-stage31-reference-fix.zip --apply

# Before continuing, check the actual imported CLI implementation:
python -m skill2lora.stage31 --help
python -m unittest discover -s tests -v
git status --short
```

The importer is **dry-run by default**, refuses changes to existing differing files, and does not copy datasets, secrets or adapters. It also includes `skill2lora/generalization.py`, required by `data22.py` and the Stage 2.2/2.3 tests, and the **original** `skills/release-runbook/SKILL.md` and `skills/release-runbook/SHORT.md` fixtures, required by the Stage 2.1/2.2/2.3 research tests. Do not substitute a newly written skill: its original content is hashed and used in the experiments. If source imports fail, confirm the original research checkout contains every referenced internal helper before running any models. If importing both the original archive and a later hotfix, compare differences first. Only use `--replace` with `--apply` after checking the diff. In particular, do not overwrite `skill2lora/core.py`, `platform/api.py` or working experiments.

All Stage 3.1 execution flags, prompt templates, dimensions schema, verifier logic and budgets must be read from **the imported sources** before wiring an HTTP workflow. Do not guess their signatures.

## Inspect the verified data contract

The actual Stage 3 output format includes `plan.json` rules with IDs, and `checked.jsonl` rows with `id`, `prompt`, `response`, `plan_sha256`, `skill_sha256`, `rule_ids`, `origin_group`, `pair_tag`, `bucket` and `verifier.passed`. Stage 3.1 may add fields; extra provenance is preserved, not stripped.

```bash
python -m skill2lora.platform.stage31_intake \\
    --checked runs/stage31/checked.jsonl \\
    --plan runs/stage3/plan.json
```

This **read-only** inspection validates unique IDs, sample structure, plan and skill hashes, rule references, verifier status and pair counts. It reports coverage by bucket, actual machine-check status, and incomplete pair warnings. It neither runs the verifier nor promotes machine checks into human approval. If your Stage 3.1 run writes its plan elsewhere, pass that actual file; don't reuse unrelated runs' plans.

## Next changes in this PR

After the true local files are imported and tests pass:

1. Verify `stage31.py`, `stage31_data.py`, `stage3.py` and their dependencies and exact CLI signatures.
2. Extend the existing **isolated localhost worker** with a Stage 3.1 mode: plan → dimensions → approved dimensions → scenarios → teacher → verifier → quality screen.
3. Return the real `checked.jsonl`, `pairs_checked.jsonl`, `audit.md` and review-ready rows, preserving parent group and counterfactual pair boundaries.
4. Add job progress and pause gates; avoid training from unreviewed labels.
5. Run an independent held-out evaluation. Cloud/Vercel production requires a separate authenticated job service.

The PR stays **draft** until the original source and a real run are integrated.
