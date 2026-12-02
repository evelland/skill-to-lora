# Bring local Stage 2–3.1 work into the canonical Skill-to-LoRA repository

## Important current boundary

The **published** `evelland/skill-to-lora` repository currently contains the original demo. The more advanced Stage 2, 2.1, 2.2, 2.3, 3 and 3.1 work is in a separate local `~/Downloads/skill-to-lora` project and in experimental archives. Publishing the repo did **not** automatically publish those local source files. Do not infer their presence or run a fake compilation job.

## Safe sequence

1. Preserve a backup of the working Mac project and any `runs/`/adapter directories. Never commit those artifacts or API credentials.
2. Check out this architecture PR in a **separate directory**, not over the original working project.
3. Run `bash scripts/inventory-local-stage-files.sh ~/Downloads/skill-to-lora` to see what's missing from the canonical checkout. This is **read-only** and can be run before data migration.
4. Open a separate feature branch for the source integration. Copy only the relevant Stage 2–3.1 source modules, tests, skill fixtures and experiment notes; do not overwrite existing `core.py` blindly. Preserve original versions and provenance. Run their offline tests before modifying APIs.
5. Keep the experimental CLI module names operational while gradually wrapping the reliable pieces in `skill2lora/compiler/` and `skill2lora/finetuning/`.
6. Introduce a frozen test set and actual agent outcome evaluator before claiming an end-to-end product result.

## Avoiding repository bloat

The `apps/` layer currently uses Python stdlib and static HTML. No database, paid worker queue, frontend build system or hosted GPU is added merely for the sake of folders. Add infrastructure when the first *working vertical slice* needs it.

## Reproducibility

Pin or report exact model revisions, local torch/MPS compatibility, dataset hashes, experiment scripts and verifier revisions. Teacher-generated examples are sensitive to cloud API versions and should not be mixed with trusted labels. Keep raw runs external to Git, using stable manifests/links instead.
