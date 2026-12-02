# Bring local Stage 2–3.1 work into the canonical Skill-to-LoRA repository

## Important current boundary

The original Stage 2, 2.1, 2.2, 2.3, 3 and 3.1 research sources and their fixtures are now present on `feature/stage31-source-handoff` (draft PR #5); they are not on `main` until merged. Their prior local run artifacts still live outside GitHub, and importing code is not equivalent to rerunning the live experiments or connecting the UI backend.

## Safe sequence (completed for the research source on PR #5)

1. Preserve a backup of the working Mac project and any `runs/`/adapter directories. Never commit those artifacts or API credentials.
2. Check out this architecture PR in a **separate directory**, not over the original working project.
3. Run `bash scripts/inventory-local-stage-files.sh ~/Downloads/skill-to-lora` to see what's missing from the canonical checkout. This is **read-only** and can be run before data migration.
4. Open a separate feature branch for the source integration. Copy only the relevant Stage 2–3.1 source modules, tests, skill fixtures and experiment notes; do not overwrite existing `core.py` blindly. Preserve original versions and provenance. Run their offline tests before modifying APIs.
5. Keep the experimental CLI module names operational while gradually wrapping the reliable pieces in `skill2lora/compiler/` and `skill2lora/finetuning/`.
6. Introduce a frozen test set and actual agent outcome evaluator before claiming an end-to-end product result.

The source-import steps above are documented for reproducibility, not a request to repeat them on a checkout that already contains the imported files. For the next integration phase, see [STAGE31_HANDOFF.md](STAGE31_HANDOFF.md).

## Avoiding repository bloat

The `apps/` layer currently uses Python stdlib and static HTML. No database, paid worker queue, frontend build system or hosted GPU is added merely for the sake of folders. Add infrastructure when the first *working vertical slice* needs it.

## Reproducibility

Pin or report exact model revisions, local torch/MPS compatibility, dataset hashes, experiment scripts and verifier revisions. Teacher-generated examples are sensitive to cloud API versions and should not be mixed with trusted labels. Keep raw runs external to Git, using stable manifests/links instead.
