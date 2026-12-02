# Research status for teammates and faculty

**Stage 3.1 source-import PR #5 (December 2026).** Keep experimental evidence distinct from implemented product capabilities.

## Present in the PR branch

- Original 0.5B synthetic inbox-triage generator, LoRA trainer, and exact-JSON evaluator (`core.py`/`fixture.py`), preserved unchanged.
- Local preview website, versioned localhost API and isolated CPU teacher-distillation job using manually uploaded prompts. The deployed static site does not run model jobs.
- Imported original Stage 2–2.3 release-runbook research modules, fixtures and test scripts, including 0.5B/3B model/data scaling and compositional generalization tests.
- Imported Stage 3 skill-derived plan/scenario/demonstration/verification modules and Stage 3.1 behavioral dimensions, controlled counterfactuals, pair judgment and quality screening.
- Read-only Stage 3.1 source import and dataset-provenance inspection scripts. The tests are mocked/offline and run without ML dependencies in CI.

## Evidence and limitations

- Earlier local Stage 3 pilot produced 12 demonstrations, including 11/12 model-verifier passes. These are **model judgments, not independent correctness or human approval**. Original run artifacts and manifests must be preserved separately.
- The imported Stage 3.1 source has offline contract tests, but **the live cloud-teacher/judge pipeline has not been run in CI**; the earlier local experiments and artifacts are not automatically revalidated by code import.
- Importing research source does **not** integrate it into the web generation endpoint. The current workbench still uses `core.distill`, not `stage31` or the independent verifier.
- Hosted authenticated jobs, end-user delivery, weight-space programming and robust transfer evaluation are still open work.

We have not demonstrated that an arbitrary `SKILL.md` becomes a reliable production specialist. Synthetic exact matches may reflect format learning and template familiarity. Teacher + model-judge agreement is not independent truth. The next study is whether specialists match strong full-skill and script baselines on genuinely held-out tasks at lower total cost.

See [Stage 3.1 handoff](STAGE31_HANDOFF.md) and [Issue #4](https://github.com/evelland/skill-to-lora/issues/4).
