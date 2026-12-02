# Research status for teammates and faculty

**As of December 2026.** Preserve the distinction between experimental evidence and implemented product features.

## In the published GitHub repository

- Original 0.5B synthetic inbox-triage generator, LoRA trainer, and three-arm exact-JSON evaluator in `skill2lora/core.py` and `fixture.py`.
- Reproducible offline checks and the demo runner.
- The new local-only skill/harness input preview (UI/API/CLI), with offline tests. No backend teacher or training is wired to this new interface yet.

## In the local working project, not yet published here

- Stage 2–2.3 synthetic release-runbook experiments, including 0.5B and 3B generalization comparisons.
- Stage 3 teacher-based code-review demonstrations and independent model verifier; the first pilot produced 12 examples with 11/12 model-verifier passes, **not** independent correctness or automatic human approval.
- Stage 3.1 improved behavioral-dimension proposals, natural tasks and paired counterfactuals; its quality pilot and outcomes must not be presumed complete from offline unit tests.

These results need original artifacts, test manifests and compatible source revision imported into an isolated research PR before the team treats them as GitHub-reproducible experiments.

## Hypotheses and limitations

We have not yet shown that an arbitrary `SKILL.md` can become a safe, reliable specialist or that direct weight-space editing is effective. Synthetic exact matches can reflect output-format learning and template familiarity, not agent tool-use competence. Teacher + model-judge agreement is not independent truth. The key study is whether compact specialists match full-skill baseline task success with lower repeat cost, on source-separated and genuinely novel tasks.
