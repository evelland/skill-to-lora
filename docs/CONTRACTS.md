# Cross-workstream contracts

## Implemented preview v0.1

All client interfaces use `skill2lora.platform.contracts.SpecRequest(source, kind, method)`.

```json
{"source":"# Review patch\nOnly report evidenced regressions.","kind":"skill","method":"auto"}
```

- `kind`: `skill` or `harness`.
- `method`: `auto`, `prompt`, `lora`, `weightspace`.
- `source`: nonempty text ≤80,000 characters.
- `source_sha256`: SHA256 fingerprint, **not** proof of a valid skill.
- `status`: `inspected_only` or `preview_only`. All plan steps are unstarted; no jobs, model calls or weights are created.
- API endpoints: `GET /health`, `POST /v1/specs/inspect`, `POST /v1/compilations/preview`.

All input to the web preview is local to the loopback HTTP server. Do not expose it to remote users or feed secrets into future teacher calls without suitable permissions.

## Planned shared entities (do not assume they are implemented)

| Entity | Minimum fields | Purpose |
| --- | --- | --- |
| `SkillSpec` | source kind, text hash, extracted requirements, tool/harness schema, human approval | Immutable specification |
| `CandidateExample` | prompt, proposed response, source, behavior dimensions, model/version, uncertainty | Traceable demonstration |
| `DatasetManifest` | train/dev/test hashes, task/source groups, teacher + verifier provenance, approvals | No leakage / reproducibility |
| `AdaptationRun` | model revision, method, hyperparameters, adapter/patch hash, seed, device, token/billing costs | Training trace |
| `EvaluationReport` | paired task IDs, outcomes, baseline metrics, regressions, latency, cost, split hash | Independent evidence |
| `DeliveryBundle` | base model revision, adapter/patch/prompt, runtime, model card, eval report, rollback | Reproducible handoff |

## Integration invariants

1. Reject changed hashes, incompatible base models, or absent approvals.
2. Do not mix example provenance with verified ground truth.
3. No train/dev/test leakage from shared scenarios, counterfactual pairs or task sources.
4. Keep execution separate from planning and HTTP input validation.
5. Make expensive operations explicit, cancellable and budgeted.
6. Compare prompt-only, full skill, untuned local and adapted models before declaring a specialist useful.

The existing core's JSONL rows (`id`, `prompt`, `response`) are **legacy training data**, not a fully approved `DatasetManifest`. Preserve compatibility until the import/refactor has its own tests.
