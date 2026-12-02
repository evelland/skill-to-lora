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

## Stage 3.1 candidate records (experimental; not a public stable API)

The draft compiler stores JSONL candidate scenarios with:
- `id`, `prompt`, `bucket`, `dimension_values` (known dimension/value IDs), `rule_ids`, and `state_facts` (array of nonblank strings; may be empty);
- immutable skill/plan/dimension hashes, generation model identity, origin group and optional counterfactual-pair metadata;
- `annotation_warnings` when nonessential metadata is incomplete (for example, `missing_supporting_state_facts`).

An empty `state_facts` array is **not evidence of a valid task**; it means the generated candidate remains subject to semantic evidence review. Missing or malformed arrays fail structural validation. The quality screen records annotation warnings independently from hard failures, and `human_review.approved` remains false until an explicit review. Existing JSONL consumers must not interpret a warning-free candidate, or a model-judge pass, as approved ground truth.

This contract is specific to the Stage 3.1 pilot and will become a versioned `CandidateExample` interface before the compiler and orchestration modules are decoupled. Do not promote rejected raw provider output directly into training data.

## Stage 3.1 learning blueprint (experimental v1)

The offline `skill2lora.learning_blueprint` contract includes source-grounded
`requirements` (original rule IDs, quotes, universal/varying/unmodeled role),
`behavioral_axes` (approved dimension/value metadata), and `coverage` (only
**declared** rule/value/interaction frequencies). It retains the source skill,
plan and dimensions SHA-256 in its file-based form.

`skill_runtime_fit`, `verification_method` and `execution_support` remain
`not_assessed` until a trustworthy capability-feasibility step can evaluate
runtime/tool requirements. The current compiler supports
`single_turn_text_response` supervision, **not** multi-turn or tool trajectory
training. It must not claim arbitrary agent skill support on the basis of a
model-only review.

New Stage 3.1 scenario records may include `coverage_focus` and
`coverage_declared_match`. These are **generation requests and syntactic
metadata comparisons**, not proven coverage or correct answers. The old fixed
bucket quotas remain for compatibility while we design a capability-aware
curriculum. Older candidate records without these keys remain readable.

See `docs/LEARNING_COMPILER_DESIGN.md` for the intended typed behavior atoms,
oracle hierarchy, train-vs-prompt decision, and independent evaluation contract.

## Candidate capability assessment v1 (separate from dimensions)

The optional `skill2lora.capability_router` contract allows a source-grounded,
unverified classification per approved rule. Proposal entries contain:
`rule_id`, `supervision_unit` (`single_turn_text`, `multi_turn_dialogue`,
`tool_trajectory`, `state_transition`, or `unknown`), `dependencies`,
`oracle_candidate`, and a short `rationale`. A deterministic validator
requires exactly one entry per approved `R#` rule and attaches the source
quotation **from the approved plan**, never the proposal.

The output includes skill/plan hashes, proposal provenance, and a conservative
routing report. Importers must recompute routing from the rule classifications
and must **not** trust any saved `training_eligible` or
`human_approved` field. Current text supervision is insufficient for
tool-trajectories, state transitions, multi-turn dialogues, or any task
requiring unprovided environment-dependent evidence. Proposed oracle families
are unverified until an independent attestation exists.

The `learning_blueprint` CLI may incorporate a saved capability manifest
through `--assessment`. A missing assessment remains `not_assessed`;
this does not prevent loading old Stage 3.1 example records. The current
localhost generation worker has **not** yet been wired to automatically
assess/route these capabilities. See `docs/LEARNING_COMPILER_DESIGN.md`.

## Experimental Stage 3.1 resume contract

`POST /v1/stage31-jobs/{job_id}/resume` is a localhost-only, same-origin
explicit action. It requires `acknowledge_api_billing=true`, the original
`source_sha256` and applicable provider keys (or keys configured on the server).
Only failed/interrupted jobs or review gates lacking in-memory billing consent
can be resumed. The backend validates immutable source and configuration, saved
approval hashes and cumulative call/token usage before scheduling work.

No resumed operation automatically approves a review gate, silently resets a
budget, or retries after an invalid batch. Completed artifacts are immutable
except for authorized review edits; accepted scenario lines are append-only.
The durable manifest deliberately excludes credentials. These are local
prototype guarantees, not a hosted authorization or billing security contract.

## Integration invariants

1. Reject changed hashes, incompatible base models, or absent approvals.
2. Do not mix example provenance with verified ground truth.
3. No train/dev/test leakage from shared scenarios, counterfactual pairs or task sources.
4. Keep execution separate from planning and HTTP input validation.
5. Make expensive operations explicit, cancellable and budgeted.
6. Compare prompt-only, full skill, untuned local and adapted models before declaring a specialist useful.

The existing core's JSONL rows (`id`, `prompt`, `response`) are **legacy training data**, not a fully approved `DatasetManifest`. Preserve compatibility until the import/refactor has its own tests.
