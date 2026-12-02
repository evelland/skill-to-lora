# Architecture: human-centered agent specialization

## Problem and research thesis

Today, specializing an agent may require prompt engineering, hand-curated datasets, a training environment, inference packaging and independent evaluation. **Hypothesis:** a user can express behavioral intent through a `SKILL.md` or natural-language harness and receive a reliable, cost-effective specialist **when the evidence supports it**.

The platform must humanize the interface without hiding uncertainty, API costs, data provenance, safety boundaries or the option not to fine-tune.

## Intended end-to-end flow

```text
        SKILL.md / harness description
                    │
         ┌──────────▼────────────┐
         │ website + CLI + API   │  ← working local dry-run preview
         └──────────┬────────────┘
                    │ shared SpecRequest / SkillSpec
         ┌──────────▼────────────┐
         │ orchestration         │  ← local in-memory jobs; durability planned
         └──────────┬────────────┘
                    │
         ┌──────────▼────────────┐
         │ skill/data compiler   │  ← draft PR #6 (stacked on #5)
         │ analyze → scenarios   │
         │ teacher → verification│
         └──────────┬────────────┘
                    │ approved data only
                    ▼
             baseline evaluation
                    │
          ┌─────────┴───────────────┐
          ▼                         ▼
       LoRA/PEFT             weight-space research
       (prototype)            (not validated)
          └─────────┬───────────────┘
                    ▼
          independent evaluation
                    ▼
          human release approval
                    ▼
             agent delivery
```

## Module boundaries

`apps/web/` owns presentation only; `skill2lora/platform/` owns versioned HTTP and CLI transport; `specification/` owns requirements; `compiler/` owns candidate examples and verifiers; `finetuning/` owns adapting weights; `weightspace/` owns experimental direct weight changes; `evaluation/` owns independent results; `delivery/` owns packaging; `orchestration/` owns controlled execution and transitions. One input/output contract per boundary is preferred over direct cross-module imports.

## Why two adaptation paths?

LoRA is the tested training mechanism. Direct weight-space programming is a *separate research hypothesis* that may prove ineffective or incompatible with particular models. Both must be compared against simple prompting and smaller untuned models. Do not route default user runs to weight-space methods before independent validation.

## Data integrity

Skill source text, external prompts and tool outputs are untrusted. A teacher's proposed demonstration must not become approved training data merely because a second model agrees. Keep provenance, source-group splits, counterfactual-pair integrity and independent evaluation. Public release requires compatible model revision, license review, performance/regression results and rollback/limitations.

## Current implementation status (development branches, not `main`)

1. `skill2lora/core.py` and `fixture.py`: original synthetic data, LoRA training and three-arm exact-JSON evaluation.
2. Draft PR #5: imports authentic Stage 2–3.1 research sources, test fixtures, CLI entrypoints and provenance checks.
3. Draft PR #6 (stacked on #5): localhost Stage 3.1 compilation worker, three review/approval gates, provider-neutral model calls, token/call controls, diagnostics and unapproved candidate handoff. This is not the legacy `core.distill` endpoint.
4. **Not implemented:** authenticated hosted processing, durable/resumable batch orchestration, automated arbitrary-skill ground truth, independent held-out validation for arbitrary agents, finished weight-patch methods, or specialist delivery.

### Compiler validity boundaries

- **Structural validity** is deterministic: complete prompt, acceptable source/provenance, known rule references, distinct allowed dimension assignments, and valid pair invariants.
- **Annotation completeness** is not the same as task validity. Schema-valid but empty `state_facts` is recorded as a warning on an unverified candidate, never silently filled with fabricated evidence.
- **Semantic correctness and training eligibility** require independent evaluation and human review. A generated example, even one passing the machine quality screen, is not automatically approved.
- Each expensive stage must be explicit, budgeted, and ultimately resumable from verified checkpoints without redoing accepted work.

The current branch has offline test coverage but is not yet proven by a successful, reviewed live end-to-end pilot.
