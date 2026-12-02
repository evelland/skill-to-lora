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
         │ orchestration         │  ← planned; runs, budgets, cancellation
         └──────────┬────────────┘
                    │
         ┌──────────▼────────────┐
         │ skill/data compiler   │  ← local Stage 3.1, pending GitHub import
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

## What exists today

1. `skill2lora/core.py` and `fixture.py`: synthetic data, training and three-arm exact-JSON evaluation.
2. `skill2lora/platform/`: shared local preview service and static website, with no model calls.
3. Locally developed Stage 2–3.1: stronger teacher, scenario coverage, 3B LoRA and verification, **not yet in the GitHub tree**.

No hosted web service, orchestrator, secure job queue, automatic arbitrary-skill ground truth, weight-patch engine, or agent deployment service is represented as implemented.
