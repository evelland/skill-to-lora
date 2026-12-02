# Team workstreams and ownership

One accountable owner per component; pair review when changing cross-component contracts. Owners are **TBD** until the team assigns them.

| Workstream | Home | First reviewable deliverable | Owner |
| --- | --- | --- | --- |
| User experience | `apps/web/` | Skill/harness input, progress, verification review | TBD |
| API, CLI and orchestration | `apps/api/`, `apps/cli/`, `skill2lora/platform/stage31_jobs.py`, planned `orchestration/` | Local disk checkpoint/recovery and approval/budget controls; hosted orchestration remains planned | TBD |
| Skill-to-data compiler | `skill2lora/stage3_data.py`, `skill2lora/stage31_data.py`, planned `compiler/` | Source-grounded dimensions, candidate validation, controlled pairs, evidence screens | TBD |
| Fine-tuning | `skill2lora/finetuning/`, legacy `core.py` | Reproducible Qwen 3B LoRA on reviewed data | TBD |
| Weight-space programming | `skill2lora/weightspace/` | Narrow, falsifiable weight-delta/patch experiment | TBD |
| Evaluation | `skill2lora/evaluation/` | Held-out real task outcomes, matched baselines, regressions | TBD |
| Agent delivery | `skill2lora/delivery/` | Versioned specialist bundle, model card and runtime | TBD |

## Collaboration model

Small PRs per vertical slice. Use GitHub Issues for a task, assignee, acceptance tests, dependencies and evidence. Contract changes need review from interface consumers. Researchers may develop models or data generation while frontend contributors use preview fixtures, but do not label placeholder progress as completed jobs.

## First team sync

Confirm names/owners, licenses, available compute/API budget, first supported skill and agent runtime, independent evaluation task set, course deadlines and review cadence. Keep milestones on [the roadmap](ROADMAP.md) and provide a faculty update from [research status](RESEARCH_STATUS.md).
