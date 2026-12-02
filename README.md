# Skill-to-LoRA

**Make agent specialization as approachable as writing a `SKILL.md` or describing an agent harness.**

Skill-to-LoRA is a senior-design research platform for compiling a human-readable description of an agent's desired behavior into tested examples and, when justified by evidence, a smaller specialist model. The intended experience is: **describe → demonstrate → verify → specialize → evaluate → deliver**.

> **Project status (experimental):** The original synthetic inbox-triage LoRA demo and localhost-only Stage 3.1 compiler are in `main`. Stage 3.1 offers OpenAI/DeepSeek model selection, explicit billing consent, durable local recovery and three human approval gates. The public Vercel site remains a **static preview**, not a hosted model worker. Model-generated demonstrations are unverified candidates; training usefulness and held-out generalization are not yet established. Quality calibration continues in draft PR #8.

## Resume development / new-chat handoff

**Start here:** [Session Handoff — current checkpoint, exact next action, and
context for a new chat](docs/SESSION_HANDOFF.md). The detailed acceptance gates
and long-term development plan are in
[Research Checkpoint](docs/RESEARCH_CHECKPOINT.md).

**As of December 2, 2026:** the user confirmed the offline tests pass locally
on the working branch; [draft PR #8](https://github.com/evelland/skill-to-lora/pull/8)
is in a **feature freeze** pending the bounded, cost-controlled Gate B compiler
pilot. Treat the current branch and live PR status as authoritative; do not
assume these changes are merged or that model-generated labels are ground truth.

## Explore the platform locally

Python 3.11+ required for the preview; it uses only the standard library. No GPU, API account, or dependency installation is necessary.

```bash
# From repository root
python -m skill2lora.platform.cli inspect skills/inbox-triage/SKILL.md
python -m skill2lora.platform.cli preview skills/inbox-triage/SKILL.md
python -m skill2lora.platform.cli preview --harness "Route priority tickets to a human when required."
python -m skill2lora.platform.cli serve
# Visit http://127.0.0.1:8000
python -m unittest discover -s tests -v
```

The **plan preview** only inspects input and proposes steps; a separate explicit `generate` action can run local teacher distillation when model dependencies are installed. Neither action trains or deploys an agent.

## Repository map

| Area | Purpose | Current state |
| --- | --- | --- |
| [`apps/web/`](apps/web/) | Browser authoring, cost gates and review UX | Local preview + Stage 3.1 compiler in `main` |
| [`apps/api/`](apps/api/) | Versioned HTTP interface | Local inspect/preview endpoints |
| [`apps/cli/`](apps/cli/) | Terminal interface | Local inspect/preview + original demo |
| [`skill2lora/platform/`](skill2lora/platform/) | Shared preview contracts and transport | Working, tested |
| [`skill2lora/specification/`](skill2lora/specification/) | Skill/harness parsing, constraints, requirement approval | Planned; preview contract available |
| [`skill2lora/compiler/`](skill2lora/compiler/) | Teacher generation, behavioral dimensions, evidence verification | Stage 3/3.1 research functions and localhost adapter in `main`; quality and cost planner on draft PR #8 |
| [`skill2lora/finetuning/`](skill2lora/finetuning/) | Fine-tuning engines and training manifests | Original `core.py` working; new engine integration pending |
| [`skill2lora/weightspace/`](skill2lora/weightspace/) | Model patching, difference vectors, weight-space methods | Hypothesis/research |
| [`skill2lora/evaluation/`](skill2lora/evaluation/) | Task success, generalization, regression, cost | Original `core.py` evaluation working |
| [`skill2lora/delivery/`](skill2lora/delivery/) | Adapter/harness bundles, model cards, serving | Planned |
| [`skill2lora/orchestration/`](skill2lora/orchestration/) | Job lifecycle, resumability, approvals, budgets | Local persistent run manifests, explicit resume/reauthorization and approvals; hosted queue planned |
| [`research/`](research/) | Experimental research and honest limitations | Documentation |
| [`docs/`](docs/) | Architecture, interfaces, ownership, roadmap, faculty summary | Documentation |
| [`scripts/`](scripts/) | Original synthetic demo and local development tools | Original demo preserved |
| [`tests/`](tests/) | Reproducible offline tests | Existing + new platform tests |

## Original LoRA demo (unchanged)

The original demo trains a Qwen2.5-0.5B-Instruct adapter on deterministic, **synthetic** inbox-triage cases. It compares (1) base model, (2) base plus full skill and (3) LoRA without skill context. These commands are unchanged:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install the project and the model dependencies:
# Intel Mac (uname -m prints x86_64): python -m pip install -e ".[teacher-intel]"
# Apple Silicon/Linux:             python -m pip install -e ".[teacher]"
python -m unittest discover -s tests -v
python -m skill2lora generate-demo
python -m skill2lora train --device auto --steps 60
python -m skill2lora evaluate --device auto
python -m skill2lora report
```

The full unattended runner remains `bash scripts/demo.sh` (macOS users may launch it under `caffeinate`). It downloads model weights and **may** take considerable time/compute. Run it explicitly, not as part of CI. See [original demo details](docs/ORIGINAL_DEMO.md).

## For the team and advisers

- **Architecture & handoffs:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/CONTRACTS.md](docs/CONTRACTS.md)
- **Independent workstreams & ownership:** [docs/WORKSTREAMS.md](docs/WORKSTREAMS.md), [CONTRIBUTING.md](CONTRIBUTING.md)
- **Current evidence vs hypotheses:** [docs/RESEARCH_STATUS.md](docs/RESEARCH_STATUS.md)
- **Milestones & academic alignment:** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Stage 3.1 research source and remaining integration:** [docs/STAGE31_HANDOFF.md](docs/STAGE31_HANDOFF.md), [docs/MIGRATION.md](docs/MIGRATION.md)

## Research criterion

**A specialist is only useful when it competes with good baselines on independent tasks.** Compare full-skill prompting, compact prompting/scripts, untuned small models, LoRA, and experimental weight edits where available. Measure actual task outcomes, error/regression rate, cost/latency (including amortized training cost) and transfer to unseen cases. Teacher-produced labels are **candidates**, not truth; human review or independently justified validation is required. Negative results count.

## Local website → teacher demonstrations

Start `python -m skill2lora.platform.cli serve` after `pip install -e .` (preview only) or installing a `teacher` extra (model generation), then import a skill and `examples/inbox-triage-prompts.jsonl` in the `skill` tab. The `generate` action invokes the existing `core.distill` code on your own machine, polls the job, and opens unverified candidates in `data`. The hosted Vercel frontend does **not** run generation. See [docs/GENERATION_INTEGRATION.md](docs/GENERATION_INTEGRATION.md).

## Dependency profiles

The browser preview and tests **do not require PyTorch**: `python -m pip install -e .`.
For local generation and training, use `python -m pip install -e ".[teacher]"` on Apple Silicon or supported Linux; on **Intel Macs** use `python -m pip install -e ".[teacher-intel]"` with Python 3.10–3.12. PyTorch stopped publishing official macOS Intel wheels after 2.2.2, so the Intel extra pins a compatible stack. CPU generation on Intel may be slow. Verify the environment with `uname -m` and `python --version`. See [generation integration](docs/GENERATION_INTEGRATION.md).

## Stage 3.1 local compiler (experimental)

Stage 3.1 is now wired to a **local-only, BYOK, provider-selectable** workflow with
three human approval gates: plan, dimensions, and scenarios. Approved plan rules
supply source quotations deterministically; short dimension/value labels become
review warnings rather than fatal model errors. At the dimensions gate, users
can edit and revalidate JSON without another model call. The accumulated
rejected-draft import and per-error retry paths have been removed.

DeepSeek and OpenAI are selectable per stage. Calls are explicitly authorized
and budget-limited; the compiled training records remain **unapproved** until
reviewed. Local run checkpointing with explicit billing reauthorization is
implemented locally; hosted batch orchestration and
automated LoRA training remain future work.
The hosted frontend cannot run this workflow.

See [the current Stage 3.1 compiler guide](docs/STAGE31_LOCAL_COMPILER.md).
The general-purpose architecture and the model-free skill learning blueprint are
documented in [Learning Compiler Design](docs/LEARNING_COMPILER_DESIGN.md).
Run `python -m skill2lora.capability_router --help` to inspect a source-grounded
capability/routing preflight without any model calls or training approval.
Run `python -m skill2lora.learning_blueprint --help` to inspect an approved
skill/plan/dimensions contract before generating more data.
Verifier-quality calibration and evaluation limitations are tracked in
[the Stage 3.1 quality calibration plan](docs/STAGE31_QUALITY_CALIBRATION.md).
For low-cost research iterations, [frozen-scenario replay](docs/STAGE31_COST_REPLAY.md)
reuses prior tasks and, optionally, prior teacher answers; every paid replay
phase requires explicit authorization and has an independent call/token ledger.
The **offline experiment planner** can preview a behavior-diverse diagnostic
subset using `--call-budget`; it will never treat model-judge agreement as
independent evidence of skill transfer or training readiness.

**Research checkpoint:** Feature development is frozen until the complete
offline test and bounded end-to-end pilot gates in
[Stage 3.1 Research Checkpoint](docs/RESEARCH_CHECKPOINT.md). Run
`bash scripts/checkpoint.sh` for the no-API integration regression suite.
