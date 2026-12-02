# Stage 3.1 Research Checkpoint — Freeze and Test

**Decision:** No more feature development before an end-to-end pilot. This
checkpoint freezes the current *single-turn-text* compiler and cost-aware
diagnostic path. It does not claim arbitrary-agent skill support or validated
student-model generalization.

**Current status (2026-12-02):** The user reported that all offline tests pass
locally on the checkpoint code (around `514fe955`). Documentation-only handoff
commits followed. This is **not** a verified GitHub Actions pass for the latest
head. The next research step is the bounded **Gate B compiler pilot**, with
explicit billing consent if any model calls are necessary.

**Starting in a new chat?** Read [SESSION_HANDOFF.md](SESSION_HANDOFF.md) first
for branch/PR information, recent decisions, budget constraints, and the
exact next action. This document remains the canonical detailed roadmap.

## Scope of the checkpoint

Implemented and to be exercised together:

- A grounded plan and dimension artifact, tied to the exact SKILL.md hash
- Scenarios and counterfactual pairs with source/plan/dimension lineage
- Teacher demonstrations, independent structured model review and deterministic
  screening, without training-data autoapproval
- Capability preflight and coverage blueprint as **optional offline** research
  inspections (not mandatory additional paid workflow stages)
- Offline issue triage, frozen replay, per-phase consent and usage ledgers
- Source-grounded, call-budgeted **diagnostic** selection, not a learning-gain oracle

**Explicitly out of scope:** hosted workers, general tool trajectories,
runtime/oracle discovery, adaptive model routing, a new UI, a dollar-denominated
hard billing cap, production-scale dataset generation, automatic data approval
and automatic fine-tuning. Do not add these to PR #8 just to complete a checklist.

## Gate A: offline integration (required before paying)

From the PR branch, using Python 3.11+:

```bash
git fetch origin
git switch feature/stage31-quality-calibration
git pull --ff-only origin feature/stage31-quality-calibration
bash scripts/checkpoint.sh
```

This should perform: import/compile, supported CLI help, browser JavaScript
syntax (if Node is installed), all offline unit/integration tests, and a small
original synthetic demo fixture. The Stage 3.1 mock pipeline test exercises
SKILL.md -> grounded plan -> dimensions -> scenarios -> demonstrations ->
verification -> pair review -> screening -> audit -> diagnostic report ->
call-budget planning. The localhost
job tests exercise billing gates, pause/resume and saved approvals.

**Gate A passes only if** there are zero test failures and no unexpected
network/model API requests. Record the commit SHA and suite result. If Node is
absent, run the UI syntax check separately rather than calling it verified.
Do not infer a passing GitHub Actions run solely from a Vercel preview.

## Gate B: bounded, authentic end-to-end compiler pilot

Use **one approved, text-only skill** and its original SKILL.md; start at
20 scenarios with the existing 3 plan/dimension/scenario checkpoints. Prior
source/job artifacts may be reused if validated, avoiding unnecessary calls.
Explicitly choose provider/model roles and record version and pricing source.
Use a conservative call/token budget and separately authorize each billable
stage. Do not reuse a diagnostic sample as an independent evaluation set.

A successful pilot must demonstrate the following, *not* a high machine-pass
rate:

1. All stages complete (or fail transparently) using persisted artifacts;
   no hidden model retries or silent billing
2. Every example retains source, prompt, model and verification provenance;
   counterfactual pairs remain intact
3. Human approval is never inferred from a model pass; reported failures,
   uncertainty and costs are visible
4. Frozen-scenario **verifier-only replay** can inspect an independent judge
   without regenerating teacher answers, with the original job unchanged
5. A short source-grounded spot-check examines some accepted and rejected
   examples, particularly material errors and verifier over-rejection.
   Written comments are not needed for each debugging candidate

Keep raw customer/skill data private; do not upload private review exports to
this public repository. A reported token allowance is a safety limit, **not**
a guaranteed USD cap.

If any phase fails, **fix the defect before expanding to new model features**.

## Gate C: cross-skill and genuine transfer

After Gate B, evaluate at least three distinct archetypes:

- Structured transformation or formatting with deterministic oracles
- Evidence-bound decisions with explicit abstention and independent references
- Tool/state-dependent workflow as a **negative capability test** until a
  suitable runtime and supervision unit actually exist

Use disjoint task families between generation/development and evaluation.
Determine what the current compiler can and **cannot** represent. Do not
pretend that model-judge approval of synthetic tasks is ground truth.

## Gate D: value of specialization (separate from compiler correctness)

Only after sufficient independently checked training labels exist, run a small,
cost-capped LoRA experiment. Compare the **same held-out tasks** under:

- Untuned student
- Student with full skill in context
- Student with compact skill/prompt or deterministic script, where applicable
- Adapted student using a frozen training-data selection

Record outcome quality, uncertainty/abstention, regressions on unrelated tasks,
latency, and total cost including compilation, review, training and inference.
**No improvement over strong low-cost baselines is a legitimate negative result.**
Do not scale data generation based only on teacher/judge agreement.

## Overall development plan, post-checkpoint

1. **Now:** Maintain feature freeze; local Gate A tests are user-confirmed,
   independently verify the new head if needed, then run one bounded Gate B pilot
2. **Next:** Validate across skill archetypes and build *only* the concrete
   independent verifier(s) Gate C reveals are necessary
3. **Then:** Demonstrate student value with Gate D and choose training-data
   selection based on measured marginal gain per cost
4. **Only if justified:** Extend supervision to real tool trajectories and
   side effects, or improve product UI/hosted orchestration

### Stop/reopen criteria

Do not add new classifiers, scores, retriers, storage layers or prompts merely
to increase the model pass rate. Reopen architectural development only when a
failed checkpoint identifies a reproducible issue or the evaluation shows a
missing capability that prevents measuring a meaningful hypothesis.

**PR policy:** Keep PR #8 in draft until Gate A is verified on its head commit.
Treat Gate B as a separately authorized, bounded experiment. Prefer merging
the stabilized code as a squash commit when acceptance gates are met, rather
than accumulating further feature commits.
