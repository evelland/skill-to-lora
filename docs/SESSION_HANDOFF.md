# Session handoff — Skill-to-LoRA Senior Design

> **Read this first when resuming work in a new chat.** Last updated: 2026-12-02.
> This is a short status and resumption guide; the **canonical release gates and
> development roadmap** are in [RESEARCH_CHECKPOINT.md](RESEARCH_CHECKPOINT.md).
> Do not create a second independent roadmap.

## One-paragraph project state

Skill-to-LoRA aims to compile a human-readable `SKILL.md` into
source-grounded behavioral requirements, meaningful synthetic tasks, checked
demonstrations, and ultimately a small specialist LoRA **only if** independent
student evaluation shows an advantage over strong prompting/script baselines.
The current Stage 3.1 path supports **single-turn text answers**. Arbitrary
tool-use, multi-turn stateful workflows and automatic ground truth are **not
implemented**. The research objective is measured downstream transfer and
quality **per dollar**, not synthetic example count or teacher/judge pass rate.

## Where the code and decisions live

- **Repository:** `evelland/skill-to-lora`
- **Active draft:** [PR #8 — Stage 3.1 research checkpoint](https://github.com/evelland/skill-to-lora/pull/8)
- **Working branch:** `feature/stage31-quality-calibration` (base: `main`)
- **Canonical research plan and acceptance gates:** [RESEARCH_CHECKPOINT.md](RESEARCH_CHECKPOINT.md)
- **General-purpose compiler design and limitations:** [LEARNING_COMPILER_DESIGN.md](LEARNING_COMPILER_DESIGN.md)
- **Cost and frozen replay instructions:** [STAGE31_COST_REPLAY.md](STAGE31_COST_REPLAY.md)
- **Existing local compiler operating guide:** [STAGE31_LOCAL_COMPILER.md](STAGE31_LOCAL_COMPILER.md)

The PR is intentionally **draft and unmerged**. `main` has the original demo
and local Stage 3.1 compiler, but the research-checkpoint improvements
described here are on the PR branch until merged. New chats should inspect
the **live PR status and latest commit** rather than assume this snapshot
remains current.

## Checkpoint status as of 2026-12-02

| Gate | State | Evidence / limitation |
| --- | --- | --- |
| **A — Offline integration** | **User reports all offline tests passing locally** | Local confirmation on the checkpoint branch, around commit `514fe955`. No new GitHub Actions pass on this exact branch head is established by this note. Recheck on the current head before merge. |
| **B — Bounded real compiler pilot** | **Next; not yet completed under the new checkpoint** | Reuse validated previous run artifacts where possible; conduct only necessary small, explicitly authorized model calls |
| **C — Cross-skill transfer and capability boundaries** | Planned | Text transformation, evidence-grounded decision making, tool/state workflow as negative capability test |
| **D — LoRA vs baselines** | Planned | Compare adapted student with untuned, full-skill, and compact-skill/script baselines on independent held-out tasks |

**Release decision:** Feature freeze. **Zero additional major features before
Gate B.** Fix only reproducible integration blockers. Do not merge based on
Vercel: a build-rate-limit status is not evidence about Python tests.

### Implemented on PR #8

The branch includes independent graded verifier findings; counterfactual
sensitivity checks; unapproved diagnostic exports; an offline
`quality_report`; source-grounded learning blueprints with unmapped-rule
visibility; optional capability preflight that does not mistake text for
tool/state trajectories; frozen scenario/answer replay; independent call/token
ledgers and explicit paid-phase consent; user-supplied price-card forecasts;
and a deterministic coverage-balanced **diagnostic** subset planner.

These components are not a new hosted backend or an automated train/deploy
system. The comprehensive offline test path exercises skill analysis -> plan ->
dimensions -> scenarios -> demonstrations -> verifier -> pair review ->
screening -> audit -> diagnostics -> call-budget planner. The test mocks do
**not** prove real model correctness.

## Exact next action for a new chat

**Do not start by building another optimization or UI feature.** Read the PR,
this file, and the checkpoint plan. Then:

1. Confirm PR #8 head and current CI/test status. User has reported local
   offline tests passing; if the head moved, validate again with
   `bash scripts/checkpoint.sh` (no API keys or GPU).
2. Inspect the **existing Stage 3.1 pilot artifacts locally** first. Do not
   copy private candidate/review JSONL into the public GitHub repo. Determine
   whether the existing approved plan, dimensions, scenarios, demonstrations
   and screening can serve Gate B without regeneration. Do not guess local
   job paths; locate them if necessary.
3. Use free `quality_report`, `learning_blueprint`,
   `capability_router`, and `replay_experiment plan` before proposing any
   paid experiment. Example from the repository root:

   ```bash
   python -m skill2lora.replay_experiment plan \
     --from-job "$SOURCE_JOB" --mode verifier_only --call-budget 8
   ```

4. Define **one bounded Gate B experiment**: explicit question/hypothesis,
   frozen source/task hashes, expected model-call/token budget, criteria for
   diagnosing success/failure, and a small independent spot-check of accepted
   **and** rejected results. Run any paid model phase **only with the user's
   explicit authorization**.
5. Only after Gate B, validate generalization across skill families (Gate C),
   then gather independently supported labels and assess LoRA performance
   against strong baselines (Gate D). Keep disjoint held-out task families.

If the pilot exposes a *specific* blocker, fix it narrowly, add one regression
test, and update this handoff plus the relevant gate status. Avoid feature
creep, heuristics tied to patch-review examples, and automatic repairs whose
only outcome is increased model-judge agreement.

## Constraints and non-goals

- **Minimize manual comments** during diagnostics. Small targeted human
  adjudication is valuable for calibration; placeholder approvals are not.
- **Minimize cost:** reuse prior plans/scenarios/teacher answers, favor
  zero-call inspection, compare on frozen tasks, prefer small call-budgeted
  trials before larger ones. Never treat approximate prices as hard USD caps.
- **Generalize across skills:** extract grounded behavior and choose the
  appropriate learning/verification format. Existing model-judge flags and
  annotated dimension values are *hypotheses*, not verified semantics.
- **No premature training:** model-generated labels require an evidence or
  adjudication basis, and adaptation is warranted only with real held-out
  gains. Negative results count.
- **Avoid bloat:** no extra agent layers, storage stacks, hosted orchestration,
  new scoring systems or tool-runtime promises until a gate demonstrates a
  concrete need.

## Suggested prompt for a fresh ChatGPT chat

> Continue the Skill-to-LoRA Senior Design project in
> `evelland/skill-to-lora`. Read `docs/SESSION_HANDOFF.md`,
> `docs/RESEARCH_CHECKPOINT.md`, and draft PR #8 on
> `feature/stage31-quality-calibration` **before modifying code**.
> Offline tests were reported passing locally on Dec 2, 2026. We have frozen
> features and are moving to a bounded Gate B real compiler pilot. Prioritize
> reusing artifacts, low API cost, skill-agnostic correctness, independent
> checks and minimal manual annotation. Check live GitHub state, identify the
> smallest next experimental step, and do not initiate paid calls without
> explicit authorization.
