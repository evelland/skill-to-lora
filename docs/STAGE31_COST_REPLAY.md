# Cost-conscious Stage 3.1 frozen-scenario replay

This workflow is experimental, **local only**, and **not** an automatic
model-improvement or training-data approval engine. The main Stage 3.1 job
manager is unchanged. It uses existing phase functions under a separate,
manually initiated experiment directory.

## Why replay instead of regenerating?

For N frozen scenarios and P counterfactual pairs:

| Experiment | Paid model calls, excluding failures | Skips |
| --- | ---: | --- |
| Full Stage 3.1 run | scenario calls + analysis + N demonstrations + N verifications + P pair checks | Nothing |
| Teacher + verifier replay | 2N + P | Skill analysis, dimension extraction, scenario generation |
| **Verifier-only replay** | **N + P** | All of the above, plus all N teacher demonstrations |
| Offline quality analysis | 0 | All paid stages |

The actual total may be higher if calls fail, time out or outputs are
incomplete. Replay intentionally does **not** retry automatically. The
existing `BudgetedTeacher` limits calls and provider-reported tokens, not
actual dollars; reported usage may omit some billable attempts.

This is intended to separate generator questions ("did the teacher write a
better response?") from judge questions ("did the verifier become better
calibrated?"). Same-prompt **and same-answer** verifier comparisons are more
informative than comparing two freshly generated datasets, but the verifier's
pass rate is still not independent evidence of accuracy.

## Step 1. Prepare a private snapshot (no API calls)

```bash
SOURCE="$HOME/.skill2lora/stage31-jobs/<completed-job-id>"
REPLAY="$HOME/.skill2lora/replays/judge-calibration-v1"

python -m skill2lora.replay_experiment prepare \
  --from-job "$SOURCE" --out "$REPLAY" \
  --mode verifier_only \
  --judge-provider openai --judge-model YOUR_VERIFIER_MODEL \
  --max-tokens 80000
```

Preparation checks the original completed manifest, approval SHA-256 hashes,
source/plan/dimension provenance, scenario count, pair integrity, and
demonstration identity/provenance. It copies only the immutable approved source
artifacts and (for verifier-only) previous teacher outputs. It **never**
copies keys, usage counters, or previous verifier decisions, and makes a new
ledger with zero recorded calls. The original completed job is untouched.

For a new teacher comparison, use `--mode teacher_and_verifier` and explicitly
select `--teacher-provider` / `--teacher-model`. This copies only the
frozen scenarios, not the original answers.

### Coverage-balanced, call-budgeted diagnostic selection

Instead of repeatedly selecting whichever examples the previous model judge
rejected, use the free deterministic planner to balance **declared** rule IDs,
behavioral dimension values, cross-dimension interactions, bucket types and
distinct issue categories. Previous verifier judgments may act as triage hints,
but are *not* ground truth and cannot replace behavioral coverage. If a
screened snapshot is malformed or has different prompts/source hashes, the
planner ignores its hints.

Preview a subset without making calls or writing files:

```bash
python -m skill2lora.replay_experiment plan \
  --from-job "$SOURCE" --mode verifier_only --call-budget 8
```

Prepare that same selection with `--call-budget 8` instead of
`--sample-size`. Alternatively, `--sample-size 6` requests **exactly six**
examples and preserves whole counterfactual pairs. The two selection options
are mutually exclusive. A call-budget plan may intentionally stop early
when no additional metadata features or issue types would be represented,
rather than spend every allowed call. This does **not** prove no additional
training benefit is available.

For a 20-case source pilot with two counterfactual pairs, selecting six cases
with one pair would require seven verifier requests instead of 22. The actual
selection may contain a different number of pairs; use the preview's
`projected_paid_calls` field, not this illustration. Very small budgets may
select no pair; the replay then skips the pair-review phase entirely. A pair
is never split across experiments.

Each selection records its source scenario SHA-256, selected IDs, feature
counts and planned call count. Selection is **for debugging only**: it is not
a statistically representative sample, independent held-out evaluation,
a validated estimate of learning gain or a substitute for trusted oracles.
Original source files are not modified.


## Step 2. Inspect calls, tokens and optional USD estimate (no API calls)

```bash
python -m skill2lora.replay_experiment inspect --root "$REPLAY"
```

`projected_paid_calls` is exactly N+P for verifier-only and 2N+P for a
teacher-and-verifier replay. The token projection uses **actual source-job
per-example reported usage** when it exists. Missing usage produces `null`
rather than a fabricated token estimate.

For an **optional** USD approximation, write a local JSON rate card containing
your current, manually verified per-million-token rates:

```json
{
  "openai:YOUR_VERIFIER_MODEL": {
    "input_usd_per_million": "YOUR_RATE_HERE",
    "output_usd_per_million": "YOUR_RATE_HERE"
  }
}
```

Replace each `YOUR_RATE_HERE` with a numeric string and ensure the model
identity exactly matches the requested provider:model. Then inspect with
`--rates rates.json`, or supply `--rates` during preparation.

**Do not treat the USD figure as a hard spending limit.** Model changes,
prompt revisions, unreported failures, hidden reasoning, cache tiers,
provider revisions and input sizes can all affect charges. Where required
pricing or token usage is missing, the total remains `null`.

## Step 3. Run one explicitly authorized phase at a time

With the selected provider API key available in the *local process
environment* (never saved in replay files), run:

```bash
python -m skill2lora.replay_experiment run \
  --root "$REPLAY" --phase verification --authorize-billing

# Only when "inspect" reports pair_review as the next phase:
python -m skill2lora.replay_experiment run \
  --root "$REPLAY" --phase pair_review --authorize-billing

python -m skill2lora.replay_experiment run \
  --root "$REPLAY" --phase screen
```

For a teacher+verifier replay, first run `--phase demonstrations
--authorize-billing`.

Each invocation executes one phase only. Before billing, it checks
authorization, phase order, frozen input digests, existing completed output
digests, scenario lineage, budget and provider key presence. It reuses the
existing Stage 3.1 teacher/verify/pair/screen functions and serialized worker
lock. Successful completed phases are hashed into a private manifest. The
final output remains **screened candidate data, not approved training data**.

If a paid phase was interrupted and left a partial JSONL file, inspect it
first. To continue from a validated prefix rather than repaying for all
earlier successful examples, explicitly pass **both**
`--authorize-billing --resume-partial`. The underlying research functions
validate the saved prefix, maintain their source SHA/provenance checks and
skip already accepted records. The screen stage is offline but is not
automatically overwritten after a partial failure.

These commands are **manual**, no implicit next-stage execution or
background jobs are scheduled. Paid phases may still exceed estimates.

## Step 4. Compare two runs without paying again

```bash
python -m skill2lora.quality_report \
  "$REPLAY/screened.jsonl" \
  --baseline "$SOURCE/screened.jsonl"
```

The report compares identical prompts, separates *same answer* vs *changed
answer* model-judge flips, and marks all changes as unverified signals rather
than quality improvement.

## Explicit limitations

- No cloud replay orchestrator, streaming resume, automatic price lookup,
  retries, provider batch API, or dollar-denominated hard cap.
- No strong guarantees about provider billing after network failures; the
  ledger reserves a call before sending a request.
- No new semantic oracle or human-approval bypass. The system is still
  single-turn text-only and should be coupled to the optional capability
  preflight when evaluating unfamiliar skills.
- Keeping a snapshot of a scenario/teacher output is not permission to use
  it as independently verified training ground truth.

Offline validation:

```bash
python -m unittest discover -s tests -v
node --check apps/web/app.js
```
