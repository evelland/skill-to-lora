# Stage 3.1 — Local Skill Compiler

## Purpose

Compile a **SKILL.md** into source-grounded behavioral dimensions and candidate
training data. This is an experimental, single-user **localhost-only** workflow.
No automatic LoRA training, deployment, or human approval occurs.

The UI has three explicit approval checkpoints:

1. **Plan:** a model extracts rules from SKILL.md. The existing plan validator
   verifies quoted rules against the original source. Approve or decline.
2. **Dimensions:** a model chooses 2–10 varying dimensions with 2–6 values
   each, referencing approved **rule IDs**. The compiler—not the model—copies
   each referenced rule's literal source quote into the dimensions artifact.
   Hard structural problems stop; subjective-quality concerns become
   **non-blocking review warnings**. Review, **edit the JSON if needed**, and
   approve the updated SHA-256.
3. **Scenarios:** review the generated requests and token usage before
   authorizing expensive teacher demonstrations and independent verification.

After the third approval, the existing pipeline performs demonstrations,
individual verification, paired counterfactual checking, deterministic screening,
and imports unapproved candidates into the browser's human data-review queue.

**Only the plan/dimensions/scenario approvals advance paid phases.**
No silent model retries are issued for malformed dimensions or failed hard
validation. Run artifacts and job manifests are persisted locally; API keys
remain memory-only and are never saved. Recovery is manual, never automatic.

## Getting started

From the repository root, on the provider-support development branch:

```bash
git fetch origin
git switch feature/stage31-local-compiler
git pull --ff-only origin feature/stage31-local-compiler
python -m unittest discover -s tests -v
python -m skill2lora.platform.cli serve
```

Open http://127.0.0.1:8000/#define. Paste/upload your SKILL.md, set
provider/model for each role, enter provider API keys in masked fields (or
configure environment variables on the local server), and tick explicit billing
consent. Start with **20 examples**, a conservative total-token ceiling and
low/none reasoning as supported by your selected provider.

Default roles (editable; actual model availability depends on your account):

| Role | Provider | Model |
| --- | --- | --- |
| Plan and dimensions | DeepSeek | `deepseek-v4-pro` |
| Scenario proposals | DeepSeek | `deepseek-flash` |
| Teacher demonstrations | DeepSeek | `deepseek-flash` |
| Independent judge | OpenAI | `gpt-6-luna` |

The teacher and verifier cannot be the same provider/model identity.
The selected roles use fixed allowlisted provider endpoints rather than
arbitrary URL parameters. The local server only accepts same-origin
localhost requests for this workflow.

### What counts as validation?

**Hard blockers:**
- Invalid JSON, missing required sections, invalid dimension/value IDs,
  duplicate IDs, or no values
- Unknown/empty/duplicate rule references, including universal requirements
- Invalid source/plan provenance, missing source material, malformed records
- Missing or empty required descriptions

**Review warnings, not blockers:**
- Short category labels (e.g. `major`, `minor`) or terse dimension explanations
- Multiple dimensions referencing some of the same rules

The model is not asked to produce exact `source_quote` strings.
Instead, each approved plan rule already includes a validated, verbatim
`source_quote`. The compiler looks up `dimension.rule_ids[0]` and
attaches that excerpt deterministically. During review, rule IDs, names,
descriptions, coverage risks and value descriptions can be edited. Saving
revalidates structural requirements and regenerates quotes; it **does not
approve** the dimensions. You must review the new artifact and approve its
fresh SHA-256. This prevents fabricated quotes from silently becoming labels.

Warnings are not quality guarantees. The reviewer must check source-rule
relevance, ambiguity, overlap, and whether dimensions meaningfully vary.

### Reuse a plan without another plan-generation call

Click **reuse approved plan.json**, select the original validated plan file,
and paste/upload the exact matching `SKILL.md`. The server checks the
skill hash and every plan quote before displaying it for fresh approval.
It makes **no paid plan call** when reuse is accepted.

The former rejected-draft import, per-error repair/retry UI, and provenance
reconstruction paths were intentionally removed to reduce complexity. For
failed dimensions generation, inspect the local diagnostics and start a new
job (optionally reusing an approved plan). Avoid copying old rejected responses
directly into the training dataset.

### Tokens and costs

- Plans/dimensions have an independently configurable output-token allowance
  (default 8,000).
- Scenarios for the **20-example pilot** are generated as **one natural task
  per response**, or one complete counterfactual pair. This avoids asking a
  provider to return four large code diffs within one JSON document. For
  larger experiments, natural scenarios use two per request while we
  benchmark stable batched generation.
- Scenario output allowance is now up to 5,000 tokens (previously 3,000).
  Demonstration and judge limits remain smaller. Initial job defaults are
  still 72 calls and 80,000 provider-reported tokens, which may be exhausted
  sooner because smaller batches repeat more prompt context.
- Usage/call counters are **stop conditions, not dollar caps**. Incomplete,
  invalid, timed-out and provider-retried calls can still incur charges.
- The **stop job** button prevents new phases and attempts to terminate the
  active worker. A request already received by a provider can still be billed.
- The third (scenario) gate is the final expense checkpoint before bulk calls.

### API keys and security

The single-user browser sends supplied keys to the local server only at job
creation or explicit recovery; it never stores them in localStorage/sessionStorage and clears the
input fields after successful submission. The server holds credentials in
memory and only passes keys for selected providers into the subprocess
environment. Credentials are removed on completion, cancellation or error and must be
supplied again after a local server restart.
Keys are excluded from configs, artifacts, logs, CLI arguments and API responses.

This is **not** a secure hosted key vault or a multi-user service. The
static hosted site disables API key entry. Avoid using confidential customer
documents unless the data-processing terms of the selected model provider
are acceptable. Browser extensions and local processes may access secrets.

## Offline verification

```bash
python -m unittest discover -s tests -v
node --check apps/web/app.js
```

Tests use fake model calls and fake job workers. They cover deterministic
source grounding, hard-versus-soft validation, review edits, hashes/approvals,
provider routing, security checks, cost ledgers, and screened candidate handoff.
Passing tests does not establish performance, quality or cost for a live DeepSeek
run. Run one intentionally small billed pilot and inspect every generated item
before scaling.

## Not yet implemented

Large-batch production orchestration, dollar-denominated provider budgets,
quantitative judge calibration, automated LoRA training, and 1,000–3,000
example production remain separate workstreams. This branch has **local
single-worker checkpoint recovery**, not a hosted durable job queue.

## Why a scenario might still return invalid JSON

This stage is now intentionally **one output object per user-task proposal**
inside the 20-example pilot, rather than four long tasks per response. The
counterfactual case includes two matched alternatives in one response. More
requests mean somewhat higher repeated input-token overhead, but each
completion is less likely to exceed its JSON/token budget.

DeepSeek's structured output mode can still occasionally return malformed or
truncated JSON. The adapter preserves usage and saves the raw rejected text
as `scenarios.invalid-<sha>.txt` in the job's private local run directory.
The error now reports whether parsing failed near the end and the provider's
reported output token consumption against the configured cap.

### Scenario annotation warnings

A generated task with valid prompt, dimension IDs and rule references but an
empty `state_facts` array is retained as an **unverified candidate** with
`annotation_warnings: ["missing_supporting_state_facts"]`. This aligns the
runtime validator with the structured-output schema, which permits an empty
array. It does not fabricate evidence or approve the example. The downstream
quality screen carries the same warning into the audit and human-review queue.
Missing or malformed `state_facts` fields still fail structural validation.

**Before restarting** after a failure, examine that file locally. If the
response ends mid-JSON and output tokens nearly equal 5,000, the output cap
was likely reached. If usage is far below the cap or the text is malformed
mid-object, test the same scenario generation with a stronger provider.
Neither condition is proof of a provider bug; the original response is needed
to diagnose it. No paid retries or inferred JSON repairs are automatic. A structurally valid response containing zero usable or unique scenarios also stops after one call, rather than silently making two additional provider requests.

Existing accepted scenario batches are written to `scenarios.jsonl`.
A failed or interrupted job **does not automatically resume**. With the same
job ID, a local user can reconnect, inspect the saved accepted count, and
explicitly authorize continued paid work.

### Recovering a falsely rejected natural scenario (offline)

If a failed **scenarios** response contains a valid natural-task proposal
but the validator rejected it under an old rule, review the saved private
`scenarios.<bucket>.rejected-<hash>.json`. After pulling the corrected
validator, run the following CLI command from the repository root. It is
**read-only by default** and makes **zero API requests**:

```bash
ROOT="$HOME/.skill2lora/stage31-jobs/<job-id>"
DIAGNOSTIC="$ROOT/scenarios.composition.rejected-<hash>.json"

python -m skill2lora.stage31 recover-rejected \
  --skill "$ROOT/SKILL.md" --plan "$ROOT/plan.json" \
  --dimensions "$ROOT/dimensions.json" \
  --out "$ROOT/scenarios.jsonl" --diagnostic "$DIAGNOSTIC"
```

Review the proposed bucket/count/ID and inspect the original diagnostic
yourself. **Only if the output looks appropriate**, repeat the command
with `--apply` to append one still-unverified scenario to the same run.
Then reconnect to the failed job and click Resume with fresh billing
consent if more generation is required.

This command enforces the old job's status, approved plan/dimension hashes,
source hash, generator identity, remaining quota, case uniqueness and
worker-process lock. It never repairs metadata by invention, approves
training data, modifies the usage ledger or accepts counterfactual pairs.
Recovery provenance is saved alongside the accepted scenario in JSONL.
A scenario that does not satisfy the updated validator cannot be imported.
As with other generated examples, semantic quality still requires review.

## Recovering a saved local Stage 3.1 job

Development-branch jobs are stored under
`~/.skill2lora/stage31-jobs/<job_id>/` (override the root with
`SKILL2LORA_STAGE31_RUNS_DIR`). The folder and manifest are private to the
local OS user; source text, candidate data and diagnostic files are saved there,
but **API keys are not**. The original run's source hash, model configuration,
approved artifact hashes and cumulative API usage remain fixed on resume.

1. Restart the localhost server and use **Reconnect** with the original
   32-character job ID.
2. Review the last failure, saved scenarios, diagnostics and remaining budget.
   If a previous worker is still active, allow it to finish or terminate it
   before resuming. Workers also hold a nonblocking per-run process lock to
   prevent overlapping billable requests.
3. Re-enter relevant credentials (or use server environment credentials), check
   the billing consent box, and explicitly click **Resume**. The server
   revalidates source/configuration/approvals and preserves `calls.json`;
   usage caps cannot be reset or increased by resuming.
4. Continue from the prior unfinished phase. Scenario generation and subsequent
   candidate labeling/verification use their existing append/resume paths,
   so earlier accepted rows are not regenerated. Re-enter human approvals
   after a crash only when the original digest-bound review gate is awaiting
   approval; no gate is automatically approved.

An unchanged, already-written valid plan or dimensions artifact can be recovered
without another teacher call. A fully written screen artifact can be recovered
without overwriting it. **Invalid plan/dimension drafts, malformed call ledgers,
changed approvals, missing source, exceeded budgets, and corrupted artifacts
fail closed** rather than silently attempting a paid repair.

Limitations: this does not migrate runs from the previous `/tmp/skill2lora-stage31-*`
implementation, and is not a secure hosted multi-user job queue. Do not run
multiple localhost server instances against the same store. Persisted job
folders are intentionally retained after server shutdown; delete old
sensitive runs manually when no longer needed.

### Offline tests

```bash
python -m unittest discover -s tests -v
node --check apps/web/app.js
```

The durability tests simulate a restart after seven accepted scenarios and
ensure renewed consent, unchanged budgets, source hashes and approval digests
are required before continuing. All provider-model calls are mocked.
