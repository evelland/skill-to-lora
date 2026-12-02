# Stage 3.1 local compilation workbench (experimental)

The **Stage 3.1 compilation bridge** is on the stacked PR `feature/stage31-local-compiler`. It uses the imported, source-grounded Stage 3/3.1 generator and independent model-verifier rather than the original local `core.distill` shortcut.


## Multi-provider and bring-your-own-key workflow

On the stacked provider PR (`feature/stage31-multi-provider-byok`), every generative
stage has an independent **provider** selector and an editable **model ID**:

| Stage | Initial provider | Initial model |
| --- | --- | --- |
| Skill analysis + dimensions | DeepSeek | `deepseek-v4-pro` |
| Scenario proposal | DeepSeek | `deepseek-flash` |
| Candidate demonstrations | DeepSeek | `deepseek-flash` |
| Independent judge and pair review | OpenAI | `gpt-6-luna` |

These are editable starting values, not guaranteed available models. The
demonstration teacher and judge must use distinct provider/model identities.
Other provider integrations can be added behind the shared interface later;
**only OpenAI and DeepSeek are implemented now**. The legacy `core.distill`
CPU generation flow remains unchanged.

Enter any keys required by your selected providers in the masked fields directly
in the **localhost workbench**, then explicitly acknowledge billing. For DeepSeek,
create a key from the [DeepSeek API portal](https://platform.deepseek.com/).
For OpenAI, use [OpenAI API keys](https://platform.openai.com/api-keys).
Alternatively, leave key fields blank when the local server process already
has `OPENAI_API_KEY` or `DEEPSEEK_API_KEY` set.

The browser sends credentials to `http://127.0.0.1` **only when submitting**
the job. The fields are cleared after successful submission, and no key is
saved in `localStorage` or `sessionStorage`. The server holds provided
credentials only in memory while the job awaits approvals or runs; it passes
them into the isolated child worker's environment only, not into CLI arguments
or `config.json`, `calls.json`, logs, status responses, or generated JSONL.
They are dropped on successful completion, cancellation or failure. Changing
model/provider credentials on an existing job is not supported; create a new
job to change routes or keys.

**Security boundary:** this is a trusted, single-user localhost research
workbench, **not** an authenticated multi-tenant key vault. Browser extensions,
same-user local processes, debugging tools and the local process environment
can still expose credentials. Do not send keys to a hosted static workbench or
open an unauthenticated local API to your network. External providers receive
the submitted skill text and generated examples; don't send confidential
customer documents without approving the provider's data terms and privacy
requirements.

DeepSeek's Responses API supports the JSON-schema output contract used in
our Stage 3.1 research functions. The provider adapter maps the UI's
`reasoning_effort` to provider-specific values (DeepSeek `none/low/high`);
`none` disables DeepSeek thinking. On OpenAI, selecting `none` omits the
reasoning control rather than guaranteeing zero reasoning tokens. Provider/model identifiers are embedded
in generated provenance and the model-level token ledger. Actual per-model
prices and credential availability remain the user's responsibility. DeepSeek
API compatibility and the structural quality of outputs still require a
live, billed pilot before merge.

## Run the local web UI

```bash
# From the repository root on the compiler branch
python -m unittest discover -s tests -v
export OPENAI_API_KEY="YOUR_KEY_IN_YOUR_TERMINAL"
python -m skill2lora.platform.cli serve
# Open http://127.0.0.1:8000/#define
```

Do not commit your key, put it in the web form, or expose port 8000 to the internet. The API is localhost-only and state-changing Stage 3.1 endpoints validate Host/Origin. It has **no user authentication or persistent database**.

In the **compile / stage 3.1** section:

1. Load a full `SKILL.md` (100–80,000 characters) and choose model IDs per role. Defaults: DeepSeek Pro for plan/dimensions, DeepSeek Flash for scenario proposals and candidate demonstrations, and OpenAI Luna for the first-pass verifier. The *demonstration teacher and verifier must be different models*. These defaults reduce costs but can affect verification quality; calibrate against a stronger independent judge before using labels for training. No `prompts.jsonl` is required.
2. Set a pilot size (20–60 examples) and per-job model-call/reported-token ceilings. Check the explicit API-billing consent box and click **analyze skill**. This is a real, potentially billable cloud call.
3. Inspect **the complete extracted plan** and its source-grounded rule quotes. Approve the displayed SHA-256 only if it is accurate. Approval starts billable dimension extraction.
4. Inspect **the complete dimensions file**: each dimension/value, its rule IDs, universal requirements and coverage risks. Approve the SHA-256 only if correct. This authorizes **scenario proposal generation only**.
5. Inspect the **complete list of generated scenarios** and the token usage in the status line. This **third, mandatory checkpoint** pauses before the 20+ demonstration calls and independent judge calls. Approve the scenario file's SHA-256 only when its cost and coverage are acceptable.
6. The isolated worker runs **demonstrations → independent verification → paired counterfactual verification → deterministic screen and audit**. Poll progress and reported model-specific call counts. Unreviewed answers never receive fabricated `verifier.passed` values.
7. The browser imports **screened candidates** into `data/`, with failed verifications flagged and approval disabled. Export `screened.jsonl` and `audit.json`. Human review remains required; the workflow **never trains** or automatically marks approvals.

### Limits and operational behavior

- `max_api_calls` (default 72; range 20–120), `max_total_tokens` (default 80,000; range 15,000–500,000, *provider-reported*) and per-phase output budgets (max 3,500 for plans/scenarios; smaller limits for demonstrations/judgments) are **stop conditions**, not guaranteed spend caps. Input tokens, provider retries and unreported usage can change charges. Check your actual API billing dashboard and run a small pilot first.
- Reasoning effort defaults to `low`, reducing latency/reasoning-token consumption. Switch to `medium` if a lower-effort model fails to return valid structured data; quality should be evaluated empirically. The live teacher/judge phases still require internet/API access.
- Click **stop job** to terminate the running phase worker and prevent subsequent phases. Already-sent requests may still be billed. This is not a resume or undo operation.
- The job manager schedules one worker at a time. Each phase runs in an isolated child process with a 30-minute wall-time cap. An error reports a failed job and never silently approves a stage.
- Job contents, logs and artifacts are stored in a temporary job directory on the local server only. **Stopping/restarting the server deletes the job and any unexported artifacts.** A running server supports reconnecting through the 32-character job ID in the web UI.
- The existing local CPU teacher-distillation workflow remains available separately. A Vercel-hosted frontend cannot start these unauthenticated localhost jobs; production requires authenticated HTTPS job infrastructure.
- Stage 3.1 uses a *model* verifier plus deterministic checks, not an oracle for arbitrary task correctness. Machine-screened does not mean human-approved or guaranteed safe.
- A failed **plan or dimensions** phase may now be explicitly retried while the same localhost server remains running. The user must click **retry failed plan/dimensions**, re-enter any BYOK keys, and confirm billing. The previous plan approval and token counter are retained. There is **no automatic retry** and no browser resume for other failed phases; the research CLI retains its `--resume` options for manual recovery.

### Local API contract

All state-changing requests must use JSON and a same-origin localhost request. Browser input never supplies file paths or arbitrary shell commands.

```text
POST /v1/stage31-jobs
  {source, kind:"skill", analysis_provider, scenario_provider,
   teacher_provider, judge_provider,
   analysis_model, scenario_model, teacher_model, judge_model,
   api_keys:{openai:"<optional>",deepseek:"<optional>"},
   reasoning_effort:"low", count, max_api_calls, max_total_tokens,
   acknowledge_api_billing:true}
GET  /v1/stage31-jobs/{id}
GET  /v1/stage31-jobs/{id}/artifacts/plan
GET  /v1/stage31-jobs/{id}/artifacts/dimensions
GET  /v1/stage31-jobs/{id}/artifacts/scenarios
POST /v1/stage31-jobs/{id}/approve
  {phase:"plan"|"dimensions"|"scenarios", sha256:"...sha256...", confirm:true}
POST /v1/stage31-jobs/{id}/cancel
  {}
GET  /v1/stage31-jobs/{id}/candidates
GET  /v1/stage31-jobs/{id}/artifacts/audit
```

Approval is permitted only in the matching `awaiting_*_approval` state and must bind to the exact artifact digest that was displayed. Response status reports `completed_phases`, `phase`, usage and any failure.

## Testing

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p 'test_stage31_platform.py' -v
```

CI and mocked integration tests require no API key or PyTorch. They exercise the three approval gates, SHA mismatches, API host/origin restrictions, cancellation, per-role model routing, failure handling, call limits, and screened-data handoff. **Real paid cloud-model output has not been validated in CI**. Perform a controlled live pilot separately before considering PR #6 production-ready.

## Incomplete plan output / `max_output_tokens`

The original 3,000-token default was too small for some full-skill analyses,
especially when a thinking model spends its output allowance on reasoning.
On the fixed provider branch, **plan and dimensions have an independent
8,000-token default** (editable from 3,000–12,000), while demonstrations and
other high-volume phases retain their smaller cost-sensitive per-call caps.

For a first DeepSeek V4 Pro pilot, use `reasoning = none`, the default.
That turns off its thinking mode to leave output space for the strict JSON
plan. If extraction requires reasoning, experiment with `low` and a larger
analysis-only allowance. These settings **cannot resume a failed job**.
Stop/restart the local server after pulling the fix and launch a new job.

The worker now records provider-reported usage even when a response is
`incomplete`, because unsuccessful completions can still incur charges.
No retry is automatically made after such a failure; increasing budgets and
retrying remains an explicit user decision. The total-token ceiling is still
a **stop condition** rather than a guaranteed dollar limit.

## Recover from malformed DeepSeek dimensions JSON without re-paying for plan extraction

DeepSeek's Responses API supports `json_schema`, but a `completed`
response may still contain blank, markdown-fenced or invalid JSON. We
accept a **single completely enclosed JSON code fence** and normal JSON
but do not promote arbitrary text or repair malformed JSON silently.
Malformed responses fail closed, preserve provider-reported token usage,
and save the original rejected output as `dimensions.invalid-<hash>.txt`
in the server's private, temporary `skill2lora-stage31-*` directory
(mode 0600). The HTTP response reports the issue without echoing model
content or credentials.

**For failures before upgrading this branch:** Keep the original local
server running until you have copied its validated plan. In the browser's
reconnect field, find the full 32-character job ID, then in a terminal run:

```bash
JOB_ID="YOUR_32_CHARACTER_JOB_ID"
curl -fsS "http://127.0.0.1:8000/v1/stage31-jobs/$JOB_ID/artifacts/plan" \
  | python -c 'import json,sys; p=json.load(sys.stdin)["data"]; json.dump(p,open("recovered-plan.json","w"),indent=2,ensure_ascii=False)'
```

Keep the exact original `SKILL.md` as well. After pulling the new branch
and restarting localhost, use the workbench's **reuse approved plan.json**
button to upload `recovered-plan.json`. Reload the matching skill text,
choose provider/model and supply the necessary API key(s). The server
checks original skill hash and verbatim quotes, then presents the reused
plan for a fresh human approval **without any paid plan-generation call**.
Approval starts new dimensions generation.

**For a future malformed or ungrounded dimensions response on this updated server:**
do not restart the server. The failed job and approved plan remain in
memory. Re-enter the provider key if not already configured in the
server environment, select an appropriate analysis model/effort,
leave **Repair rejected dimensions draft** checked, and click
**retry failed plan/dimensions**. The worker uses the most recent
server-generated `dimensions.rejected-*.json` from the same job as
untrusted correction context; it sends **one newly authorized paid request**,
validates every returned quote against the exact `SKILL.md`, and stops
again if any source quotation is still fabricated. The plan approval
and prior reported-token ledger remain intact. Untick the checkbox to
discard the draft context and regenerate dimensions from scratch.

A strong alternative if DeepSeek repeatedly fails format compliance
is to switch only the analysis model/provider to an available OpenAI
model before explicitly retrying dimensions. The rest of the pipeline
can still use cheap DeepSeek models. The root cause of any particular
invalid response requires inspecting its raw text locally; absent that
inspection, we cannot assume it was a blank JSON-mode response.

## Repair a fabricated source_quote after restarting localhost

If `Dimension D1 lacks literal source anchoring`, the model's
`dimensions[].source_quote` did not match any exact contiguous substring
of the supplied skill. **Do not** weaken the exact-source check or copy
a plausible paraphrase into the dataset.

When still on the old running server, back up `SKILL.md`, `plan.json`
and the `dimensions.rejected-<hash>.json` path printed in its error.
Both plan and rejected draft contain skill-derived material; keep backups
private. After pulling the updated branch and restarting the server:

1. Load the *exact original* `SKILL.md` in the workbench.
2. Click **reuse approved plan.json** and select the saved `plan.json`.
3. Click **reuse rejected dimensions draft** and select the saved
   `dimensions.rejected-<hash>.json`.
4. Select analysis provider/model and enter your key, then click
   **analyze skill**. Both imports are checked for the exact skill SHA-256,
   source quote validity of the plan, and byte-compatible plan provenance.
   No new plan-analysis call is made.
5. After reviewing/reapproving the imported plan, the worker makes
   **one paid correction request** focused on exact source excerpts
   rather than regenerating all dimensions from nothing. Every output
   remains subject to `validate_dimensions` and the existing
   human dimension-review gate.

The rejected draft is never promoted into a validated dimensions file.
The prior session's token ledger is not transferable to a restarted
job, so add past spending to your own budget and check the provider
billing dashboard. On a still-running upgraded server, use the explicit
retry button instead to preserve the live job ledger. Re-enter keys
after failure because the server discards them on errors.

For a quick private diagnosis, compare `candidate.dimensions[].source_quote`
inside the rejected draft with exact text in `SKILL.md`. The validator
requires a byte-for-byte Python substring match; punctuation,
whitespace, Unicode differences and paraphrasing can all cause a
rejection. A local rejected draft is *debugging evidence*, not a
training label.

## Troubleshooting rejected draft provenance during import

The draft's `skill_sha256` is computed from the decoded, newline-normalized
`SKILL.md` text; the draft's `plan_sha256` is computed from the **exact
bytes** of `plan.json` in the original failed job. The recovery importer
never ignores either check.

After the provenance fix, the plan-file uploader retains the file's original
text so its byte hash can be reproduced. For earlier plans exported as
`recovered-plan.json` through the status API, whose JSON formatting can
differ, the importer also reconstructs the official Stage 3 JSON writer format.
It uses that reconstruction **only if its SHA-256 exactly equals the hash in
the selected rejected draft**. Otherwise the import remains rejected.

The server now reports which digest disagrees, with short hash prefixes.
A mismatch in the skill means the uploaded source is from the wrong job or
changed in content; a plan mismatch means the draft and selected plan likely
came from different runs, or the plan was rewritten. Copy both artifacts
directly from the *same* `skill2lora-stage31-*` directory if available.
**Do not** manually edit the draft's hashes to silence the mismatch.

Diagnose local files without contacting an API:

```bash
python - <<'PY'
from pathlib import Path
from hashlib import sha256
import json
folder = Path.home() / "Desktop/stage31-recovery"
skill = folder / "SKILL.md"
plan = folder / "plan.json"
draft = json.loads(next(folder.glob("dimensions.rejected-*.json")).read_text())
def digest(content):
    return sha256(content).hexdigest()
skill_hash = digest(skill.read_text(encoding="utf8").encode("utf8"))
plan_hash = digest(plan.read_bytes())
obj = json.loads(plan.read_text(encoding="utf8"))
canonical_hash = digest((json.dumps(obj, ensure_ascii=False,
                                   sort_keys=True, indent=2) + "\n").encode("utf8"))
print("skill matches draft:", skill_hash == draft.get("skill_sha256"))
print("raw plan matches draft:", plan_hash == draft.get("plan_sha256"))
print("canonical plan matches draft:", canonical_hash == draft.get("plan_sha256"))
print("draft plan hash:", draft.get("plan_sha256"))
print("raw plan hash:", plan_hash)
print("canonical plan hash:", canonical_hash)
PY
```

If the skill matches and either the raw or canonical plan matches, the
current importer should recover without a new paid plan call. If neither
plan digest matches, find the original `plan.json` from the same run that
produced the rejected draft. You can also import the valid saved plan **without** the mismatched
rejected draft: reapprove it in the UI and generate fresh dimensions. That
requires a new dimensions call, but does **not** repeat the paid plan
analysis. Never alter the draft's hashes to force a match.
