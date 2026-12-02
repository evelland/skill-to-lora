# Stage 3.1 local compilation workbench (experimental)

The **Stage 3.1 compilation bridge** is on the stacked PR `feature/stage31-local-compiler`. It uses the imported, source-grounded Stage 3/3.1 generator and independent model-verifier rather than the original local `core.distill` shortcut.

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

1. Load a full `SKILL.md` (100–80,000 characters), provide an actual API-accessible **teacher model ID** and a **different independent judge model ID**. The displayed legacy pilot IDs are examples, **not guaranteed to be available** in your account; replace them if needed. No `prompts.jsonl` is required.
2. Set a pilot size (20–60 examples) and per-job model-call/reported-token ceilings. Check the explicit API-billing consent box and click **analyze skill**. This is a real, potentially billable cloud call.
3. Inspect **the complete extracted plan** and its source-grounded rule quotes. Approve the displayed SHA-256 only if it is accurate. Approval starts billable dimension extraction.
4. Inspect **the complete dimensions file**: each dimension/value, its rule IDs, universal requirements and coverage risks. Approve the displayed SHA-256 only if correct. Approval starts scenario proposals and the remaining billable phases.
5. The isolated worker runs **scenarios → demonstrations → independent verification → paired counterfactual verification → deterministic screen and audit**. Poll progress and reported usage. Unreviewed answers never receive fabricated `verifier.passed` values.
6. The browser imports **screened candidates** into `data/`, with failed verifications flagged and approval disabled. Export `screened.jsonl` and `audit.json`. Human review is still required for all accepted records; the workflow **never trains** or automatically marks human approvals.

### Limits and operational behavior

- `max_api_calls` (20–120), `max_total_tokens` (50,000–500,000, *provider-reported*) and per-call `max_output_tokens` (currently 6,000) are **stop conditions**, not guaranteed spend caps. Input tokens, provider retries and unreported usage can change charges. Check your actual API billing dashboard and run a small pilot first.
- Cloud models and the judge require internet/API access. The job manager schedules one worker at a time. Each phase runs in an isolated child process with a 30-minute wall-time cap. An error reports a failed job and never silently approves a stage.
- Job contents, logs and artifacts are stored in a temporary job directory on the local server only. **Stopping/restarting the server deletes the job and any unexported artifacts.** A running server supports reconnecting through the 32-character job ID in the web UI.
- The existing local CPU teacher-distillation workflow remains available separately. A Vercel-hosted frontend cannot start these unauthenticated localhost jobs; production requires authenticated HTTPS job infrastructure.
- Stage 3.1 uses a *model* verifier plus deterministic checks, not an oracle for arbitrary task correctness. Machine-screened does not mean human-approved or guaranteed safe.
- There is currently **no automatic retry of a partially failed Stage 3.1 compilation** through the web interface. The original research CLI retains its `--resume` options for manual recovery.

### Local API contract

All state-changing requests must use JSON and a same-origin localhost request. Browser input never supplies file paths or arbitrary shell commands.

```text
POST /v1/stage31-jobs
  {source, kind:"skill", teacher_model, judge_model, count,
   max_api_calls, max_total_tokens, acknowledge_api_billing:true}
GET  /v1/stage31-jobs/{id}
GET  /v1/stage31-jobs/{id}/artifacts/plan
GET  /v1/stage31-jobs/{id}/artifacts/dimensions
POST /v1/stage31-jobs/{id}/approve
  {phase:"plan"|"dimensions", sha256:"...sha256...", confirm:true}
GET  /v1/stage31-jobs/{id}/candidates
GET  /v1/stage31-jobs/{id}/artifacts/audit
```

Approval is permitted only in the matching `awaiting_*_approval` state and must bind to the exact artifact digest that was displayed. Response status reports `completed_phases`, `phase`, usage and any failure.

## Testing

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p 'test_stage31_platform.py' -v
```

CI and mocked integration tests require no API key or PyTorch. They exercise the approval state machine, SHA mismatches, API host/origin restrictions, failure handling, model-call limits, and screened-data handoff. **Real paid cloud-model output has not been validated in CI**. Perform a controlled live pilot separately before considering PR #6 production-ready.
