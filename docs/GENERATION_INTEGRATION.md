# Local generation bridge (Phase B.1)

The workbench now talks to **the real existing `skill2lora.core.distill` function** via a bounded background job in the local Python HTTP server. A result is a teacher-generated *candidate*, not an independently verified Stage 3.1 label.

## Run

From the repository root. Python 3.10–3.12 is recommended for Intel macOS; generation also requires sufficient RAM for the model:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Browser preview and tests (no ML dependencies):
python -m pip install -e .
python -m unittest discover -s tests -v

# To enable real local teacher generation, install ONE matching extra:
# Intel Mac (uname -m is x86_64): python -m pip install -e ".[teacher-intel]"
# Apple Silicon or supported Linux: python -m pip install -e ".[teacher]"
python -m skill2lora.platform.cli serve
```

Check `uname -m` before installing model extras. On Intel macOS, official PyTorch x86_64 wheels stop at 2.2.2, so the `teacher-intel` extra pins that version, NumPy 1.x, and a compatible Transformers/PEFT/Accelerate set. An Intel Mac runs generation on CPU and may be slow. 

Open `http://127.0.0.1:8000/#define`. In `skill`, import `skills/inbox-triage/SKILL.md` and `examples/inbox-triage-prompts.jsonl`, select a local/Hugging Face model and device, then click `generate`. The first run may download model weights. A single local job scheduler launches the model in an isolated child process, and the page polls until completion. On completion, candidate rows automatically open in `data/`; you can download `unverified.jsonl` from the skill tab. Generated outputs are **not train-ready** and cannot be marked approved without independent verification.

You can also import a locally produced Stage 3.1 `checked.jsonl` / `screened.jsonl` directly into `data/` for review; those records carry their original verifier results. Stage 3.1's code is not yet in the repository and **is not invoked** by this bridge. The sample prompts demonstrate wiring; they are not an independent evaluation set.

## Local HTTP contract

`POST /v1/generation-jobs` accepts JSON:

```json
{
  "source": "# Skill instructions\nReturn only JSON.",
  "kind": "skill",
  "prompts": [{"id": "scenario-1", "prompt": "Route this request..."}],
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "device": "cpu",
  "max_new_tokens": 256
}
```

Returns `202` with `job_id`, `status`, `skill_sha256`, `count` and backend label. Poll `GET /v1/generation-jobs/{job_id}` until `completed` or `failed`, then fetch `GET /v1/generation-jobs/{job_id}/candidates` for unverified rows. Inputs are bounded: 64 prompts, 5,000 characters each and 80,000-character skill. One model job executes at a time. Outputs intentionally lack `verifier.passed=true`.

The server binds only to `127.0.0.1`, uses in-memory jobs and temporary local files, and has no accounts or durable storage. Model inference runs in a separate process so a native Apple MPS crash marks the job as failed without aborting the HTTP server. The default device is CPU; MPS and auto remain opt-in. MPS failures may require matching your macOS and PyTorch versions; do not assume MPS availability means all operations work. **Never expose it to the internet.** Jobs disappear on process exit; running jobs may continue after closing the browser.

## Production architecture (next)

Vercel continues to host only `apps/web`. The public site disables generation without a protected worker, and does not expose an API key or call an unauthenticated GPU server. Remote generation requires authenticated users, a durable queue, result storage, quotas/cost approvals and authenticated HTTPS job endpoints. Do not broaden the local bind or enable open CORS as a shortcut.

## Stage 3.1 integration (next)

Once the real local `skill2lora.stage31` implementation **and its tests** are committed:

1. Introduce a Stage31Generator adapter behind the generation job interface; do not guess CLI flags.
2. Replace manual prompt upload with `plan → dimensions → scenarios → label → verify`, retaining source hashes, provenance and group/pair splits.
3. Add explicit teacher budgets, retry limits, progress and cancellation.
4. Preserve the verifier and quality-screen schema so the UI can export approved, verified examples.
5. Continue independent held-out evaluation; do not use teacher labels as the gold standard.

Do not label legacy teacher distillation as Stage 3.1 verification.
