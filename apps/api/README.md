# API — local interface boundary

Implementation: `skill2lora/platform/api.py` (stdlib HTTP server, **localhost only**, no cloud calls). Endpoints are `GET /health`, `POST /v1/specs/inspect`, `POST /v1/compilations/preview`.

Contract: `{ "source": "...", "kind": "skill", "method": "auto" }`. This does not create a job, charge the user, or train a model. Future authenticated job creation, storage, cancellation, quotas and worker logic belong behind a reviewed API revision. Do not expose this development server on the public internet.

## Local teacher generation

`POST /v1/generation-jobs` starts bounded, in-memory distillation; `GET /v1/generation-jobs/{id}` polls status and `GET /v1/generation-jobs/{id}/candidates` returns **unverified** candidates. The localhost server is not authenticated and must never be public. See [generation integration](../../docs/GENERATION_INTEGRATION.md).
