# API — local interface boundary

Implementation: `skill2lora/platform/api.py` (stdlib HTTP server, **localhost only**, no cloud calls). Endpoints are `GET /health`, `POST /v1/specs/inspect`, `POST /v1/compilations/preview`.

Contract: `{ "source": "...", "kind": "skill", "method": "auto" }`. This does not create a job, charge the user, or train a model. Future authenticated job creation, storage, cancellation, quotas and worker logic belong behind a reviewed API revision. Do not expose this development server on the public internet.
