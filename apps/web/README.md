# Web workbench

Minimal monochrome interface for technical users. Three sections only: `skill`, `data`, `pipeline`. No landing page and no frontend framework.

- **skill:** paste/import a `SKILL.md` or harness description; generate a versioned dry-run preview and export `plan.json`. Works without a backend on Vercel, using in-browser SHA-256. On localhost it uses the Python preview API.
- **data:** import Stage 3/3.1 `checked.jsonl` or `screened.jsonl`, inspect response and verifier output, approve/reject with a substantive note, then export `review.jsonl`. Uses memory only; refresh discards imported data unless exported.
- **pipeline:** truthful connection status for upcoming orchestration, model training, evaluation and packaging. No fake execution controls.

## Run locally

From the repository root:

```bash
python -m skill2lora.platform.cli serve
# http://127.0.0.1:8000/#define
```

## Vercel

Import GitHub repository into Vercel, set **Root Directory** to `apps/web`, **Framework Preset** to `Other`, no build command. The committed `vercel.json` contains security headers. The static deployed frontend does not run the Python API or create jobs.

## Design notes

Keep the experience terse and functional: black/white/gray only, mono typography, high contrast, no cards for empty features, minimal labels, and user actions as the visual hierarchy. Preserve keyboard access and mobile layout. `Cmd/Ctrl+Enter` previews a skill from its editor.

Do not store unreviewed generated data on a public endpoint. Any future Vercel-to-backend connection needs authentication, user permission, concurrency controls and explicit costs.
