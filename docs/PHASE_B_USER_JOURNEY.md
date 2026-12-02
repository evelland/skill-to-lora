# Phase B — workbench UX

The website is a compact technical workspace rather than a landing page. Reference: the user's Late Night app (functional tabs and lists). The current visual interpretation is monochrome, terminal-adjacent, and deliberately lightweight.

## Information architecture

| Tab | User action | Backend status |
| --- | --- | --- |
| `skill` | Paste, import, preview, locally import prompts and generate unverified teacher labels | Local Python worker; static preview on Vercel |
| `data` | Import Stage 3.1 checked rows or receive teacher candidates, inspect and review | Browser-only queue; unverified rows cannot be approved |
| `pipeline` | See intended compilation and adaptation stages | Status only; no execution |

No overview page, onboarding flow, or explanatory feature cards. The interface displays one current task at a time, with controls close to their output.

## Next integration

1. Connect the skill preview to a versioned, authenticated compile-job endpoint rather than automatically invoking a model.
2. Expose generated candidates in the existing review queue with immutable source hashes and clear approval gates.
3. Add job activity (progress, budget, cancel, retry) and explicitly distinguish paid API steps from offline operations.
4. Unlock train, evaluate, and delivery actions only when the backend actually implements them; don't simulate success in the UI.

Frontend on Vercel; Python compiler and GPU workers hosted separately. Keep CSP, payload limits, and no-secret browser storage. Source content and unreviewed records remain local in the present version.

Local teacher distillation is connected via `/v1/generation-jobs`; authenticated hosted jobs and Stage 3.1 verification are still pending. See [generation integration](GENERATION_INTEGRATION.md).
