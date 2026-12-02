# Contributing to Skill-to-LoRA

Our goal is **a navigable senior-design monorepo with independent workstreams and a reproducible end-to-end experiment**, not an unnecessarily large production stack.

## Get started

```bash
git clone https://github.com/evelland/skill-to-lora.git
cd skill-to-lora
python -m unittest discover -s tests -v
python -m skill2lora.platform.cli preview skills/inbox-triage/SKILL.md
```

The local preview requires only Python 3.11+. The original model-backed training needs a separate virtual environment and dependencies from `pyproject.toml`. Avoid upgrading a teammate's working MPS/PyTorch installation to run platform UI tests.

## Working agreement

- Each issue has one owner, a demonstrable outcome, acceptance tests and dependencies. No owner is assigned until the team agrees.
- Use feature branches (`feature/area-description`) and focused PRs. Preserve the working base commands and their offline tests.
- Update [cross-component contracts](docs/CONTRACTS.md) before making incompatible interface changes. Request review from impacted areas.
- Include exact model/dataset revisions, source hashes, seeds, observed costs and known limitations for model-backed experiments.
- Never commit API keys, real customer data, complete private source code, model binaries or local generated runs.
- No API calls, training, deployments, or model execution without explicit invocation, user consent and a budget. Validate text as **untrusted input**.
- For faculty updates, distinguish **implemented**, **tested only offline**, **experimentally measured**, and **planned**.

## Definition of done

All offline tests pass; failures are explained and reproduced; affected contracts/docs are updated; new stages preserve provenance, review and overwrite safety; and a teammate can reproduce the deliverable from the PR alone. Do not merge a product UI that claims training finished when it only generated a plan.

## Key documents

[Architecture](docs/ARCHITECTURE.md) · [Workstreams](docs/WORKSTREAMS.md) · [Migration](docs/MIGRATION.md) · [Roadmap](docs/ROADMAP.md).
