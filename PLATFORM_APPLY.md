# Apply the Skill-to-LoRA platform scaffold to the new GitHub repository

This patch is designed for the **existing** `evelland/skill-to-lora` repository. It **does not** modify `skill2lora/core.py`, `fixture.py`, `__main__.py`, `pyproject.toml`, `scripts/demo.sh`, or the original offline tests.

It **does** replace the root `README.md` and `.gitignore` with expanded platform versions. Previous versions remain in Git history. All other paths are additive, so a fresh checkout is recommended.

## Recommended: apply in a fresh checkout

```bash
# Create a separate checkout so your local Stage 3.1 work remains untouched
mkdir -p ~/Projects
cd ~/Projects
git clone https://github.com/evelland/skill-to-lora.git skill-to-lora-platform
cd skill-to-lora-platform
git switch -c refactor/collaborative-platform
unzip -o ~/Downloads/skill-to-lora-platform-scaffold.zip -d .
python -m unittest discover -s tests -v
python -m skill2lora.platform.cli preview skills/inbox-triage/SKILL.md
python -m skill2lora.platform.cli serve
# Open http://127.0.0.1:8000; Ctrl+C to stop
```

Inspect changes before publishing (especially `.gitignore`, README, and any API keys in the working directory):

```bash
git status --short
git diff --stat
git add README.md .gitignore CONTRIBUTING.md PLATFORM_APPLY.md apps docs research skill2lora/platform skill2lora/specification skill2lora/compiler skill2lora/finetuning skill2lora/weightspace skill2lora/evaluation skill2lora/delivery skill2lora/orchestration tests/test_platform.py scripts/inventory-local-stage-files.sh .github/pull_request_template.md .github/ISSUE_TEMPLATE
git commit -m "Scaffold collaborative Skill-to-LoRA platform"
git push -u origin refactor/collaborative-platform
```

Then open a draft PR to `main` (with GitHub CLI if available):

```bash
gh pr create --draft --base main --head refactor/collaborative-platform \
  --title "Refactor Skill-to-LoRA for collaborative platform development" \
  --body "Platform architecture, local web/API/CLI preview, contracts, workstreams, docs and tests. Preserves original demo. Stage 2–3.1 import is a follow-up PR."
```

The existing `.github/workflows/ci.yml` runs `unittest discover` on GitHub; it will automatically test the new platform module alongside the old pipeline tests. There is no paid API or model training in this patch.

## Bring the local advanced stages in separately

Run:

```bash
bash scripts/inventory-local-stage-files.sh ~/Downloads/skill-to-lora
```

This only **lists** which Stage 2–3.1 files exist locally and are absent/different in the new checkout. See `docs/MIGRATION.md`. The correct next task is to import the actual working source and tests in a new PR, verifying compatibility with the published `core.py` and preserving `.venv`, `runs/`, checkpoints, credentials, and old experiment reproducibility outside Git.

## GitHub connector limitation

The GitHub integration was able to **read** `evelland/skill-to-lora` but returned HTTP 403 when asked to **create a branch**. GitHub App repository access may need to be expanded to this newly created repo before direct assistant commits/PRs can work. No remote file was changed.
