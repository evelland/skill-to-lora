#!/usr/bin/env bash
# One-time publishing helper (requires GitHub CLI authenticated on this machine).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="${REPO:-evelland/skill-to-lora}"
VISIBILITY="${VISIBILITY:-private}"
if ! command -v gh >/dev/null 2>&1; then
  echo 'GitHub CLI not found. Install it: brew install gh' >&2
  exit 1
fi
if ! gh auth status >/dev/null 2>&1; then
  echo 'Please authenticate once with: gh auth login' >&2
  exit 1
fi
if [[ ! -d .git ]]; then
  git init -b main
fi
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  git add .
  git commit -m 'Initial minimal Skill-to-LoRA demo'
fi
if git remote get-url origin >/dev/null 2>&1; then
  echo "Already has remote origin: $(git remote get-url origin)" >&2
  exit 1
fi
case "$VISIBILITY" in
  private) gh repo create "$REPO" --private --source=. --remote=origin --push ;;
  public) gh repo create "$REPO" --public --source=. --remote=origin --push ;;
  *) echo 'VISIBILITY must be private or public' >&2; exit 1 ;;
esac
printf 'Published: https://github.com/%s\n' "$REPO"
