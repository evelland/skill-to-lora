#!/usr/bin/env bash
# Read-only inventory of advanced local stages. Does not copy files, expose keys,
# or alter the canonical Git repository.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SOURCE="${1:-$HOME/Downloads/skill-to-lora}"
if [[ ! -d "$SOURCE/skill2lora" ]]; then
  echo "Missing skill2lora/ in source: $SOURCE" >&2
  exit 2
fi
printf 'Canonical checkout: %s\nLocal stage source: %s\n' "$ROOT" "$SOURCE"
for f in "$SOURCE"/skill2lora/stage*.py "$SOURCE"/skill2lora/stage*_*.py \
         "$SOURCE"/skill2lora/train22.py "$SOURCE"/skill2lora/data22.py \
         "$SOURCE"/skill2lora/generalization.py "$SOURCE"/skill2lora/skillprep.py "$SOURCE"/skill2lora/runbook.py \
         "$SOURCE"/tests/test_stage*.py "$SOURCE"/scripts/stage*.sh \
         "$SOURCE"/skills/release-runbook/SKILL.md "$SOURCE"/skills/release-runbook/SHORT.md; do
  [[ -f "$f" ]] || continue
  rel="${f#"$SOURCE"/}"
  if [[ -f "$ROOT/$rel" ]]; then
    if cmp -s "$f" "$ROOT/$rel"; then
      status="same"
    else
      status="DIFFERENT - review before overwriting"
    fi
  else
    status="not yet imported"
  fi
  printf '%-44s %s\n' "$rel" "$status"
done
printf '\nRead-only inventory complete. See docs/MIGRATION.md before importing.\n'
