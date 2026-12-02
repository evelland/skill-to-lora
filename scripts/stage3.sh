#!/usr/bin/env bash
# Stage 3 pilot. Only explicit invocation can incur teacher API charges.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SKILL:=skills/patch-review/SKILL.md}"
: "${RUN:=runs/stage3}"
: "${TEACHER:=gpt-6.2-astra}"
: "${JUDGE:=gpt-6.2-sol}"
: "${COUNT:=12}"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo 'Missing OPENAI_API_KEY; no requests made.' >&2
  exit 2
fi
python -m unittest discover -s tests -q
mkdir -p "$RUN"
if [[ ! -e "$RUN/plan.json" ]]; then
  python -u -m skill2lora.stage3 analyze --skill "$SKILL" --out "$RUN/plan.json" --model "$TEACHER"
fi
if [[ "${PLAN_OK:-0}" != "1" ]]; then
  echo 'Review the extracted rules in '"$RUN/plan.json"' before generating demonstrations.'
  echo 'Re-run with PLAN_OK=1 after confirming the plan captures the intended behavior.'
  exit 0
fi
python -u -m skill2lora.stage3 propose --skill "$SKILL" --plan "$RUN/plan.json" \
  --out "$RUN/scenarios.jsonl" --count "$COUNT" --model "$TEACHER" --resume
python -u -m skill2lora.stage3 demonstrate --skill "$SKILL" --plan "$RUN/plan.json" \
  --input "$RUN/scenarios.jsonl" --out "$RUN/demonstrations.jsonl" --model "$TEACHER" --resume
python -u -m skill2lora.stage3 verify --skill "$SKILL" --plan "$RUN/plan.json" \
  --input "$RUN/demonstrations.jsonl" --out "$RUN/checked.jsonl" --model "$JUDGE" --resume
if [[ ! -e "$RUN/review.jsonl" ]]; then
  python -m skill2lora.stage3 review-template \
    --input "$RUN/checked.jsonl" --out "$RUN/review.jsonl"
fi
python -m skill2lora.stage3 audit --skill "$SKILL" --plan "$RUN/plan.json" --input "$RUN/checked.jsonl"
echo 'Pilot complete: inspect and explicitly approve rows in '"$RUN/review.jsonl"
echo 'No training has been started. Follow STAGE3.md to approve, split, train and evaluate.'
