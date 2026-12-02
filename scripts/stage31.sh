#!/usr/bin/env bash
# Stage 3.1. No student training; only paid cloud teacher and verifier after approval.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SKILL:=skills/patch-review/SKILL.md}"
: "${PLAN:=runs/stage3/plan.json}"
: "${RUN:=runs/stage31}"
: "${TEACHER:=gpt-6.2-astra}"
: "${JUDGE:=gpt-6.2-sol}"
: "${COUNT:=50}"
python -m unittest discover -s tests -q
if [[ ! -f "$PLAN" ]]; then
  echo "Missing Stage 3 plan at $PLAN; run stage3 analysis first." >&2
  exit 2
fi
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo 'Missing OPENAI_API_KEY in this shell. No paid requests made.' >&2
  exit 2
fi
mkdir -p "$RUN"
if [[ ! -e "$RUN/dimensions.json" ]]; then
  python -u -m skill2lora.stage31 dimensions --skill "$SKILL" \
      --plan "$PLAN" --dimensions "$RUN/dimensions.json" \
      --out "$RUN/dimensions.json" --model "$TEACHER"
fi
if [[ "${DIMENSIONS_OK:-0}" != "1" ]]; then
  echo "Review $RUN/dimensions.json, especially source quotes, values, and coverage risks."
  echo "Then run with DIMENSIONS_OK=1 to generate $COUNT candidates (billable API calls)."
  exit 0
fi
python -u -m skill2lora.stage31 propose --skill "$SKILL" --plan "$PLAN" \
    --dimensions "$RUN/dimensions.json" --out "$RUN/scenarios.jsonl" \
    --count "$COUNT" --model "$TEACHER" --resume
python -u -m skill2lora.stage3 demonstrate --skill "$SKILL" --plan "$PLAN" \
    --input "$RUN/scenarios.jsonl" --out "$RUN/demonstrations.jsonl" \
    --model "$TEACHER" --resume
python -u -m skill2lora.stage3 verify --skill "$SKILL" --plan "$PLAN" \
    --input "$RUN/demonstrations.jsonl" --out "$RUN/checked.jsonl" \
    --model "$JUDGE" --resume
python -u -m skill2lora.stage31 verify-pairs --skill "$SKILL" --plan "$PLAN" \
    --dimensions "$RUN/dimensions.json" --input "$RUN/checked.jsonl" \
    --out "$RUN/pairs_checked.jsonl" --model "$JUDGE" --resume
if [[ ! -e "$RUN/screened.jsonl" ]]; then
  python -m skill2lora.stage31 screen --skill "$SKILL" --plan "$PLAN" \
    --dimensions "$RUN/dimensions.json" --input "$RUN/checked.jsonl" \
    --pair-reviews "$RUN/pairs_checked.jsonl" --out "$RUN/screened.jsonl"
fi
if [[ ! -e "$RUN/review.jsonl" ]]; then
  python -m skill2lora.stage3 review-template --input "$RUN/screened.jsonl" \
    --out "$RUN/review.jsonl"
fi
if [[ ! -e "$RUN/audit.json" ]]; then
  python -m skill2lora.stage31 audit --input "$RUN/screened.jsonl" \
    --dimensions "$RUN/dimensions.json" --out "$RUN/audit.json"
fi
echo "Pilot complete: review $RUN/audit.md and annotate $RUN/review.jsonl."
echo 'Nothing was human approved or fine-tuned automatically.'
