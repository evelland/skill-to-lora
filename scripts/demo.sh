#!/usr/bin/env bash
# One-shot unattended demonstration. From repository root: bash scripts/demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE="${DEVICE:-auto}"
STEPS="${STEPS:-60}"
R="${RUN_DIR:-runs/demo}"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "x86_64" ]]; then
  python -m pip install -e ".[teacher-intel]"
else
  python -m pip install -e ".[teacher]"
fi
python -m unittest discover -s tests -v

if [[ ! -f "$R/data/manifest.json" ]]; then
  python -m skill2lora generate-demo --out "$R/data"
fi
if [[ ! -f "$R/adapter/adapter_config.json" ]]; then
  python -m skill2lora train --data "$R/data/train.jsonl" --out "$R/adapter" \
    --device "$DEVICE" --steps "$STEPS"
fi
if [[ ! -f "$R/comparison.json" ]]; then
  python -m skill2lora evaluate --test "$R/data/test.jsonl" \
    --adapter "$R/adapter" --out "$R/comparison.json" --device "$DEVICE"
fi
if [[ ! -f "$R/report.md" ]]; then
  python -m skill2lora report --comparison "$R/comparison.json" --out "$R/report.md"
fi
printf '\nCompleted. Read %s/report.md and %s/comparison.json\n' "$R" "$R"
