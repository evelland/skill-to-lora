#!/usr/bin/env bash
# Zero-API, zero-GPU research checkpoint. Mirrors the essential CI path.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m compileall -q skill2lora tests
python -m skill2lora.stage31 --help >/dev/null
python -m skill2lora.capability_router --help >/dev/null
python -m skill2lora.learning_blueprint --help >/dev/null
python -m skill2lora.replay_experiment --help >/dev/null
if command -v node >/dev/null 2>&1; then
  node --check apps/web/app.js
else
  echo "NOTE: Node.js not present; browser JavaScript syntax check not run." >&2
fi
python -m unittest discover -s tests -v
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
python -m skill2lora generate-demo --out "$scratch/demo" \
  --train-per-family 2 --test-per-family 1
echo "PASS: offline compiler, replay/planner, platform tests and original demo fixture."
echo "No model API or LoRA training was performed."
