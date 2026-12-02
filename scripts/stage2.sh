#!/usr/bin/env bash
# Reproducible, unattended Stage 2. Never overwrites the Stage 1 runs/demo outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
R="${RUN_DIR:-runs/stage2}"
DEVICE="${DEVICE:-auto}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
STEPS="${STEPS:-320}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
TRAIN_COUNT="${TRAIN_COUNT:-320}"
TEST_COUNT="${TEST_COUNT:-36}"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python - <<'PY'
import platform, torch
print("Using", platform.machine(), "PyTorch", torch.__version__, "MPS", torch.backends.mps.is_available(), flush=True)
if platform.system() == "Darwin" and platform.machine() != "arm64":
    raise SystemExit("Native arm64 Python required on an M-series Mac; do not use Rosetta.")
PY
python -m unittest discover -s tests -v
if [[ ! -f "$R/data/manifest.json" ]]; then
  python -m skill2lora.stage2 generate --out "$R/data" --train-count "$TRAIN_COUNT" --test-count "$TEST_COUNT"
fi
if [[ ! -f "$R/adapter/adapter_config.json" ]]; then
  python -u -m skill2lora train --data "$R/data/train.jsonl" --out "$R/adapter" \
    --device "$DEVICE" --model "$MODEL" --steps "$STEPS" --grad-accum "$GRAD_ACCUM"
fi
for split in dev iid paraphrase composition override; do
  if [[ ! -f "$R/eval/$split.json" ]]; then
    python -u -m skill2lora.stage2 evaluate --run "$R" --split "$split" --model "$MODEL" --device "$DEVICE"
  fi
done
if [[ ! -f "$R/report.md" ]]; then
  python -m skill2lora.stage2 report --run "$R"
fi
printf '\nStage 2 complete: %s/report.md\n' "$R"
