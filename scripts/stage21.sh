#!/usr/bin/env bash
# Safe, restartable Stage 2.1. Uses the existing Python/MPS environment and never overwrites Stage 1/2 artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
R="${RUN_DIR:-runs/stage21}"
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
python -u - <<'PY'
import platform, torch
print("Environment:", platform.machine(), "macOS", platform.mac_ver()[0],
      "PyTorch", torch.__version__, "MPS", torch.backends.mps.is_available(), flush=True)
if platform.system() == "Darwin" and platform.machine() != "arm64":
    raise SystemExit("Use native ARM64 Python, not Rosetta.")
PY
python -m unittest discover -s tests -v
if [[ ! -f "$R/data/manifest.json" ]]; then
  python -m skill2lora.stage21 generate --out "$R/data" --train-count "$TRAIN_COUNT" --test-count "$TEST_COUNT"
fi
for arm in control curriculum; do
  if [[ ! -f "$R/$arm/adapter_config.json" ]]; then
    python -u -m skill2lora train --data "$R/data/${arm}_train.jsonl" --out "$R/$arm" \
      --device "$DEVICE" --model "$MODEL" --steps "$STEPS" --grad-accum "$GRAD_ACCUM"
  fi
done
for split in dev iid paraphrase composition joint override counterfactual; do
  if [[ ! -f "$R/eval/$split.json" ]]; then
    python -u -m skill2lora.stage21 evaluate --run "$R" --split "$split" --model "$MODEL" --device "$DEVICE"
  fi
done
if [[ ! -f "$R/report.md" ]]; then
  python -m skill2lora.stage21 report --run "$R"
fi
printf '\nStage 2.1 finished; report: %s/report.md\n' "$R"
