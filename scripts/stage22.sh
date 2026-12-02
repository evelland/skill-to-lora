#!/usr/bin/env bash
# Stage 2.2: existing native-ARM64/MPS environment, no installs or overwrites.
set -euo pipefail
cd "$(dirname "$0")/.."
R="${RUN_DIR:-runs/stage22}"
DEVICE="${DEVICE:-auto}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
EPOCHS="${EPOCHS:-3}"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python -u - <<'PY'
import platform, torch
print('System:', platform.machine(), platform.mac_ver()[0], 'torch:', torch.__version__,
      'MPS available:', torch.backends.mps.is_available(), flush=True)
if platform.system() == 'Darwin' and platform.machine() != 'arm64':
    raise SystemExit('Use native ARM64 Python; Rosetta/MPS is unsupported here')
PY
python -m unittest discover -s tests -v
if [[ ! -f "$R/data/manifest.json" ]]; then
  python -u -m skill2lora.stage22 generate --out "$R/data"
fi
for N in 320 1200; do
  if [[ -d "$R/train_$N" && ! -f "$R/train_$N/training.json" ]]; then
    mv "$R/train_$N" "$R/train_$N.incomplete.$(date +%Y%m%d%H%M%S)"
    echo "Preserved interrupted train_$N artifacts; restarting training cleanly"
  fi
  if [[ ! -f "$R/train_$N/training.json" ]]; then
    python -u -m skill2lora.stage22 train --run "$R" --size "$N" --model "$MODEL" \
      --device "$DEVICE" --epochs "$EPOCHS"
  fi
done
for SPLIT in iid paraphrase composition joint override counterfactual; do
  if [[ ! -f "$R/eval/$SPLIT.json" ]]; then
    python -u -m skill2lora.stage22 evaluate --run "$R" --split "$SPLIT" \
      --model "$MODEL" --device "$DEVICE"
  fi
done
if [[ ! -f "$R/report.md" ]]; then
  python -m skill2lora.stage22 report --run "$R"
fi
printf '\nDone. See %s/report.md\n' "$R"
