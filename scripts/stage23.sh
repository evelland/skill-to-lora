#!/usr/bin/env bash
# Stage 2.3. Reuses byte-identical Stage 2.2 data; never reinstalls dependencies.
# RUN_3B=auto runs 3B only when conservative M2 memory and disk checks pass.
# RUN_3B=0 skips 3B; RUN_3B=force explicitly overrides the conservative gate.
set -euo pipefail
cd "$(dirname "$0")/.."
R="${RUN_DIR:-runs/stage23}"
SOURCE="${SOURCE_RUN:-runs/stage22}"
DEVICE="${DEVICE:-auto}"
EPOCHS="${EPOCHS:-3}"
RUN_3B="${RUN_3B:-auto}"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
export PYTHONUNBUFFERED=1
ulimit -c 0 || true
python - <<'PY'
import platform, torch
print('System:', platform.machine(), platform.mac_ver()[0], 'torch:', torch.__version__,
      'MPS:', torch.backends.mps.is_available(), flush=True)
if platform.system() == 'Darwin' and platform.machine() != 'arm64':
    raise SystemExit('Use the working native arm64 venv; Rosetta cannot train on MPS')
PY
python -m unittest discover -s tests -q
python -m skill2lora.stage23 prepare --source "$SOURCE" --run "$R"
# Without an incomplete training record, an interrupted step may have left an
# adapter directory; archive it rather than throwing away potentially useful files.
recover_train() {
  local folder="$1"
  if [[ -d "$folder" && ! -f "$folder/training.json" ]]; then
    local suffix
    suffix="$(date +%Y%m%d%H%M%S)"
    mv "$folder" "$folder.incomplete.$suffix"
    echo "Preserved incomplete training directory: $folder.incomplete.$suffix"
  fi
}
recover_train "$R/train_3000"
if [[ ! -f "$R/train_3000/training.json" ]]; then
  python -m skill2lora.stage23 train --run "$R" --size 3000 \
    --device "$DEVICE" --epochs "$EPOCHS"
fi
for SPLIT in iid paraphrase composition joint override counterfactual; do
  if [[ ! -f "$R/eval/$SPLIT.small.json" ]]; then
    python -m skill2lora.stage23 evaluate --run "$R" --split "$SPLIT" \
      --size 3000 --device "$DEVICE"
  fi
done
ALLOW_LARGE=0
case "$RUN_3B" in
  0|no|false) echo 'Skipping 3B per RUN_3B=0.' ;;
  force)
    echo 'WARNING: forced 3B training, bypassing RAM/disk advisory. OOM may abort the process.'
    ALLOW_LARGE=1 ;;
  auto|1|yes|true)
    if [[ "$DEVICE" == 'cuda' ]] || python -m skill2lora.stage23 hardware --check; then
      ALLOW_LARGE=1
    else
      echo '3B training skipped: available RAM or disk is below conservative 24 GB / 12 GiB threshold.'
      echo 'For a lower-memory Mac, use 4-bit MLX QLoRA or a cloud GPU instead of unquantized MPS.'
      echo 'Your 0.5B/3000 report is still available; do not force 3B casually.'
    fi ;;
  *) echo "Invalid RUN_3B=$RUN_3B (choose auto, 0, or force)" >&2; exit 2 ;;
esac
if [[ "$ALLOW_LARGE" == '1' ]]; then
  recover_train "$R/train_1200"
  if [[ ! -f "$R/train_1200/training.json" ]]; then
    echo 'Running isolated 3B forward/backward/optimizer smoke test.'
    if python -m skill2lora.stage23 smoke --run "$R" --device "$DEVICE"; then
      if ! python -m skill2lora.stage23 train --run "$R" --size 1200 \
          --device "$DEVICE" --epochs "$EPOCHS"; then
        echo "3B training failed after smoke; keeping 0.5B results and partial report."
        ALLOW_LARGE=0
      fi
    else
      echo '3B smoke test failed. Preserving 0.5B results; skipping 3B training.'
      ALLOW_LARGE=0
    fi
  fi
  if [[ "$ALLOW_LARGE" == '1' ]]; then
    for SPLIT in iid paraphrase composition joint override counterfactual; do
      if [[ ! -f "$R/eval/$SPLIT.large.json" ]]; then
        if ! python -m skill2lora.stage23 evaluate --run "$R" --split "$SPLIT" \
            --size 1200 --device "$DEVICE"; then
          echo "3B evaluation failed on $SPLIT. Preserving results completed so far."
          break
        fi
      fi
    done
  fi
fi
python -m skill2lora.stage23 report --run "$R" --reference "$SOURCE" --refresh
echo "Done. Report: $R/report.md"
