#!/usr/bin/env bash
set -euo pipefail

input=${1:?Path to the checkpoint input directory containing E3/latest.pt}
stop=${2:?Absolute stop step}
mode=${3:-pilot}
case "$mode" in
  pilot) extra=(--skip-final-validation) ;;
  train) extra=() ;;
  *) echo "Mode must be pilot or train" >&2; exit 2 ;;
esac

run_root=/kaggle/working/runs
test -f "$input/E3/latest.pt"
test ! -e "$run_root/E3"
nvidia-smi
python_bin="$PWD/.venv/bin/python"
"$python_bin" -c 'import torch; assert torch.cuda.device_count() == 2 and torch.distributed.is_nccl_available(); print([torch.cuda.get_device_name(i) for i in range(2)])'
mkdir -p "$run_root/E3"
cp "$input/E3/latest.pt" "$run_root/E3/"
if [ -f "$input/E3/metrics.jsonl" ]; then
  cp "$input/E3/metrics.jsonl" "$run_root/E3/"
fi
if [ -d "$input/E3/validation_samples" ]; then
  cp -a "$input/E3/validation_samples" "$run_root/E3/"
fi

export PYTHONPATH="$PWD/references/AVSRCocktail:$PWD/src"
export HF_HOME=${HF_HOME:-/tmp/vicocktail-hf}
export OMP_NUM_THREADS=2
unset HF_HUB_ENABLE_HF_TRANSFER
"$python_bin" -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module vicocktail_mohave.train --experiment E3 --run-dir "$run_root" \
  --resume --stop-at-step "$stop" --batch-size 1 --gradient-accumulation-steps 32 \
  --latest-only "${extra[@]}" 2>&1 | tee "$run_root/E3/train.log"
(
  cd "$run_root"
  sha256sum E3/latest.pt > SHA256SUMS
)
