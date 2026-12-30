#!/usr/bin/env bash
# Resume E3 on Kaggle T4 x2 from a directory holding E3/latest.pt (a private dataset or the
# runs/ folder of a previous session's output) and leave a resumable runs/ folder in
# /kaggle/working.
#
#   kaggle_e3.sh INPUT_DIR STOP_STEP [pilot|train] [TIME_BUDGET_SECONDS]
#
# Disk: /kaggle/working keeps at most 20 GB of output and one checkpoint is ~7.7 GB. latest.pt is
# replaced atomically in place (old + .tmp = ~15.4 GB at peak), so best.pt lives in /tmp while
# training and is copied into /kaggle/working only after the trainer exits (latest + best = ~15.4 GB).
set -euo pipefail

input=${1:?Path to the checkpoint input directory containing E3/latest.pt}
stop=${2:?Absolute stop step}
mode=${3:-pilot}
budget=${4:-}
best_dir=/tmp/e3-best
case "$mode" in
  pilot) extra=(--skip-final-validation --latest-only) ;;
  train) extra=(--best-dir "$best_dir") ;;
  *) echo "Mode must be pilot or train" >&2; exit 2 ;;
esac
if [ -n "$budget" ]; then
  extra+=(--time-budget-seconds "$budget")
fi

run_root=/kaggle/working/runs
test -f "$input/E3/latest.pt"
test ! -e "$run_root/E3"
nvidia-smi
echo "cpus=$(nproc)"
free -g
df -h /kaggle/working /tmp
python_bin="$PWD/.venv/bin/python"
"$python_bin" -c 'import torch; assert torch.cuda.device_count() == 2 and torch.distributed.is_nccl_available(); print([torch.cuda.get_device_name(i) for i in range(2)])'
mkdir -p "$run_root/E3" "$best_dir"
cp "$input/E3/latest.pt" "$run_root/E3/"
for name in metrics.jsonl validation_samples; do
  if [ -e "$input/E3/$name" ]; then
    cp -a "$input/E3/$name" "$run_root/E3/"
  fi
done
if [ "$mode" = train ] && [ -f "$input/E3/best.pt" ]; then
  # Keep the previous best: this session only overwrites it when validation WER improves.
  cp "$input/E3/best.pt" "$best_dir/"
fi

export PYTHONPATH="$PWD/references/AVSRCocktail:$PWD/src"
export HF_HOME=${HF_HOME:-/tmp/vicocktail-hf}
export OMP_NUM_THREADS=2
unset HF_HUB_ENABLE_HF_TRANSFER
# The 10 s default read timeout killed a session at hour 10.9 (TimeoutError mid-shard on the train stream).
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
# Fewer fragmented blocks when clip lengths vary; leaves more headroom on the 15 GB T4.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# An update pulls all 32 microbatches before computing, so a 2-deep queue left ~30 clips to decode
# while the GPU idled (~4 s of a ~14 s update). 64 = two updates lets the reader thread decode the
# next update's clips during this one's forward/backward; it does not change samples or their order.
"$python_bin" -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module vicocktail_mohave.train --experiment E3 --run-dir "$run_root" \
  --resume --stop-at-step "$stop" --batch-size 1 --gradient-accumulation-steps 32 \
  --save-steps "${SAVE_STEPS:-250}" \
  --prefetch-batches "${PREFETCH_BATCHES:-64}" \
  "${extra[@]}" 2>&1 | tee "$run_root/E3/train.log"
if [ "$mode" = train ] && [ -f "$best_dir/best.pt" ]; then
  cp "$best_dir/best.pt" "$run_root/E3/best.pt"
fi
(
  cd "$run_root"
  sha256sum E3/*.pt > SHA256SUMS
)
du -sh "$run_root"
