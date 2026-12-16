#!/bin/bash
# Full SFT of Qwen3.5-4B on one ablation set, with the recipe of the main run
# (full-lr5e-5-2ep): 16k packed rows, global batch 16, lr 5e-5, 2 epochs, validated on the
# same val.jsonl. prepare_ablation_sets.py writes the sets.
#
# Usage: SETS_DIR=<dir with the sets> OUTPUT_ROOT=<checkpoint dir> \
#          bash train/ablations/run_ablation.sh RUN_NAME DATA_FILE
#   e.g. ... run_ablation.sh ctrl-nopref-lr5e-5-2ep no_preferences.jsonl
#
# GPUS (default 4) sets the GPU count; train.py derives the gradient accumulation from it, so
# the optimization is the same at any count (the ablations ran on 2). VENV_DIR and
# UV_CACHE_DIR (default under /tmp) say where setup_env.sh builds the environment. On
# Blackwell (B200/B300) FlashAttention-2 is used, as FlashAttention-3 is Hopper-only.
# TRAIN_EXTRA adds train.py arguments (another base model, --set overrides, --max-steps).
# A failed attempt is retried twice, each resuming from the latest checkpoint.
set -euo pipefail
RUN=$1
DATA=$2
: "${SETS_DIR:?set SETS_DIR to the directory prepare_ablation_sets.py wrote}"
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to where checkpoints go}"
GPUS=${GPUS:-4}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

nvidia-smi --query-gpu=name,driver_version --format=csv
# The trainer pins torch built for CUDA 13.0, which needs a 580+ driver; older drivers get
# the CUDA 12.8 build of the same torch.
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n 1p | cut -d. -f1)
if [ "$DRIVER" -ge 580 ]; then export UV_TORCH_BACKEND=cu130; else export UV_TORCH_BACKEND=cu128; fi
echo "driver $DRIVER -> $UV_TORCH_BACKEND"
ATTN=""
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n 1p)
case "$GPU_NAME" in *B200*|*B300*) ATTN="--set attn_implementation=flash_attention_2" ;; esac
echo "attention override: ${ATTN:-none}"

# setup_env.sh installs Cut Cross Entropy from a git URL.
command -v git > /dev/null || { echo "git is required by setup_env.sh" >&2; exit 1; }
command -v uv > /dev/null || pip install -q uv
export VENV_DIR=${VENV_DIR:-/tmp/train-venv} UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/uv-cache}
bash "$CODE/setup_env.sh"
source "$VENV_DIR/bin/activate"

cd "$CODE"
for attempt in 1 2 3; do
  RESUME=""
  ls -d "$OUTPUT_ROOT/$RUN"/checkpoint-* > /dev/null 2>&1 && RESUME="--resume"
  if python3 train.py $RESUME --run-name "$RUN" --gpus "$GPUS" --method full \
      --data "$SETS_DIR/$DATA" --val-data "$SETS_DIR/val.jsonl" \
      --seq-len 16384 --global-batch 16 --lr 5e-5 --epochs 2 \
      --output-root "$OUTPUT_ROOT" --no-wandb --set save_total_limit=1 $ATTN ${TRAIN_EXTRA:-}; then
    echo "training finished"
    exit 0
  fi
  echo "attempt $attempt failed"
  sleep $((60 * attempt))
done
exit 1
