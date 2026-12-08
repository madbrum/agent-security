#!/usr/bin/env bash
# Creates train/.venv with a pinned axolotl stack for Qwen3.5 fine-tuning.
# Usage: bash setup_env.sh            (idempotent; re-run to repair)
#        VENV_DIR=/local/disk/venv UV_CACHE_DIR=/local/disk/uv-cache bash setup_env.sh
# Installing onto a network filesystem (weka/NFS) is slow (~70k small files); a venv on
# local disk installs in minutes. train.py uses $VIRTUAL_ENV if active, else train/.venv.
set -euo pipefail

TRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-$TRAIN_DIR/.venv}"

AXOLOTL_VERSION="0.21.1"
TORCH_VERSION="2.13.0"
TORCHVISION_VERSION="0.28.0"  # Qwen3.5 checkpoints ship a VLM processor that needs it
export UV_TORCH_BACKEND="${UV_TORCH_BACKEND:-cu130}"

command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }

# These would otherwise redirect installs into the system interpreter.
unset UV_SYSTEM_PYTHON UV_BREAK_SYSTEM_PACKAGES

[[ -x "$VENV_DIR/bin/python" ]] || uv venv --python 3.12 "$VENV_DIR"
PY="$VENV_DIR/bin/python"

# torch must be present before axolotl because of --no-build-isolation.
uv pip install --python "$PY" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" setuptools wheel ninja packaging
# fla: FLA kernels (+tilelang) for packed / context-parallel Gated DeltaNet layers.
# ringmaster: context parallelism for long sequences on multi-GPU.
# flash-attn is intentionally not installed: transformers pulls the prebuilt
# kernels-community/flash-attn2 hub kernel on first use.
uv pip install --python "$PY" --no-build-isolation \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" \
  "axolotl[fla,ringmaster]==$AXOLOTL_VERSION"
# Cut Cross Entropy (fused lm_head + loss); version pinned by axolotl's cutcrossentropy_install.py.
uv pip install --python "$PY" \
  "cut-cross-entropy[transformers] @ git+https://github.com/axolotl-ai-cloud/ml-cross-entropy.git@v0.2.0"

"$PY" - <<'EOF'
import torch, transformers, axolotl, fla, cut_cross_entropy.transformers
print(f"torch {torch.__version__} (cuda {torch.version.cuda}), transformers {transformers.__version__}, "
      f"axolotl {axolotl.__version__}, fla {fla.__version__}, gpus={torch.cuda.device_count()}")
EOF
echo "Environment ready: source $VENV_DIR/bin/activate"
