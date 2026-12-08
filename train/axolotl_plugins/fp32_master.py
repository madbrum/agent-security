"""fp32 master weights for full-parameter SFT under FSDP2.

axolotl loads the model in bf16 when `bf16: true`, and its FSDP2 prepare patch skips
accelerate's upcast of trainable params, so full SFT would otherwise run pure-bf16 AdamW
(updates ~lr*1e-5 fall below bf16 resolution and are rounded away). This plugin upcasts
trainable params to fp32 before FSDP wraps the model; FSDP2's MixedPrecisionPolicy still
computes in bf16, while params, grads and optimizer state stay fp32. The final exported
model is cast back to bf16.

No-op for adapter runs (LoRA weights are already fp32, the frozen base stays bf16).
"""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from axolotl.integrations.base import BasePlugin
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)


def _is_global_rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _has_fp32_tensors(path: Path) -> bool:
    with safe_open(str(path), "pt") as f:
        return any(f.get_slice(k).get_dtype() == "F32" for k in f.keys())


def _cast_export_to_bf16(output_dir: Path) -> None:
    shards = sorted(output_dir.glob("*.safetensors"))
    shards = [s for s in shards if not s.name.startswith("adapter_")]
    if not any(_has_fp32_tensors(s) for s in shards):
        return
    total_size = 0
    for shard in shards:
        tensors = load_file(str(shard))
        tensors = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v) for k, v in tensors.items()}
        total_size += sum(v.numel() * v.element_size() for v in tensors.values())
        tmp = shard.with_suffix(".tmp")
        save_file(tensors, str(tmp), metadata={"format": "pt"})
        os.replace(tmp, shard)

    index = output_dir / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text())
        data.setdefault("metadata", {})["total_size"] = total_size
        index.write_text(json.dumps(data, indent=2))
    config = output_dir / "config.json"
    if config.exists():
        data = json.loads(config.read_text())
        for section in (data, data.get("text_config") or {}):
            for key in ("dtype", "torch_dtype"):
                if section.get(key) == "float32":
                    section[key] = "bfloat16"
        config.write_text(json.dumps(data, indent=2) + "\n")
    LOG.info(f"fp32-master: cast exported weights in {output_dir} to bf16")


class Fp32MasterWeightsPlugin(BasePlugin):
    def post_trainer_create(self, cfg, trainer):
        if cfg.adapter:
            return
        upcast = 0
        for param in trainer.model.parameters():
            if param.requires_grad and param.is_floating_point() and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)
                upcast += param.numel()
        LOG.info(f"fp32-master: upcast {upcast / 1e9:.3f}B trainable params to fp32")

    def post_train(self, cfg, model):
        # Called once after trainer.train() and again after the final export; only the
        # second call finds the exported weights, so this is idempotent.
        if cfg.adapter or not _is_global_rank0():
            return
        _cast_export_to_bf16(Path(cfg.output_dir))
