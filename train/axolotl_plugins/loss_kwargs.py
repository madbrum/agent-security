"""Token-level loss normalization for Qwen3.5 under gradient accumulation and context parallelism.

transformers sets `accepts_loss_kwargs = False` on Qwen3.5 (copied from a Gemma 3 fix), even
though its forward passes `num_items_in_batch` through to the stock causal-LM loss. With the flag
off, the Trainer averages the loss per micro-batch and then over accumulation steps, so tokens in
packed rows with few trainable tokens weigh more than others. Ringmaster context parallelism
refuses to run at all. axolotl applies the same fix to Gemma 4; its trainer turns the flag back
off if the loss can't actually take `num_items_in_batch`.
"""

from transformers.models.qwen3_5 import modeling_qwen3_5

from axolotl.integrations.base import BasePlugin
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)


class Qwen35LossKwargsPlugin(BasePlugin):
    def pre_model_load(self, cfg):
        for cls in (modeling_qwen3_5.Qwen3_5ForConditionalGeneration, modeling_qwen3_5.Qwen3_5ForCausalLM):
            cls.accepts_loss_kwargs = True
        LOG.info("loss-kwargs: Qwen3.5 accepts_loss_kwargs=True (token-level loss normalization)")

    def post_trainer_create(self, cfg, trainer):
        LOG.info(f"loss-kwargs: trainer.model_accepts_loss_kwargs={trainer.model_accepts_loss_kwargs}")
