# Training: Qwen3.5-4B SFT with axolotl

LoRA or full-parameter SFT of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) at up to
64k context, on 1 to N GPUs, using [axolotl](https://github.com/axolotl-ai-cloud/axolotl) 0.21.1.

```
train/
  setup_env.sh               # builds the pinned venv (torch 2.13 / cu130, axolotl 0.21.1, FLA, CCE)
  train.py                   # launcher: composes config, validates, tokenizes, runs torchrun
  configs/base.yaml          # shared settings (64k packing, FSDP2, kernels, optimizer, logging)
  configs/lora.yaml          # LoRA r=64 on all language-model projections
  configs/full.yaml          # full SFT, vision tower frozen
  axolotl_plugins/fp32_master.py # fp32 master weights for full SFT (see below)
  axolotl_plugins/loss_kwargs.py # token-level loss normalization (see below)
  scripts/prepare_train_tool_use.py # downloads + converts saumyamalik/train_tool_use
  scripts/check_data.py      # schema + token-length report for a data file
  scripts/make_dummy_data.py # synthetic agent/tool-call data for smoke tests
  scripts/validate_config.py # rejects config keys axolotl would silently ignore
```

Runs, checkpoints and the tokenized-data cache go to `$OUT`, which defaults to
`/weka/oe-training-default/tanushy/checkpoints/agent-security`: weka, outside the git repo. Override
it with `TRAIN_OUTPUT_ROOT` or `--output-root`.

## Setup

```bash
bash setup_env.sh    # creates train/.venv
```

Creating the venv on weka takes several minutes (many small files). To put it on local disk
instead, set `VENV_DIR=/local/path UV_CACHE_DIR=/local/uv-cache`, then `source $VENV_DIR/bin/activate`
before running `train.py`. `train.py` uses an active `$VIRTUAL_ENV` if it has axolotl, otherwise
`train/.venv`. You can run `train.py` itself with any `python3` that has PyYAML.

`train.py` runs everything as `<venv>/bin/python -m ...`, so it doesn't depend on `PATH` or on the
absolute interpreter paths baked into the venv's `bin/` scripts. The repo can move as long as the
base interpreter uv linked the venv to still exists. If it doesn't, rerun `setup_env.sh`.

**Hugging Face auth:** an expired cached token (`~/.cache/huggingface/token`) makes even public
downloads fail with 401. Run `hf auth login`, or set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` to send
public requests anonymously.

## Data

JSONL (or JSON/Parquet), one sample per row. **Chat format** (default, `--format chat`):

```json
{"messages": [
   {"role": "system", "content": "..."},
   {"role": "user", "content": "..."},
   {"role": "assistant", "content": "", "reasoning_content": "optional",
    "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": "/x"}}}]},
   {"role": "tool", "content": "..."},
   {"role": "assistant", "content": "..."}],
 "tools": [ ...optional OpenAI-style JSON-schema tool definitions... ]}
```

Loss covers **every assistant turn** (content, tool calls, reasoning and the closing `<|im_end|>`).
System, user and tool tokens are masked. Rendering uses the chat template shipped with the
checkpoint (`chat_template: tokenizer_default`), so tool calls are trained in Qwen3.5's
`<tool_call><function=…><parameter=…>` format, which is what transformers and vLLM use at
inference. axolotl's built-in `qwen3_5` template renders Hermes JSON instead. Tool-call
`arguments` must be objects. `messages` and `tools` may be JSON strings, which avoids `datasets`
merging differently keyed `arguments` across rows into one schema full of `None`s.
**Text format** (`--format text`): `{"text": "..."}` with loss on all tokens.

`scripts/prepare_train_tool_use.py` downloads
[saumyamalik/train_tool_use](https://huggingface.co/datasets/saumyamalik/train_tool_use) into
`../data/train_tool_use/{train,val}.jsonl` in this format (see `HANDOFF.md` for the recipe).

Check a file before training. It reports schema errors, token-length percentiles, rows over 64k
(those get **dropped**: the chat template adds tokens, so check rows close to the limit) and
estimated steps per epoch:

```bash
.venv/bin/python scripts/check_data.py /path/train.jsonl
```

## Running

```bash
# 1 GPU
python3 train.py --method lora --data /path/train.jsonl
python3 train.py --method full --data /path/train.jsonl --set fsdp_config.offload_params=true

# 4 / 8 GPUs on one node (all visible GPUs are used by default)
python3 train.py --method full --data /path/train.jsonl --gpus 8 --val-data /path/val.jsonl \
    --run-name full-v1

# multi-node: torchrun args after `--`
python3 train.py --method full --data d.jsonl --gpus 8 -- --nnodes 2 --node_rank $RANK \
    --master_addr $MASTER --master_port 29500
```

Useful flags (`python3 train.py -h` lists all of them):

| flag | default | meaning |
|---|---|---|
| `--global-batch` | 8 | packed 64k rows per optimizer step (about 0.52M tokens). Gradient accumulation is derived as `global_batch / (micro_batch * gpus / cp)`, so changing the GPU count keeps the optimization identical. |
| `--lr` | 1e-4 (LoRA) / 1e-5 (full) | cosine schedule, 5% warmup |
| `--epochs` / `--max-steps` | 2 / unset | |
| `--seq-len` | 65536 | packed row length |
| `--cp N` | 1 | context parallelism: splits each row across N GPUs. Only needed if a row doesn't fit; at 64k it cut memory by 40% but was 35% slower. Uses FA2 (ringmaster needs its API). |
| `--val-data` / `--val-frac` | none | adds eval 4× per epoch |
| `--set key=value` | | any axolotl option, e.g. `--set lora_r=16`, `--set fsdp_config.offload_params=true`. Unknown keys fail fast. |
| `--resume` | | resume from the latest checkpoint in `$OUT/<run-name>` |
| `--wandb-entity` / `--wandb-project` / `--no-wandb` | `ai2-llm` / `tanushy-agent-security` | W&B logging is on by default; the W&B run name is `--run-name`. Needs `WANDB_API_KEY` (set on this machine) |
| `--dry-run` / `--preprocess-only` | | write the config only / tokenize only |

Each run writes `$OUT/<run-name>/axolotl_config.yaml` (the exact config used) and
`launch_cmd.txt`. TensorBoard logs go to `$OUT/<run-name>/runs`.

## Outputs

- **LoRA**: `$OUT/<run>/adapter_model.safetensors` (a PEFT adapter, about 490MB). To merge it into the
  base model: `.venv/bin/python -m axolotl.cli.main merge-lora $OUT/<run>/axolotl_config.yaml`
  writes `$OUT/<run>/merged`.
- **Full**: `$OUT/<run>/model.safetensors` in bf16, in the same HF format as the base checkpoint
  (`Qwen3_5ForConditionalGeneration`, vision tower included), so it loads with transformers/vLLM.
  The base checkpoint's MTP head (`mtp.*`) isn't loaded by transformers, so it isn't saved:
  vLLM MTP speculative decoding won't be available for fine-tuned checkpoints.
- Intermediate `checkpoint-*` directories (saved once per epoch, last 2 kept) are for `--resume`.
  For full SFT each one is about 69GB: fp32 weights (written twice, as `model.safetensors` and
  `pytorch_model_fsdp.bin`) plus fp32 Adam state. With 2 kept, a run uses about 140GB; add
  `--set save_total_limit=1` to halve that. A LoRA checkpoint is about 3GB.

## What's under the hood

- **FSDP2 at every world size, including 1 GPU**, so the single-GPU path is the same code as the
  multi-GPU path. Activation checkpointing runs per decoder layer, and compute is bf16.
- **fp32 master weights for full SFT.** axolotl loads the model in bf16, and its FSDP2 patch skips
  accelerate's upcast, so full SFT would otherwise be pure-bf16 AdamW. At lr 1e-5 most updates are
  below bf16 resolution and get rounded away. `axolotl_plugins/fp32_master.py` upcasts the
  trainable params to fp32 before FSDP wraps the model, so params, grads and Adam state stay fp32.
  The final export is cast back to bf16. LoRA doesn't need this: its adapters are already fp32.
- **Token-level loss normalization.** transformers marks Qwen3.5 `accepts_loss_kwargs = False`
  (inherited from a Gemma 3 fix), so the Trainer would average loss per micro-batch, weighting
  tokens in sparsely trained packed rows more, and ringmaster context parallelism refuses to run.
  `axolotl_plugins/loss_kwargs.py` flips the flag, as axolotl already does for Gemma 4. Losses
  then match across GPU counts and CP degrees: 0.876/0.8208 on 1 GPU and on 4 GPUs, and
  0.877/0.8203 with `--cp 2`.
- **Context parallelism** needs an explicit FSDP shard axis next to it, or accelerate's mesh covers
  only the CP ranks. `train.py` sets `dp_shard_size = world_size / cp` and switches attention to FA2.
- **Sample packing** at 64k with FLA varlen kernels, so the Gated DeltaNet recurrent state is reset
  at sample boundaries (3 of 4 Qwen3.5 layers are linear attention). Packing efficiency was 98% on
  the test data.
- **Cut Cross Entropy** never materializes the 64k × 248k logits tensor.
- **FlashAttention-3** comes from the prebuilt `kernels-community/vllm-flash-attn3` Hub kernel, so
  there's no flash-attn build. It's Hopper-only; on A100 or Blackwell, add
  `--set attn_implementation=flash_attention_2`.

## Measured on 1× H100 80GB (64k packed rows, synthetic data)

| run | peak GPU mem | step time (8 rows ≈ 0.52M tokens) |
|---|---|---|
| LoRA (122M trainable params), FA3 | 35 GiB | ~50 s (~10.5k tokens/s); FA2: ~55 s |
| Full (4.2B trainable, fp32 master), `offload_params=true` | 38 GiB | ~70 s (CPU Adam) |

The first step is a minute or two slower: Triton autotunes the FLA kernels, and the attention kernel
downloads on first use. Full SFT without offload needs about 66GB for fp32 params, grads and Adam
state, plus activations, so it doesn't fit on one 80GB GPU at 64k. On 4/8 GPUs FSDP shards that
state (about 16GB / 8GB per GPU), so drop `offload_params` there. On the synthetic task, both
methods drove eval loss from 0.68 to below 0.04, and both trained models answer held-out prompts
correctly.

## Measured on 4× H100 80GB (NVLink, train_tool_use data)

| run | peak GPU mem | step time |
|---|---|---|
| LoRA, 16k × 16 rows | 10.7 GiB | ~10 s (1 GPU: ~30 s); losses match 1 GPU to 3–4 digits |
| Full SFT, 16k × 16 rows, no offload | 30 GiB | ~7.5 s |
| LoRA, 64k × 8 rows | 27.7 GiB | ~11.5 s (1 GPU: ~45 s) |
| LoRA, 64k × 8 rows, `--cp 2` (FA2) | 16.3 GiB | ~15.5 s |

Resuming the 4-GPU full run from `checkpoint-4` continued at step 5 with continuous loss and
gradient norm.
