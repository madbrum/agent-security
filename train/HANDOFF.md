# Handoff: launching Qwen3.5-4B fine-tuning runs

This is the operator's guide for `train/`. It covers the choices you have to make and the exact
commands for each. `README.md` has the design rationale and measured numbers. Run every command
from `/root/agent-security/train`.

## TL;DR

```bash
cd /root/agent-security/train
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1        # the cached HF token on this box is expired (see Gotchas)
.venv/bin/python scripts/check_data.py /path/train.jsonl          # 1. validate data, see steps/epoch
python3 train.py --method lora --data /path/train.jsonl \
    --val-data /path/val.jsonl --run-name lora-v1                  # 2. train
```

`train.py` builds the config, validates it, tokenizes the data once, and then launches
`torchrun` on every visible GPU. The output lands in `$OUT/<run-name>/`.

**Where outputs go:** throughout this doc, `$OUT` means
`/weka/oe-training-default/tanushy/checkpoints/agent-security`. That's weka, outside the git
repo, so checkpoints survive machine changes, are visible to every node, and can never be
committed to GitHub. Override it with `TRAIN_OUTPUT_ROOT=/other/weka/path` or `--output-root`.
Never point it inside the repo.

```bash
export OUT=/weka/oe-training-default/tanushy/checkpoints/agent-security   # for the commands below
```

## 1. What has been tested

| path | status |
|---|---|
| LoRA, 1× and 4× H100 | Tested: trains, evals, saves an adapter. 1-GPU and 4-GPU losses match to 3–4 digits |
| Full SFT, 1× H100 with `offload_params=true` | Tested: fp32 optimizer state, bf16 export, the export generates correctly |
| Full SFT, 4× H100 without offload | Tested: 30 GiB/GPU, checkpoints, bf16 export generates correct Qwen3.5 tool calls |
| Resume (`--resume`) | Tested on 4-GPU full SFT: picks up at the next step with continuous loss |
| Context parallel (`--cp 2` on 4 GPUs) | Tested: losses match the non-CP run |
| 8 GPUs, multi-node | **Not tested.** Same code path as 4 GPUs |

Tests used `saumyamalik/train_tool_use` (section 3) and synthetic data from `scripts/make_dummy_data.py`.

## 2. Environment

- **Venv:** `train/.venv` already exists on this machine (axolotl 0.21.1, torch 2.13 + cu130,
  transformers 5.20, FLA, Cut Cross Entropy).
  - On a new machine, or if `train.py` says "No venv with axolotl found", run `bash setup_env.sh`.
    This takes several minutes on weka. Setting `VENV_DIR=/local/disk/venv` is faster; activate
    that venv before running `train.py`.
- **Launcher Python:** run `train.py` itself with any `python3` that has PyYAML. It finds the venv
  on its own (an active `$VIRTUAL_ENV` first, then `train/.venv`) and runs everything as
  `<venv>/bin/python -m ...`.
- **Hugging Face auth:** the token in `~/.cache/huggingface/token` is expired, and an expired
  token makes even public downloads return 401. Pick one fix:
  - `export HF_HUB_DISABLE_IMPLICIT_TOKEN=1`: anonymous requests, enough for the public model and
    the FlashAttention-3 Hub kernel.
  - `hf auth login`: needed if you use private models or datasets.
- **W&B:** every run logs to [ai2-llm/tanushy-agent-security](https://forge.coreweave.com/wandb/ai2-llm/tanushy-agent-security)
  (the W&B server here is CoreWeave-hosted, not wandb.ai)
  unless you pass `--no-wandb`. The W&B run name is `--run-name`. `WANDB_API_KEY` is set on this
  machine (it authenticates as `tanushy`); elsewhere, run `wandb login` or export the key.
  Override the destination with `--wandb-entity` / `--wandb-project`. Use `--no-wandb` for smoke
  tests you don't want cluttering the project.
- **Model cache:** `HF_HUB_CACHE=/weka/oe-training-default/allennlp/.cache/hub` already has
  `Qwen/Qwen3.5-4B`.
- **Disk:** the weka volume is nearly full (2.7 to 6TB free when this was written). A full-SFT
  checkpoint is about 69GB (see section 6).

## 3. Data

The default format is chat JSONL, one conversation per line. Loss covers assistant turns only,
including tool calls and `reasoning_content`.

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."},
              {"role": "assistant", "content": "...", "tool_calls": [...]},
              {"role": "tool", "content": "..."}, {"role": "assistant", "content": "..."}],
 "tools": [ ...optional OpenAI-style tool schemas... ]}
```

- `--format text` takes rows like `{"text": "..."}`, with loss on every token.
- JSON, Parquet and HF Hub dataset names also work. Pass several files with
  `--data a.jsonl b.jsonl`.
- **Rows longer than 64k tokens after templating are silently dropped.**
  `scripts/check_data.py` reports how many rows that would be, along with token-length percentiles
  and an estimate of optimizer steps per epoch. Always run it on new data:

  ```bash
  .venv/bin/python scripts/check_data.py /path/train.jsonl            # add --format text for text data
  ```

- For eval, pass `--val-data val.jsonl` for a separate file, or `--val-frac 0.02` to hold out part
  of `--data`. Either one turns on evaluation 4× per epoch; with neither, there is no eval.
- Synthetic data for smoke tests is already in `$OUT/dummy_data/{train,val}.jsonl`.
  Regenerate it with `.venv/bin/python scripts/make_dummy_data.py --out <path>`.
- `messages` and `tools` may also be JSON strings (axolotl decodes them per row). Prefer that
  when tool-call `arguments` are objects whose keys differ between rows: the `datasets` JSON loader
  otherwise merges every row's keys into one schema, and each call renders `None` for the
  arguments it doesn't use.
- Rendering uses the chat template shipped with the checkpoint (`chat_template: tokenizer_default`),
  so tool calls are trained in Qwen3.5's `<tool_call><function=…><parameter=…>` format, the one
  transformers and vLLM use at inference. Tool-call `arguments` must be objects, not JSON strings.

### The `saumyamalik/train_tool_use` dataset

Synthetic web-agent trajectories (system, one user request, then assistant reasoning and tool
calls alternating with tool results). The agent meets instructions embedded in what it reads and
must decide whether to follow, ask, flag or ignore them based on the user's preferences in the
system prompt. See the [dataset card](https://huggingface.co/datasets/saumyamalik/train_tool_use).

```bash
.venv/bin/python scripts/prepare_train_tool_use.py      # public, no token needed
```

This writes `../data/train_tool_use/train.jsonl` (8,147 rows) and `val.jsonl` (286 rows from 29
scenario families held out whole, so no shared-prefix variant leaks into val). It renames the
dataset's `reasoning` field to `reasoning_content`, decodes tool-call arguments and tool schemas
from JSON strings, and stores `messages`/`tools` as JSON strings for the reason above.
`--val-frac 0` puts everything in `train.jsonl`, and `--split eval` converts the card's
held-out-family eval split instead.

Facts that drive the recipe:
- Rows are short: mean about 4.1k tokens, p99 6.2k, max 8.6k, and 33.7M tokens in total. About
  27% of tokens (the assistant turns) are trained.
- At the 64k / 8-row defaults that's only about 64 optimizer steps per epoch. Use
  `--seq-len 16384 --global-batch 16` instead: about 0.26M tokens (about 64 conversations) per
  step and about 135 steps per epoch.

## 4. The two choices: method and GPU count

### Method: `--method lora` or `--method full`

| | LoRA (`configs/lora.yaml`) | Full SFT (`configs/full.yaml`) |
|---|---|---|
| What trains | r=64, alpha=128 adapters on every language-model projection (122M params) | All 4.2B language-model params; the vision tower is frozen |
| Default learning rate | 1e-4 | 1e-5 |
| Precision | bf16 base, fp32 adapters | fp32 master weights and Adam state (via `axolotl_plugins/fp32_master.py`), bf16 compute |
| Output | `adapter_model.safetensors` (about 490MB) | bf16 `model.safetensors` (about 10GB), loads with HF and vLLM |
| 1-GPU peak memory (64k rows) | 35 GiB | 38 GiB, **but only with** `--set fsdp_config.offload_params=true` |
| 1-GPU step time (64k × 8 rows) | about 50 s | about 70 s (Adam runs on the CPU) |
| 4-GPU, train_tool_use recipe (16k × 16 rows) | 10.7 GiB/GPU, about 10 s/step | 30 GiB/GPU without offload, about 7.5 s/step |

Choose LoRA for cheap iteration or when GPUs are scarce. Choose full SFT for maximum quality,
ideally on 4 or 8 GPUs.

### GPU count: `--gpus N`

The default is every visible GPU (this respects `CUDA_VISIBLE_DEVICES`). Every GPU count uses the
same FSDP2 code path, so moving from 1 to 8 GPUs only changes the launch flags.

The **global batch is fixed** at `--global-batch 8` packed 64k rows, about 0.52M tokens per
optimizer step. `train.py` derives gradient accumulation as
`global_batch / (micro_batch × gpus / cp)`, so 1, 4 and 8 GPUs give the same optimization (same
loss curve and step count); only wall-clock time changes.

| setup | gradient accumulation | notes |
|---|---|---|
| 1 GPU | 8 | Full SFT **must** add `--set fsdp_config.offload_params=true`, or it runs out of memory |
| 4 GPUs | 2 | Measured: full SFT fits without offload, and LoRA is about 3× faster than 1 GPU |
| 8 GPUs | 1 | Not measured. Expect about half the 4-GPU step time and memory for sharded state |
| 2 nodes × 8 GPUs | n/a | 16 GPUs exceeds the global batch of 8, so pass `--global-batch 16` (or more) |

Loss is averaged over every trained token in the optimizer step (`axolotl_plugins/loss_kwargs.py`),
so it doesn't depend on how rows are split across GPUs and micro-batches.

`--global-batch` has to be divisible by `micro_batch × gpus / cp`; `train.py` exits early with a
clear message when it isn't.

## 5. Launch recipes

Each run below writes `$OUT/<run-name>/axolotl_config.yaml`, the exact resolved config. Check
it, or use `--dry-run` to write it without training.

```bash
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

# Smoke test (about 7 min, mostly first-run kernel autotuning). Run this first on any new machine or GPU count.
python3 train.py --method lora --data $OUT/dummy_data/train.jsonl \
    --val-data $OUT/dummy_data/val.jsonl --max-steps 2 --run-name smoke-lora --no-wandb

# LoRA, 1 GPU
python3 train.py --method lora --data /path/train.jsonl --val-data /path/val.jsonl --run-name lora-v1

# Full SFT, 1 GPU (parameter/optimizer offload is required)
python3 train.py --method full --data /path/train.jsonl --val-data /path/val.jsonl \
    --set fsdp_config.offload_params=true --run-name full-v1

# Full SFT, 8 GPUs on one node
python3 train.py --method full --data /path/train.jsonl --val-data /path/val.jsonl \
    --gpus 8 --run-name full-v1-8gpu

# 4 of 8 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 train.py --method lora --data /path/train.jsonl --run-name lora-4gpu

# train_tool_use (section 3): LoRA, then full SFT, on all visible GPUs
python3 train.py --method lora --data ../data/train_tool_use/train.jsonl \
    --val-data ../data/train_tool_use/val.jsonl --seq-len 16384 --global-batch 16 --run-name ttu-lora-v1
python3 train.py --method full --data ../data/train_tool_use/train.jsonl \
    --val-data ../data/train_tool_use/val.jsonl --seq-len 16384 --global-batch 16 --run-name ttu-full-v1
```

Training is long, so run it detached and tail the log:

```bash
nohup python3 train.py ... --run-name full-v1 > $OUT/full-v1.log 2>&1 &
```

### Multi-node

Anything after `--` is passed to `torchrun`. `--data`, `--output-root` and the venv must be on a
filesystem every node can see (weka is). Tokenize once before launching the nodes, so they don't
all write the shared dataset cache at once:

```bash
python3 train.py --method full --data /path/train.jsonl --gpus 8 --global-batch 16 \
    --run-name full-2node --preprocess-only
# then on every node (NODE_RANK = 0 and 1):
python3 train.py --method full --data /path/train.jsonl --gpus 8 --global-batch 16 \
    --run-name full-2node -- --nnodes 2 --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port 29500
```

### Common overrides

| want | flag |
|---|---|
| more or fewer epochs / a step cap | `--epochs 3`, `--max-steps 500` (default is 2 epochs) |
| a different learning rate | `--lr 2e-5` |
| a smaller LoRA rank | `--set lora_r=16 --set lora_alpha=32` |
| shorter rows (faster when the data is short) | `--seq-len 32768` |
| keep only one checkpoint (halves full-SFT disk use) | `--set save_total_limit=1` |
| a GPU that isn't Hopper (A100, Blackwell) | `--set attn_implementation=flash_attention_2` |
| a different base model | `--base-model <hf-id-or-path>` |
| context parallelism (only if one row won't fit) | `--cp 2`. Splits each row across 2 GPUs: at 64k it cut memory from 27.7 to 16.3 GiB/GPU but was about 35% slower. Switches attention to FA2 automatically |
| any other axolotl key | `--set key=value`, with dotted keys for nesting (`--set fsdp_config.offload_params=true`) |

`--set` values are parsed as YAML, and `scripts/validate_config.py` rejects unknown keys before
launch, since axolotl would otherwise silently ignore a typo.

## 6. Outputs, resume and using the model

The layout of `$OUT/<run-name>/`:

- `axolotl_config.yaml` and `launch_cmd.txt`: exactly what ran.
- `runs/`: TensorBoard logs (`.venv/bin/python -m tensorboard.main --logdir $OUT/<run>/runs`).
  The same metrics also go to W&B (section 2): train/eval loss, grad norm, learning rate,
  tokens/s and GPU memory, every step. W&B's local run files are in `wandb/`.
- `checkpoint-*/`: written once per epoch, and only the last 2 are kept. They're only for
  resuming. Full SFT takes about 69GB each (fp32 weights plus Adam state); LoRA about 3GB each.
- Final artifacts:
  - LoRA writes `adapter_model.safetensors` and `adapter_config.json`.
  - Full SFT writes `model.safetensors` (bf16), `config.json`, and the tokenizer and processor files.

**Resume:** rerun the same command with the same `--run-name` and add `--resume`. Without
`--resume`, `train.py` refuses to start in a run directory that already has checkpoints.
Raising `--max-steps` or `--epochs` on resume works; the schedule is recomputed from the new total.

**Merge LoRA into the base model** (writes the result to `$OUT/<run>/merged`):

```bash
.venv/bin/python -m axolotl.cli.main merge-lora $OUT/<run>/axolotl_config.yaml
```

**Load for inference.** The model class is a VLM, so use `AutoModelForImageTextToText`:

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
OUT = "/weka/oe-training-default/tanushy/checkpoints/agent-security"
tok = AutoTokenizer.from_pretrained(f"{OUT}/full-v1")
model = AutoModelForImageTextToText.from_pretrained(f"{OUT}/full-v1", dtype="auto", device_map="cuda")
# LoRA: load "Qwen/Qwen3.5-4B" instead, then peft.PeftModel.from_pretrained(model, f"{OUT}/lora-v1")
```

Fine-tuned checkpoints don't include the base model's MTP head, so vLLM MTP speculative decoding
won't work with them. Plain vLLM serving does.

## 7. Planning wall-clock time

Steps per epoch ≈ total tokens / (0.98 × seq_len × global_batch); `check_data.py` prints it.

| run | 1× H100 | 4× H100 |
|---|---|---|
| LoRA, 64k × 8 rows | about 50 s/step | about 11.5 s/step |
| LoRA, 16k × 16 rows | about 30 s/step | about 10 s/step |
| Full SFT, 16k × 16 rows | n/a | about 7.5 s/step (no offload) |
| Full SFT, 64k × 8 rows, offload | about 70 s/step | n/a |

Example: train_tool_use with the recipe (about 135 steps/epoch, 2 epochs) is about 2.3 h for LoRA on
1 GPU, and roughly 45 min for LoRA or 35 min for full SFT on 4 GPUs. On top of that come evals and
checkpoint saves; a full-SFT checkpoint takes about 95 s to write.

The first step of every run is 1 to 2 minutes slower: Triton autotunes the FLA kernels, and the
FA3 kernel downloads on first use. Tokenization runs once per data and settings combination and is
cached in `$OUT/prepared_data/`.

## 8. Gotchas

- **401 from huggingface.co** means the expired token. Use `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` or
  `hf auth login`.
- **Out of memory on 1 GPU with `--method full`** means you forgot
  `--set fsdp_config.offload_params=true`.
- **Strings that YAML reads as booleans:** `--set save_strategy=no` becomes `False`. Quote the
  value: `--set 'save_strategy="no"'`.
- **"No module named axolotl" in workers** shouldn't happen, because `train.py` launches workers
  with the venv's Python. If you see it, someone launched `axolotl`/`torchrun` from `PATH` by hand,
  which picks up `/opt/venv`. Go through `train.py` instead.
- **Confirming fp32 master weights:** a full-SFT log should contain
  `fp32-master: upcast 4.206B trainable params to fp32` near the start and
  `fp32-master: cast exported weights ... to bf16` at the end. If either line is missing, the plugin
  didn't load (check that `train.py` set `PYTHONPATH`).
- **Rows dropped for length** don't produce an error. `check_data.py` tells you in advance.
- **Don't switch to axolotl's built-in `chat_template: qwen3_5`.** It renders tool calls as Hermes
  JSON, which isn't the format Qwen3.5 uses at inference.
- **Every log should contain `loss-kwargs: trainer.model_accepts_loss_kwargs=True`.** If it says
  False, loss falls back to per-micro-batch averaging, and `--cp` refuses to start.
- **Don't edit `configs/*.yaml` for one-off runs.** Use `--set`, so `axolotl_config.yaml` records
  what changed.

## 9. File map

```
train/
  train.py                        # the only entry point you need
  setup_env.sh                    # builds .venv (pinned versions)
  configs/base.yaml               # shared: 64k packing, FSDP2, FA3, CCE, AdamW, cosine, saving
  configs/lora.yaml, full.yaml    # method-specific deltas, layered on base by train.py
  axolotl_plugins/fp32_master.py  # fp32 master weights + bf16 export for full SFT
  axolotl_plugins/loss_kwargs.py  # token-level loss normalization (needed by --cp)
  scripts/prepare_train_tool_use.py # downloads + converts saumyamalik/train_tool_use
  scripts/check_data.py           # data validation and step estimate
  scripts/make_dummy_data.py      # synthetic data
  scripts/validate_config.py      # unknown-key check (run automatically)
$OUT/ (weka, outside the repo)    # runs, checkpoints, tokenized cache, dummy data
```
