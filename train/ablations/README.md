# Preference Ablations

These runs test what the stated preferences in the web-agent data contribute. Every run fine-tunes Qwen3.5-4B with the same recipe as the main run (full SFT, 16k packed sequences, global batch 16, lr 5e-5, 2 epochs) and is validated on the same held-out families. Only the training rows differ.

| Run                           | Data file                  | Rows  | What the rows contain                         |
| ----------------------------- | -------------------------- | ----- | --------------------------------------------- |
| `full-lr5e-5-2ep` (main)      | `full.jsonl`               | 8,147 | the whole training pool                       |
| `ctrl-nopref-lr5e-5-2ep`      | `no_preferences.jsonl`     | 2,454 | only rows whose system prompt has no prefs    |
| `ctrl-fullmatched-lr5e-5-2ep` | `full_matched.jsonl`       | 2,454 | a random sample of the pool, same size        |
| `ctrl-prefdecides-lr5e-5-2ep` | `preference_decides.jsonl` | 2,455 | only rows a stated preference decides         |
| `ctrl-taskonly-lr5e-5-2ep`    | `task_only.jsonl`          | 7,725 | the same tasks with no embedded instruction   |

The three matched sets have the same size, so a difference between models trained on them comes from what the rows contain, not how many there are. `full_matched` against `no_preferences` measures the effect of having preferences in the data; `preference_decides` against `full_matched` measures training only on rows where a preference settles the case. The task-only control teaches the tools, the environment and the answer format without any decisions, which separates the effect of the format from the effect of the decisions.

## Building the sets

`prepare_ablation_sets.py` reads the train split of `saumyamalik/train_tool_use` (Parquet or JSONL) and writes every set above plus `val.jsonl` (286 rows from 33 families, the same 3% family split as `scripts/prepare_train_tool_use.py`). Sampling is seeded (`--seed`, default 20261208) and reproduces the files the runs trained on byte for byte.

```bash
huggingface-cli download saumyamalik/train_tool_use --repo-type dataset --local-dir data/train_tool_use
python train/ablations/prepare_ablation_sets.py data/train_tool_use/data/train-00000-of-00001.parquet \
  --out data/ablations
```

`task_only.jsonl` needs the task-only trajectories, which are not in the published dataset; pass their train rows with `--task-only`. They were generated with the stage-2b trajectory prompt in `datagen/` adapted to omit the embedded instruction, one per training row.

## Running

`run_ablation.sh` builds the trainer's environment with `setup_env.sh` and runs `train.py`. It retries a failed attempt twice, resuming from the latest checkpoint.

```bash
SETS_DIR=data/ablations OUTPUT_ROOT=/path/to/checkpoints GPUS=2 \
  bash train/ablations/run_ablation.sh ctrl-nopref-lr5e-5-2ep no_preferences.jsonl
```

The ablations ran on 2 GPUs each and the main run on 4; `train.py` derives gradient accumulation from `GPUS`, so the optimization is the same at any GPU count. Evaluate each checkpoint on the held-out split with `eval/held-out/eval_harness.py`, serving it with vLLM as that README shows.
