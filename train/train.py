#!/usr/bin/env python3
"""Launch Qwen3.5-4B SFT (LoRA or full) with axolotl on 1..N GPUs.

Builds an axolotl config from configs/base.yaml + configs/<method>.yaml + CLI flags,
writes it to <output_dir>/axolotl_config.yaml, validates it, tokenizes the data once, then
launches axolotl training under torchrun with the axolotl venv's interpreter.

Examples:
  python train.py --method lora --data /path/train.jsonl
  python train.py --method full --data /path/train.jsonl --gpus 8 --no-wandb
  python train.py --method full --data d.jsonl --gpus 8 --cp 2      # context parallel
  python train.py --method lora --data d.jsonl --set lora_r=16 --set num_epochs=3
  python train.py ... -- --nnodes 2 --node_rank 0 --master_addr host --master_port 29500

Data formats (JSONL/JSON/Parquet, or a HF hub dataset name):
  chat: {"messages": [{"role": "system"|"user"|"assistant"|"tool", "content": ...}, ...],
         "tools": [...optional JSON-schema tool defs...]}
        Loss is on assistant turns only (incl. tool calls / reasoning_content).
  text: {"text": "..."}   Loss on every token.
"""

from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

TRAIN_DIR = Path(__file__).resolve().parent
CONFIG_DIR = TRAIN_DIR / "configs"
# Runs, checkpoints and the tokenized-data cache live on weka outside the repo, so they
# survive machine changes, are visible to every node, and can't end up in git.
OUTPUT_ROOT = os.environ.get("TRAIN_OUTPUT_ROOT", "/weka/oe-training-default/tanushy/checkpoints/agent-security")
DEFAULT_LR = {"lora": 1e-4, "full": 1e-5}


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    argv = sys.argv[1:]
    launcher_args: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, launcher_args = argv[:i], argv[i + 1 :]

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["lora", "full"], required=True)
    p.add_argument("--data", nargs="+", required=True, help="Training data file(s) or HF dataset name(s).")
    p.add_argument("--format", choices=["chat", "text"], default="chat", help="Schema of --data rows.")
    p.add_argument("--val-data", nargs="+", default=None, help="Held-out eval file(s), same format as --data.")
    p.add_argument("--val-frac", type=float, default=0.0, help="Fraction of --data held out for eval.")
    p.add_argument("--gpus", type=int, default=None, help="GPUs per node (default: all visible).")
    p.add_argument("--cp", type=int, default=1, help="Context-parallel degree (splits each sequence across GPUs).")
    p.add_argument("--seq-len", type=int, default=None, help="Packed row length (default from base.yaml: 65536).")
    p.add_argument(
        "--global-batch",
        type=int,
        default=8,
        help="Packed rows per optimizer step across all GPUs/nodes (tokens/step = global_batch * seq_len). "
        "Kept fixed when changing GPU count; gradient accumulation is derived from it.",
    )
    p.add_argument("--micro-batch", type=int, default=None, help="Rows per GPU per forward pass.")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--output-root", default=OUTPUT_ROOT,
                   help="Holds <run-name>/ dirs and prepared_data/ (default: $TRAIN_OUTPUT_ROOT or %(default)s).")
    p.add_argument("--base-model", default=None, help="Override base model (HF id or local path).")
    p.add_argument("--wandb-project", default="tanushy-agent-security")
    p.add_argument("--wandb-entity", default="ai2-llm")
    p.add_argument("--no-wandb", action="store_true", help="Don't log to W&B (TensorBoard logs are always written).")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="Raw axolotl override, YAML-parsed value, dotted keys for nesting "
                        "(e.g. --set fsdp_config.offload_params=true). Repeatable; applied last.")
    p.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in the run dir.")
    p.add_argument("--dry-run", action="store_true", help="Write the config and print commands; don't run.")
    p.add_argument("--preprocess-only", action="store_true", help="Tokenize/pack the data, then exit.")
    return p.parse_args(argv), launcher_args


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, assignment: str) -> None:
    if "=" not in assignment:
        sys.exit(f"--set expects KEY=VALUE, got {assignment!r}")
    key, raw = assignment.split("=", 1)
    node = cfg
    *parents, leaf = key.strip().split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = yaml.safe_load(raw)


def dataset_entry(path: str, fmt: str) -> dict:
    entry: dict = {"path": path}
    suffix = Path(path).suffix.lower()
    if suffix in {".jsonl", ".json"}:
        entry["ds_type"] = "json"
    elif suffix == ".parquet":
        entry["ds_type"] = "parquet"
    elif not Path(path).exists():
        entry["split"] = "train"  # HF hub dataset
    if suffix and not Path(path).exists():
        sys.exit(f"Data file not found: {path}")

    if fmt == "chat":
        entry.update(
            type="chat_template",
            field_messages="messages",
            roles_to_train=["assistant"],
            train_on_eos="turn",
        )
    else:
        entry.update(type="completion", field="text")
    return entry


def visible_gpu_count() -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return len([d for d in cvd.split(",") if d.strip()])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        return len([line for line in out.splitlines() if line.startswith("GPU ")])
    except (OSError, subprocess.CalledProcessError):
        return 0


def launcher_world_multiplier(launcher_args: list[str]) -> int:
    """Number of nodes passed through to torchrun (affects data-parallel size)."""
    for i, arg in enumerate(launcher_args):
        if arg.startswith("--nnodes"):
            val = arg.split("=", 1)[1] if "=" in arg else launcher_args[i + 1]
            return int(val.split(":")[-1])
    return 1


def find_venv_python() -> str:
    """Python of the axolotl venv. Everything runs as `python -m ...` so neither PATH nor the
    absolute interpreter paths baked into the venv's bin/ scripts at install time matter."""
    candidates = [TRAIN_DIR / ".venv"]
    if os.environ.get("VIRTUAL_ENV"):
        candidates.insert(0, Path(os.environ["VIRTUAL_ENV"]))
    for venv in candidates:
        if (venv / "bin" / "python").exists() and any(venv.glob("lib/python3*/site-packages/axolotl")):
            return str(venv / "bin" / "python")
    sys.exit("No venv with axolotl found. Run `bash setup_env.sh` first.")


def build_config(args: argparse.Namespace, world_size: int) -> tuple[dict, Path]:
    cfg = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())
    method_cfg = yaml.safe_load((CONFIG_DIR / f"{args.method}.yaml").read_text())
    base_plugins = cfg.get("plugins") or []
    method_plugins = [p for p in method_cfg.pop("plugins", None) or [] if p not in base_plugins]
    cfg = deep_merge(cfg, method_cfg)
    cfg["plugins"] = base_plugins + method_plugins

    run_name = args.run_name or f"{args.method}-{time.strftime('%Y%m%d-%H%M%S')}"
    output_dir = Path(args.output_root).resolve() / run_name
    cfg["output_dir"] = str(output_dir)
    # Shared cache; axolotl keys prepared datasets by a hash of data + tokenizer + settings.
    cfg["dataset_prepared_path"] = str(Path(args.output_root).resolve() / "prepared_data")

    cfg["datasets"] = [dataset_entry(d, args.format) for d in args.data]
    if args.val_data:
        cfg["test_datasets"] = [{**dataset_entry(d, args.format), "split": "train"} for d in args.val_data]
    elif args.val_frac > 0:
        cfg["val_set_size"] = args.val_frac
    if args.val_data or args.val_frac > 0:
        cfg["evals_per_epoch"] = 4

    if args.base_model:
        cfg["base_model"] = args.base_model
    if args.seq_len:
        cfg["sequence_len"] = args.seq_len
    if args.micro_batch:
        cfg["micro_batch_size"] = args.micro_batch
    cfg["learning_rate"] = args.lr if args.lr is not None else DEFAULT_LR[args.method]
    if args.epochs is not None:
        cfg["num_epochs"] = args.epochs
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    if args.cp > 1:
        if world_size % args.cp:
            sys.exit(f"--cp {args.cp} must divide world size {world_size}")
        cfg["context_parallel_size"] = args.cp
        # axolotl hands accelerate only the CP size, so the mesh covers cp ranks instead of the
        # world unless the FSDP shard axis is given explicitly.
        if world_size > args.cp:
            cfg["dp_shard_size"] = world_size // args.cp
    dp_size = world_size // args.cp
    per_step = cfg["micro_batch_size"] * dp_size
    if args.global_batch % per_step:
        sys.exit(f"--global-batch {args.global_batch} must be divisible by micro_batch * dp_size = {per_step}")
    cfg["gradient_accumulation_steps"] = args.global_batch // per_step

    if not args.no_wandb:
        cfg.update(wandb_project=args.wandb_project, wandb_entity=args.wandb_entity, wandb_name=run_name)
    if args.resume:
        cfg["auto_resume_from_checkpoints"] = True

    for assignment in args.set:
        set_dotted(cfg, assignment)
    if args.cp > 1 and cfg.get("attn_implementation") == "flash_attention_3":
        # Ringmaster's ring attention calls the FA2 varlen API (FA3's has no dropout_p).
        print("[train.py] --cp > 1: using attn_implementation=flash_attention_2", flush=True)
        cfg["attn_implementation"] = "flash_attention_2"
    return cfg, output_dir


def run(cmd: list[str], env: dict) -> None:
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, env=env).returncode
    if rc:
        sys.exit(rc)


def main() -> None:
    args, launcher_args = parse_args()
    gpus = args.gpus or visible_gpu_count()
    if gpus < 1:
        sys.exit("No GPUs visible.")
    world_size = gpus * launcher_world_multiplier(launcher_args)

    repo_dir = TRAIN_DIR.parent
    if Path(args.output_root).resolve().is_relative_to(repo_dir):
        sys.exit(f"--output-root {args.output_root} is inside the git repo {repo_dir}; use a weka path outside it.")

    cfg, output_dir = build_config(args, world_size)
    if output_dir.exists() and not args.resume and any(output_dir.glob("checkpoint-*")):
        sys.exit(f"{output_dir} already has checkpoints; pass --resume or pick a new --run-name.")
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = output_dir / "axolotl_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (output_dir / "launch_cmd.txt").write_text(" ".join([sys.executable, *sys.argv]) + "\n")

    seq_len = cfg["sequence_len"]
    print(
        f"[train.py] method={args.method} world_size={world_size} cp={args.cp} "
        f"micro_batch={cfg['micro_batch_size']} grad_accum={cfg['gradient_accumulation_steps']} "
        f"global_batch={args.global_batch} rows (~{args.global_batch * seq_len / 1e6:.2f}M tokens/step at {seq_len} seq_len)\n"
        f"[train.py] config: {cfg_path}",
        flush=True,
    )

    env = os.environ.copy()
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("AXOLOTL_DO_NOT_TRACK", "1")
    # W&B otherwise writes its local run files to ./wandb, i.e. into the repo.
    env.setdefault("WANDB_DIR", str(output_dir))
    # Makes axolotl_plugins/ importable by axolotl's plugin loader in every process.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(TRAIN_DIR), env.get("PYTHONPATH")]))

    python = find_venv_python()
    validate_cmd = [python, str(TRAIN_DIR / "scripts" / "validate_config.py"), str(cfg_path)]
    run(validate_cmd, env)
    preprocess_cmd = [python, "-m", "axolotl.cli.main", "preprocess", str(cfg_path)]
    # Same command axolotl's `--launcher torchrun` builds, but workers inherit this interpreter.
    train_cmd = [python, "-m", "torch.distributed.run", f"--nproc_per_node={gpus}", *launcher_args,
                 "-m", "axolotl.cli.train", str(cfg_path)]
    if args.dry_run:
        print("+", " ".join(preprocess_cmd))
        print("+", " ".join(train_cmd))
        return

    # Tokenize once in a single process so ranks don't race / time out on NCCL.
    pre_env = {**env, "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]}
    run(preprocess_cmd, pre_env)
    if args.preprocess_only:
        return
    run(train_cmd, env)


if __name__ == "__main__":
    main()
