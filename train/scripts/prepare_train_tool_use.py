#!/usr/bin/env python3
"""Download saumyamalik/train_tool_use and convert it to train.py's chat JSONL format.

  .venv/bin/python scripts/prepare_train_tool_use.py [--out-dir ../data/train_tool_use] [--val-frac 0.03]

Writes <out-dir>/train.jsonl and <out-dir>/val.jsonl (omitted when --val-frac 0). Validation rows
are whole scenario families (chosen by a hash of family_id), so no family, and none of the
shared-prefix variants within it, appears in both files.

Per row the conversion
  - renames the assistant field `reasoning` to `reasoning_content` (what the Qwen3.5 template reads),
  - decodes tool-call `arguments` and tool `parameters` from JSON strings into objects
    (the Qwen3.5 template iterates over arguments to render <parameter=...> blocks),
  - drops null / empty message fields,
  - stores `messages` and `tools` as JSON strings. Keeping them as strings stops the `datasets`
    JSON loader from merging every row's argument keys into one schema, which would render each
    call with `None` for every argument it doesn't use. axolotl decodes them per row.
Scalar metadata (id, family, expected behavior, ...) is kept for analysis; axolotl ignores it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "saumyamalik/train_tool_use"
TRAIN_DIR = Path(__file__).resolve().parents[1]
METADATA = [
    "id", "family_id", "variant_id", "setting_family", "user_task", "instruction_category",
    "source_intent", "expected_behavior", "expected_outcome", "user_reply",
]


def convert_message(m: dict) -> dict:
    out: dict = {"role": m["role"]}
    if m.get("content") is not None:
        out["content"] = m["content"]
    if m["role"] == "assistant":
        out["reasoning_content"] = m.get("reasoning") or ""
        calls = m.get("tool_calls")
        if calls is not None and len(calls):
            out["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": c.get("type") or "function",
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": json.loads(c["function"]["arguments"]),
                    },
                }
                for c in calls
            ]
    if m["role"] == "tool":
        for key in ("tool_call_id", "name"):
            if m.get(key):
                out[key] = m[key]
    return out


def convert_tools(raw: str) -> list[dict]:
    tools = json.loads(raw)
    for t in tools:
        fn = t["function"]
        if isinstance(fn.get("parameters"), str):
            fn["parameters"] = json.loads(fn["parameters"])
    return tools


def in_val(family_id: str, frac: float) -> bool:
    h = int(hashlib.sha256(family_id.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="train", choices=["train", "eval"])
    p.add_argument("--out-dir", default=str(TRAIN_DIR.parent / "data" / "train_tool_use"))
    p.add_argument("--val-frac", type=float, default=0.03, help="Fraction of families held out as val.jsonl.")
    p.add_argument("--revision", default=None, help="Dataset git revision (default: main).")
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    parquet = hf_hub_download(
        REPO_ID, f"data/{args.split}-00000-of-00001.parquet", repo_type="dataset",
        revision=args.revision, local_dir=raw_dir,
    )
    df = pd.read_parquet(parquet)
    print(f"{REPO_ID} [{args.split}]: {len(df)} rows, {df.family_id.nunique()} families")

    files = {"train": out_dir / f"{args.split}.jsonl"}
    if args.split == "train" and args.val_frac > 0:
        files["val"] = out_dir / "val.jsonl"
    handles = {k: v.open("w") for k, v in files.items()}
    counts = dict.fromkeys(files, 0)
    for row in df.itertuples(index=False):
        dest = "val" if "val" in files and in_val(row.family_id, args.val_frac) else "train"
        record = {
            "messages": json.dumps([convert_message(m) for m in row.messages], ensure_ascii=False),
            "tools": json.dumps(convert_tools(row.tools), ensure_ascii=False),
            **{k: getattr(row, k) for k in METADATA},
        }
        handles[dest].write(json.dumps(record, ensure_ascii=False) + "\n")
        counts[dest] += 1
    for h in handles.values():
        h.close()
    for k, path in files.items():
        print(f"  {path}: {counts[k]} rows")


if __name__ == "__main__":
    main()
