#!/usr/bin/env python3
"""Validate a training JSONL file and report token-length stats before launching a run.

  .venv/bin/python scripts/check_data.py /path/train.jsonl [--format chat|text] [--seq-len 65536]

Rows whose rendered length exceeds --seq-len are dropped by training
(excess_length_strategy: drop), so they are listed here.
"""

import argparse
import json
import statistics
import sys

from transformers import AutoTokenizer

VALID_ROLES = {"system", "user", "assistant", "tool"}


def decode_json_fields(row: dict) -> None:
    """axolotl accepts `messages` / `tools` (and each tool's `parameters`) as JSON strings."""
    for key in ("messages", "tools"):
        if isinstance(row.get(key), str):
            row[key] = json.loads(row[key])
    for tool in row.get("tools") or []:
        fn = tool.get("function", {}) if isinstance(tool, dict) else {}
        if isinstance(fn.get("parameters"), str):
            fn["parameters"] = json.loads(fn["parameters"])


def validate_chat(row: dict) -> str | None:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return "missing/empty 'messages' list"
    for m in msgs:
        if m.get("role") not in VALID_ROLES:
            return f"bad role {m.get('role')!r}"
        if "content" not in m and not m.get("tool_calls"):
            return "message without content or tool_calls"
    if not any(m["role"] == "assistant" for m in msgs):
        return "no assistant turn (nothing to train on)"
    if "tools" in row and not isinstance(row["tools"], list):
        return "'tools' must be a list"
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--format", choices=["chat", "text"], default="chat")
    p.add_argument("--seq-len", type=int, default=65536)
    p.add_argument("--global-batch", type=int, default=8, help="Packed rows per optimizer step.")
    p.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    lengths, errors, too_long = [], [], []
    with open(args.path) as f:
        for i, line in enumerate(f):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append((i, f"invalid JSON: {e}"))
                continue
            if args.format == "chat":
                try:
                    decode_json_fields(row)
                except json.JSONDecodeError as e:
                    errors.append((i, f"messages/tools string is not valid JSON: {e}"))
                    continue
                err = validate_chat(row)
                if err:
                    errors.append((i, err))
                    continue
                text = tok.apply_chat_template(row["messages"], tools=row.get("tools"), tokenize=False)
                ids = tok(text, add_special_tokens=False)["input_ids"]
            else:
                if not isinstance(row.get("text"), str):
                    errors.append((i, "missing 'text' string"))
                    continue
                ids = tok(row["text"])["input_ids"]
            n = len(ids) + 1
            lengths.append(n)
            if n > args.seq_len:
                too_long.append((i, n))

    print(f"rows ok: {len(lengths)}   schema errors: {len(errors)}   over seq_len={args.seq_len}: {len(too_long)}")
    for i, err in errors[:20]:
        print(f"  row {i}: {err}")
    for i, n in too_long[:20]:
        print(f"  row {i}: {n} tokens (will be dropped)")
    if not lengths:
        sys.exit(1)

    kept = [n for n in lengths if n <= args.seq_len]
    q = statistics.quantiles(lengths, n=100)
    total = sum(kept)
    # first-fit packing is ~95-99% efficient on long rows; this is a lower bound on rows
    packed_rows = total / args.seq_len
    print(
        f"tokens/row: mean={statistics.mean(lengths):.0f} p50={q[49]:.0f} p90={q[89]:.0f} "
        f"p99={q[98]:.0f} max={max(lengths)}\n"
        f"total tokens kept: {total / 1e6:.1f}M -> ~{packed_rows:.0f}+ packed rows of {args.seq_len} "
        f"-> ~{packed_rows / args.global_batch:.0f}+ optimizer steps/epoch at global_batch={args.global_batch}"
    )
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
