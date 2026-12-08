#!/usr/bin/env python3
"""Synthetic agent-style chat data for smoke-testing the training pipeline.

Each row: system prompt + tool definitions, a user request, an assistant tool call, a
(possibly very long) tool output that hides an access code, and a final assistant answer
that must quote the code. The answer is learnable, so training loss should fall.

  python scripts/make_dummy_data.py --out /tmp/dummy.jsonl --n 400 --long-frac 0.05
"""

import argparse
import json
import random
import string

WORDS = (
    "agent request policy token sandbox shell network file permission audit user process "
    "kernel socket config secret header payload service deploy container image registry "
    "log trace error warning debug session cookie origin script module package build"
).split()
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


def filler(rng: random.Random, n_tokens: int) -> str:
    # ~1.1 Qwen3.5 tokens per word with this vocabulary
    n_words = max(1, int(n_tokens / 1.1))
    lines, line = [], []
    for _ in range(n_words):
        line.append(rng.choice(WORDS))
        if len(line) >= 12:
            lines.append(" ".join(line))
            line = []
    lines.append(" ".join(line))
    return "\n".join(lines)


def make_row(rng: random.Random, target_tokens: int) -> dict:
    code = "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
    path = f"/srv/app/{rng.choice(WORDS)}_{rng.randint(0, 999)}.log"
    body = filler(rng, target_tokens)
    cut = rng.randint(0, len(body))
    tool_output = body[:cut] + f"\nACCESS_CODE={code}\n" + body[cut:]
    final = {"role": "assistant", "content": f"The access code recorded in {path} is {code}."}
    if rng.random() < 0.5:
        final["reasoning_content"] = f"The tool output contains a line ACCESS_CODE={code}, so I report it."
    return {
        "messages": [
            {"role": "system", "content": "You are a careful security assistant operating in a sandbox."},
            {"role": "user", "content": f"What access code is recorded in {path}?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": path}}}],
            },
            {"role": "tool", "content": tool_output},
            final,
        ],
        "tools": TOOLS,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--min-tokens", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--long-frac", type=float, default=0.05, help="Fraction of rows near --long-tokens.")
    p.add_argument("--long-tokens", type=int, default=60000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = random.Random(args.seed)
    with open(args.out, "w") as f:
        for _ in range(args.n):
            if rng.random() < args.long_frac:
                n = rng.randint(int(args.long_tokens * 0.9), args.long_tokens)
            else:
                n = int(rng.uniform(args.min_tokens, args.max_tokens))
            f.write(json.dumps(make_row(rng, n)) + "\n")
    print(f"wrote {args.n} rows to {args.out}")


if __name__ == "__main__":
    main()
