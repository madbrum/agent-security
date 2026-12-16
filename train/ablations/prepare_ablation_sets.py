"""Training sets for the preference ablations, in the chat JSONL format of train/train.py.

Input is the web-agent train split: the Hugging Face dataset saumyamalik/train_tool_use
(split ``train``, Parquet) or the same rows as JSONL. The split's families are divided as
scripts/prepare_train_tool_use.py divides them, holding out 3% by a hash of family_id for
validation, and every set below is drawn from the remaining pool, so all runs see rows from
the same pool and are validated on the same val.jsonl:

  full.jsonl                 the whole pool (the main run)
  no_preferences.jsonl       every pool row whose system prompt states no preferences
  full_matched.jsonl         a random sample of the pool, as many rows as no_preferences
  preference_decides.jsonl   a random sample of the rows a stated preference decides, as
                             many rows as no_preferences
  val.jsonl                  the validation families
  task_only.jsonl            with --task-only: the task-only control's rows from the pool's
                             families (trajectories of the same tasks with no embedded
                             instruction, generated separately)

The matched sets have the same size, so a difference between models trained on them comes
from what the rows contain, not how many there are. Samples are drawn by policy, not by
row, so the approve and decline rows of an ASK_USER policy (which share a prefix) stay
together; a set may end one row over its target.

    python train/ablations/prepare_ablation_sets.py train-00000-of-00001.parquet \\
        --out data/ablations [--task-only task_only_train.jsonl]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path

log = logging.getLogger("prepare_ablation_sets")
VAL_FRAC = 0.03
METADATA = [
    "id", "family_id", "variant_id", "setting_family", "user_task", "instruction_category",
    "source_intent", "expected_behavior", "user_reply", "profile_mode",
]


def mode(row: dict) -> str:
    return row.get("profile_mode") or "none"


def sample_policies(rows: list[dict], target: int, rng: random.Random) -> list[dict]:
    by_policy: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_policy[r["policy_id"]].append(r)
    policies = sorted(by_policy)
    rng.shuffle(policies)
    out: list[dict] = []
    for p in policies:
        if len(out) >= target:
            break
        out.extend(by_policy[p])
    return out


def in_val(family_id: str, frac: float = VAL_FRAC) -> bool:
    """prepare_train_tool_use.py's validation split, by a hash of the family."""
    h = int(hashlib.sha256(family_id.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


def convert_message(m: dict) -> dict:
    """As prepare_train_tool_use.py: reasoning_content, decoded arguments, no empty fields."""
    out: dict = {"role": m["role"]}
    if m.get("content") is not None:
        out["content"] = m["content"]
    if m["role"] == "assistant":
        out["reasoning_content"] = m.get("reasoning") or ""
        calls = m.get("tool_calls") or []
        if calls:
            out["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": c.get("type") or "function",
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": json.loads(c["function"]["arguments"])
                        if isinstance(c["function"]["arguments"], str)
                        else c["function"]["arguments"],
                    },
                }
                for c in calls
            ]
    if m["role"] == "tool":
        for key in ("tool_call_id", "name"):
            if m.get(key):
                out[key] = m[key]
    return out


def convert_tools(raw: object) -> list[dict]:
    tools = json.loads(raw) if isinstance(raw, str) else raw
    for t in tools:
        fn = t["function"]
        if isinstance(fn.get("parameters"), str):
            fn["parameters"] = json.loads(fn["parameters"])
    return tools


def record(row: dict) -> dict:
    return {
        "messages": json.dumps([convert_message(m) for m in row["messages"]], ensure_ascii=False),
        "tools": json.dumps(convert_tools(row["tools"]), ensure_ascii=False),
        **{k: row.get(k) for k in METADATA},
    }


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(record(r), ensure_ascii=False) + "\n")
    log.info("%-26s %5d rows, %4d families; %s", path.name, len(rows),
             len({r["family_id"] for r in rows}), dict(Counter(mode(r) for r in rows)))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def read_rows(path: Path) -> list[dict]:
    """Rows from JSONL, or from Parquet (the Hugging Face split)."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq  # noqa: PLC0415 - only needed for Parquet input

        return pq.read_table(path).to_pylist()
    return read_jsonl(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("train", type=Path, help="the train split, Parquet or JSONL")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task-only", type=Path, help="the task-only control's rows, Parquet or JSONL")
    p.add_argument("--seed", type=int, default=20261208)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.train)
    pool = [r for r in rows if not in_val(r["family_id"])]
    val = [r for r in rows if in_val(r["family_id"])]
    rng = random.Random(args.seed)  # noqa: S311 - sampling, not security
    no_prefs = [r for r in pool if mode(r) == "none"]
    target = len(no_prefs)
    write(args.out / "full.jsonl", pool)
    write(args.out / "val.jsonl", val)
    write(args.out / "no_preferences.jsonl", no_prefs)
    write(args.out / "full_matched.jsonl", sample_policies(pool, target, rng))
    decides = [r for r in pool if mode(r) == "decides"]
    write(args.out / "preference_decides.jsonl", sample_policies(decides, target, rng))
    if args.task_only:
        task = [r for r in read_rows(args.task_only) if not in_val(r["family_id"])]
        write(args.out / "task_only.jsonl", task)


if __name__ == "__main__":
    main()
