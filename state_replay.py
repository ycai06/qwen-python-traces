"""Replay the state prompt screen and held-out comparison without model access."""

import json
from pathlib import Path
from types import SimpleNamespace

from analyze import load_groups, summarize, validated_records
from intervals import compare
from transitions import diagnostics


def inputs(name, arms, split="dev", count=100, offset=0):
    return SimpleNamespace(
        path=Path("results/state") / name,
        arms=arms,
        split=split,
        count=count,
        offset=offset,
        run="UD-Q4_K_XL-b12977-cpu",
        model="qwen4",
    )


def screen():
    first = inputs("state-dev.jsonl", ["state", "equation"])
    second = inputs("state-rows.jsonl", ["rows"])
    groups, families = load_groups(first)
    extra, other = load_groups(second)
    if families != other:
        raise ValueError("Unmatched development sample")
    return {
        "scores": summarize({**groups, **extra}, families),
        "steps": {
            **diagnostics(validated_records(first)),
            **diagnostics(validated_records(second)),
        },
    }


def holdout():
    args = inputs("state-test.jsonl", ["direct", "table", "rows"], "test", 180, 20)
    groups, families = load_groups(args)
    with Path("results/transfer.jsonl").open(encoding="utf-8", newline="\n") as stream:
        used = {json.loads(line)["id"] for line in stream}
    if len(used) != 20 or used.intersection(families):
        raise ValueError("Previously evaluated test programs")
    return {
        "scores": summarize(groups, families),
        "steps": diagnostics(validated_records(args)),
        "rows_vs_table": compare(groups, families, "table"),
        "rows_vs_direct": compare(groups, families, "direct"),
    }


if __name__ == "__main__":
    print(
        json.dumps({"screen": screen(), "holdout": holdout()}, sort_keys=True, indent=2)
    )
