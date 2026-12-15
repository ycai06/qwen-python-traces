"""Recompute the CPU study, matching the separate follow-up by program ID."""

import json
from pathlib import Path
from types import SimpleNamespace

from analyze import load_groups, summarize
from study import DEFAULT_ARMS


def responses(*files):
    by_request = {}
    for name in files:
        with (Path("results") / name).open(encoding="utf-8", newline="\n") as stream:
            for row in map(json.loads, stream):
                key = row["request"]
                if key in by_request:
                    raise ValueError("Duplicate request")
                by_request[key] = (row["output"], row["stop"])
    return by_request


def replay():
    def read(name, arms, count=100, split="dev"):
        return load_groups(
            SimpleNamespace(
                path=Path("results") / name,
                count=count,
                split=split,
                arms=arms,
                model="qwen4",
                run="UD-Q4_K_XL-b12977-cpu",
            )
        )

    main, families = read("long.jsonl", DEFAULT_ARMS)
    followup, other = read("compact.jsonl", ["compact"])
    if families != other:
        raise ValueError("Follow-up IDs do not match")
    transfer = read("transfer.jsonl", ["direct", "compact"], 20, "test")
    read("repeat.jsonl", ["direct", "compact"], 4)
    read("single-repeat.jsonl", ["single"], 4)
    originals = responses("long.jsonl", "compact.jsonl")
    repeats = responses("repeat.jsonl", "single-repeat.jsonl")
    return {
        "repeat": {
            "count": len(repeats),
            "same_text_and_stop": sum(
                originals[key] == reply for key, reply in repeats.items()
            ),
        },
        "dev": summarize({**main, **followup}, families),
        "transfer": summarize(*transfer),
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
