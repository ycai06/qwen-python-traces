"""Replay the 20-pair prompt diagnostic against the same baseline IDs."""

import json
import random
from pathlib import Path
from pilot import examples
from score import grade


def compare():
    cases = list(examples("dev", 100))
    random.Random(11).shuffle(cases)
    gold = {r["id"]: r for r in cases[:20]}
    for file in ("constrained.jsonl", "worked.jsonl"):
        rows = [json.loads(line) for line in Path(file).read_text().splitlines()]
        for arm in ("direct", "trace"):
            group = [r for r in rows if r["arm"] == arm and r["id"] in gold]
            if len(group) != 20 or set(r["id"] for r in group) != gold.keys():
                raise ValueError("Incorrect pairing")
            for r in group:
                if any(r[k] != v for k, v in gold[r["id"]].items()):
                    raise ValueError("Wrong task")
            correct, formatted, exact = map(sum, zip(*(grade(r) for r in group)))
            first = (
                sum(
                    grade(r)[1] and int(r["output"].split(",")[0]) == r["trace"][0]
                    for r in group
                )
                if arm == "trace"
                else None
            )
            seconds = sum(r["seconds"] for r in group)
            print(
                file,
                arm,
                dict(
                    correct=correct,
                    formatted=formatted,
                    exact=exact,
                    first=first,
                    seconds=round(seconds, 2),
                    correct_per_min=round(60 * correct / seconds, 2),
                ),
            )


if __name__ == "__main__":
    compare()
