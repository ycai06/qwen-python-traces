"""Matched three-, five- and nine-iteration programs for the rows prompt."""

import json
import random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from transitions import OPS

LENGTHS = {3: "three", 5: "five", 9: "nine"}
EXPRESSIONS = tuple(OPS)


def schedule_lengths(count, arms, offset=0):
    """Each block uses all eight expressions. Count denotes base programs."""
    if tuple(arms) != ("rows",):
        raise ValueError("Length experiment requires --arms rows")
    if count <= 0 or count % 8 or offset < 0 or offset % 8:
        raise ValueError(
            "Use positive blocks of eight base programs and an offset divisible by eight"
        )
    rng = random.Random(14122026)
    for block in range((count + offset) // 8):
        order = list(range(8))
        rng.shuffle(order)
        for kind in order:
            start_a, start_b = rng.sample(range(1, 18), 2)
            xs = rng.sample(range(1, 20), 9)
            modulus = rng.randrange(7, 23)
            if block < offset // 8:
                continue
            expr = EXPRESSIONS[kind]
            a, b = start_a, start_b
            trace = []
            for x in xs:
                a, b = b, OPS[expr](a, b, x) % modulus
                trace.append(b)
            turn = (block + kind) % 3
            lengths = list(LENGTHS)
            for n in lengths[turn:] + lengths[:turn]:
                code = (
                    f"def f():\n    a, b = {start_a}, {start_b}\n"
                    f"    for x in {xs[:n]}:\n        a, b = b, ({expr}) % {modulus}\n    return b"
                )
                yield (
                    {
                        "id": f"length-{block * 8 + kind}-{n}",
                        "family": kind,
                        "code": code,
                        "trace": trace[:n],
                        "answer": trace[n - 1],
                    },
                    "rows",
                )


def length_summary(records):
    from analyze import grade, parse_output

    data = defaultdict(list)
    starts = defaultdict(dict)
    for row, record in records:
        n = len(row["trace"])
        score = grade(record, row)
        data[n].append(score)
        _, values, _ = parse_output(record, n)
        base = row["id"].rsplit("-", 1)[0]
        if n in starts[base]:
            raise ValueError("Duplicate length for base program")
        starts[base][n] = values
    if not starts or any(v.keys() != LENGTHS.keys() for v in starts.values()):
        raise ValueError("Expected one matched triple for each base program")
    report = {}
    for n, items in sorted(data.items()):
        seconds = sum(s["seconds"] for s in items)
        correct = sum(s["correct"] for s in items)
        report[str(n)] = {
            "count": len(items),
            "correct": correct,
            "correct_per_minute": round(60 * correct / seconds, 3),
            "seconds": round(seconds, 3),
            "tokens": sum(s["tokens"] for s in items),
            "cutoffs": sum(s["cutoff"] for s in items),
            "parsed": sum(s["parsed"] for s in items),
            "parsed_trace": sum(s["trace_parsed"] for s in items),
            "joint": sum(s["joint"] for s in items),
            "prefix": [sum(s[f"prefix_{i}"] for s in items) for i in range(1, n + 1)],
        }
    for short, long in ((3, 5), (3, 9), (5, 9)):
        valid = [v for v in starts.values() if v[short] and v[long]]
        report[f"{short}_vs_{long}"] = {
            "both_parsed": len(valid),
            "same_prefix": sum(v[short] == v[long][:short] for v in valid),
        }
    return report


if __name__ == "__main__":
    from analyze import validated_records

    args = SimpleNamespace(
        path=Path("results/state/lengths.jsonl"),
        arms=["rows"],
        split="lengths",
        count=48,
        offset=0,
        model="qwen4",
        run="UD-Q4_K_XL-b12977-cpu",
    )
    print(json.dumps(length_summary(validated_records(args)), indent=2, sort_keys=True))
