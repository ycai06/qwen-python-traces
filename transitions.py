"""Check the reported b values against the state implied by earlier reports."""

import re

# Match generator-owned programs only. Neither program strings nor responses are
# evaluated here. An unknown expression fails closed.
PROGRAM = re.compile(
    r"def f\(\):\n    a, b = (\d+), (\d+)\n"
    r"    for x in \[(\d+(?:, \d+){2,8})\]:\n"
    r"        a, b = b, \((.+)\) % (\d+)\n    return b"
)
OPS = {
    "a+x": lambda a, b, x: a + x,
    "a*x+b": lambda a, b, x: a * x + b,
    "a-b+x": lambda a, b, x: a - b + x,
    "a^x": lambda a, b, x: a ^ x,
    "a*x-b": lambda a, b, x: a * x - b,
    "b-x": lambda a, b, x: b - x,
    "a+2*x": lambda a, b, x: a + 2 * x,
    "(a+x)^b": lambda a, b, x: (a + x) ^ b,
}


def audit(row, values):
    """Partition steps by local validity and agreement with the reference."""
    match = PROGRAM.fullmatch(row["code"])
    if not match or match[4] not in OPS:
        raise ValueError("Unknown program")
    if len(values) != len(row["trace"]) or any(type(v) is not int for v in values):
        raise ValueError("Expected one integer per iteration")
    a, b = int(match[1]), int(match[2])
    op, modulus = OPS[match[4]], int(match[5])
    steps = []
    for x, reported, gold in zip(
        map(int, match[3].split(", ")), values, row["trace"], strict=True
    ):
        expected = op(a, b, x) % modulus
        if reported == gold:
            kind = "consistent" if reported == expected else "rejoined"
        else:
            kind = "propagated" if reported == expected else "violation"
        steps.append(
            {
                "x": x,
                "a": a,
                "b": b,
                "expected": expected,
                "reported": reported,
                "gold": gold,
                "kind": kind,
            }
        )
        a, b = b, reported
    return steps


def diagnostics(records, example=None):
    from collections import Counter, defaultdict

    from analyze import TRACE_ARMS, parse_output

    totals = defaultdict(Counter)
    for row, record in records:
        arm = record["arm"]
        if arm not in TRACE_ARMS or (example and row["id"] != example):
            continue
        counts = totals[arm]
        counts["programs"] += 1
        answer, values, _ = parse_output(record, len(row["trace"]))
        if not values:
            counts["missing"] += 1
            continue
        steps = audit(row, values)
        if example:
            counts["steps"] = steps
        counts.update(step["kind"] for step in steps)
        counts["different_final"] += int(bool(answer and int(answer[1]) != values[-1]))
        counts["missing_final"] += int(not answer)
        counts["lucky_final"] += int(
            bool(answer and int(answer[1]) == row["answer"] and values != row["trace"])
        )
        counts["single_local_error"] += int(
            sum(s["expected"] != s["reported"] for s in steps) == 1
        )
    if example and not totals:
        raise ValueError("No trace prompt for requested example")
    return {k: dict(v) for k, v in totals.items()}


if __name__ == "__main__":
    import json

    from analyze import validated_records
    from study import parse_args

    args = parse_args(__doc__, example=True)
    print(
        json.dumps(
            diagnostics(validated_records(args), args.example), indent=2, sort_keys=True
        )
    )
