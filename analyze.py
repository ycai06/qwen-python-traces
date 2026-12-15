"""Replay a complete study. No generated text is executed."""

import json
import math
import re
from collections import defaultdict

from study import schedule, validate

TRACE_ARMS = ("table", "compact", "state", "equation", "rows")
ANSWER = re.compile(r"ANSWER: *([0-9]{1,4})")
TRACE = {
    n: re.compile(r"TRACE: *([0-9]{1,4}(?: *, *[0-9]{1,4}){" + str(n - 1) + "})")
    for n in (3, 5, 9)
}


def parse_output(record, n=5):
    arm = record["arm"]
    lines = record["output"].strip().splitlines() if record["stop"] == "stop" else []
    answer = ANSWER.fullmatch(lines[-1].strip()) if lines else None
    nonempty = [line.strip() for line in lines if line.strip()]
    trace = (
        TRACE[n].fullmatch(nonempty[-2])
        if arm in TRACE_ARMS and len(nonempty) > 1
        else None
    )
    values = list(map(int, trace[1].split(","))) if trace else []
    return answer, values, bool(values and lines[-2].strip())


def grade(record, row):
    arm = record["arm"]
    answer, values, adjacent = parse_output(record, len(row["trace"]))
    target = row["trace"][0] if arm == "single" else row["answer"]
    correct = bool(answer and int(answer[1]) == target)
    result = {
        "correct": int(correct),
        "parsed": int(bool(answer)),
        "cutoff": int(record["stop"] == "length"),
        "reasoning": int(record["reasoning_present"]),
        "tokens": record["usage"]["completion_tokens"],
        "seconds": record["seconds"],
    }
    if arm in TRACE_ARMS:
        result.update(
            trace_parsed=int(bool(values)),
            trace_adjacent=int(adjacent),
            joint=int(correct and values == row["trace"]),
        )
        for i in range(1, len(row["trace"]) + 1):
            result[f"prefix_{i}"] = int(values[:i] == row["trace"][:i])
    return result


def paired(left, right, challenger="table", baseline="direct"):
    if left.keys() != right.keys() or not left:
        raise ValueError("Expected matched programs")
    wins = sum(right[k]["correct"] > left[k]["correct"] for k in left)
    losses = sum(right[k]["correct"] < left[k]["correct"] for k in left)
    n = wins + losses
    probability = min(
        1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    )
    return {
        f"{challenger}_only": wins,
        f"{baseline}_only": losses,
        "delta_pp": round(100 * (wins - losses) / len(left), 3),
        "exact_mcnemar_p": probability,
    }


def validated_records(args):
    with args.path.open(encoding="utf-8", newline="\n") as stream:
        records = stream.readlines()
    jobs = list(schedule(args.split, args.count, args.arms, getattr(args, "offset", 0)))
    if len(records) != len(jobs):
        raise ValueError(f"Expected {len(jobs)} responses, found {len(records)}")
    for line, (row, arm) in zip(records, jobs):
        record = json.loads(line)
        validate(record, row, arm, args.model, args.run)
        yield row, record


def load_groups(args):
    groups = defaultdict(dict)
    families = {}
    for row, record in validated_records(args):
        arm = record["arm"]
        groups[arm][row["id"]] = grade(record, row)
        families[row["id"]] = row["family"]
    return groups, families


def analyze(args):
    if args.split == "lengths":
        from lengths import length_summary

        return length_summary(validated_records(args))
    return summarize(*load_groups(args))


def summarize(groups, families):
    report = {}
    for arm, items in groups.items():
        totals = {
            key: sum(r[key] for r in items.values())
            for key in next(iter(items.values()))
        }
        totals["correct_per_minute"] = round(
            60 * totals["correct"] / totals["seconds"], 3
        )
        totals["seconds"] = round(totals["seconds"], 3)
        totals["correct_by_family"] = [
            sum(v["correct"] for k, v in items.items() if families[k] == f)
            for f in range(4)
        ]
        totals["count"] = len(items)
        totals["correct_per_1k_tokens"] = (
            round(1000 * totals["correct"] / totals["tokens"], 3)
            if totals["tokens"]
            else None
        )
        report[arm] = totals
    if {"direct", "table"} <= groups.keys():
        report["paired"] = paired(groups["direct"], groups["table"])
    if {"direct", "compact"} <= groups.keys():
        report["compact_vs_direct"] = paired(
            groups["direct"], groups["compact"], "compact"
        )
    for candidate in ("state", "equation", "rows"):
        if {"direct", candidate} <= groups.keys():
            report[candidate + "_vs_direct"] = paired(
                groups["direct"], groups[candidate], candidate
            )
    return report


if __name__ == "__main__":
    from study import parse_args

    print(json.dumps(analyze(parse_args(__doc__)), indent=2, sort_keys=True))
