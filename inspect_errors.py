"""Inspect matched full-loop responses and the first incorrect b update offline."""

import argparse
import json

from analyze import TRACE_ARMS, grade, parse_output, validated_records
from state_replay import inputs
from study import DEFAULT_ARMS
from transitions import audit

# Each file must pass validation with the original arm order, even when only
# one arm or one ID is requested. The single-update task has a different target.
DATASETS = {
    "dev": (
        inputs("state-dev.jsonl", ["state", "equation"]),
        inputs("state-rows.jsonl", ["rows"]),
        inputs("../long.jsonl", DEFAULT_ARMS),
        inputs("../compact.jsonl", ["compact"]),
    ),
    "transfer": (
        inputs("../transfer.jsonl", ["direct", "compact"], split="test", count=20),
    ),
    "lengths": (inputs("lengths.jsonl", ["rows"], split="lengths", count=48),),
    "holdout": (
        inputs(
            "state-test.jsonl",
            ["direct", "table", "rows"],
            split="test",
            count=180,
            offset=20,
        ),
    ),
}


def describe(row, record, raw=False):
    scores = grade(record, row)
    answer, values, _ = parse_output(record, len(row["trace"]))
    result = {
        "correct": bool(scores["correct"]),
        "answer": int(answer[1]) if answer else None,
        "stop": record["stop"],
        "tokens": scores["tokens"],
    }
    if record["arm"] in TRACE_ARMS:
        steps = audit(row, values) if values else []
        first = next(
            (i for i, s in enumerate(steps, 1) if s["reported"] != s["gold"]), None
        )
        result.update(trace=values or None, first_bad_step=first, steps=steps)
    if raw:
        result["output"] = record["output"]
    return result


def load(dataset, arms, raw=False):
    """Read all required files before emitting any results."""
    sources = DATASETS[dataset]
    choices = {a for source in sources for a in source.arms if a != "single"}
    if not arms or len(arms) != len(set(arms)) or not choices.issuperset(arms):
        raise ValueError(
            f"Choose distinct arms from {', '.join(sorted(choices))} for {dataset}"
        )
    requested = set(arms)
    cases = {}
    for source in sources:
        if requested.isdisjoint(source.arms):
            continue
        if not source.path.is_file():
            raise ValueError(
                f"Missing {dataset} responses at {source.path}. Run from the repository root with the complete dataset."
            )
        for row, record in validated_records(source):
            arm = record["arm"]
            if arm not in arms:
                continue
            case = cases.setdefault(row["id"], {**row, "arms": {}})
            case["arms"][arm] = describe(row, record, raw)
    for case in cases.values():
        if case["arms"].keys() != requested:
            raise ValueError(f"Unmatched program {case['id']}")
        case["arms"] = {a: case["arms"][a] for a in arms}
    return cases


def matches(case, kind, first=None):
    replies = case["arms"].values()
    if kind == "split" and len({r["correct"] for r in replies}) < 2:
        return False
    for r in replies:
        if first is not None and r.get("first_bad_step") != first:
            continue
        incorrect = not r["correct"]
        wrong_step = r.get("first_bad_step") is not None
        malformed = r["answer"] is None or ("trace" in r and r["trace"] is None)
        if {
            "all": True,
            "error": incorrect or wrong_step or malformed,
            "answer": incorrect,
            "trace": wrong_step,
            "lucky": wrong_step and not incorrect,
            "format": malformed,
            "split": True,
        }[kind]:
            return True
    return False


def show(case, detailed):
    print(f"{case['id']}   target {case['answer']}   reference {case['trace']}")
    if detailed:
        print(case["code"])
    for arm, r in case["arms"].items():
        status = "correct" if r["correct"] else "incorrect"
        value = r["answer"] if r["answer"] is not None else "missing"
        line = f"  {arm:<9} {value!s:>7} {status:<9} {r['tokens']:>4} tokens"
        if r["stop"] == "length":
            line += "  cutoff"
        if "trace" in r:
            if not r["trace"]:
                line += "  missing trace"
            else:
                line += f"  {r['trace']}"
                if r["first_bad_step"]:
                    line += f"  first mismatch at step {r['first_bad_step']}"
        print(line)
        if detailed and r.get("steps"):
            print(
                "      step   x   old a   old b   expected   reported   gold   transition"
            )
            for i, s in enumerate(r["steps"], 1):
                print(
                    f"      {i:>4} {s['x']:>3} {s['a']:>7} {s['b']:>7} {s['expected']:>10} {s['reported']:>10} {s['gold']:>6}   {s['kind']}"
                )
        if "output" in r:
            print("    " + json.dumps(r["output"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="dev")
    parser.add_argument("--arms", nargs="+", help="Full-loop prompts in display order")
    parser.add_argument("--id", help="Inspect a single program with per-step detail")
    parser.add_argument(
        "--kind",
        choices=["all", "error", "answer", "trace", "lucky", "format", "split"],
        help="Default is error, or all with --id. Split means one answer is correct and another is wrong.",
    )
    parser.add_argument(
        "--first-step",
        type=int,
        choices=range(1, 10),
        help="First reported b that differs from the reference",
    )
    parser.add_argument(
        "--limit", type=int, default=10, help="Maximum programs displayed (0 for all)"
    )
    parser.add_argument(
        "--raw", action="store_true", help="Include escaped model outputs"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured results including per-step detail",
    )
    args = parser.parse_args(argv)
    defaults = {"transfer": ["direct", "compact"], "lengths": ["rows"]}
    arms = args.arms or defaults.get(args.dataset, ["table", "rows"])
    if args.first_step and args.first_step > 5 and args.dataset != "lengths":
        parser.error("Steps beyond five require --dataset lengths")
    kind = args.kind or ("all" if args.id else "error")
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if kind == "split" and len(arms) < 2:
        parser.error("--kind split requires at least two arms")
    try:
        cases = load(args.dataset, arms, args.raw)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.id and args.id not in cases:
        parser.error(f"Unknown program {args.id} for {args.dataset}")
    selected = [
        case
        for key, case in cases.items()
        if (not args.id or args.id == key) and matches(case, kind, args.first_step)
    ]
    shown = selected[: args.limit or None]
    if args.json:
        print(json.dumps({"matched": len(selected), "programs": shown}, indent=2))
    else:
        print(f"Showing {len(shown)} of {len(selected)} matching programs")
        for case in shown:
            show(case, bool(args.id))


if __name__ == "__main__":
    main()
