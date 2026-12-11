"""Strict format score and answer score are intentionally separate."""

import json
import re
import sys
from collections import defaultdict

from pilot import examples


def grade(row):
    s = row["output"].strip()
    if row["stop"] != "stop":
        return False, False, False
    match = (
        re.fullmatch(r"(?:[0-9]+, *){4}[0-9]+\n[0-9]+", s)
        if row["arm"] == "trace"
        else re.fullmatch("[0-9]+", s)
    )
    last = s.splitlines()[-1].strip() if s else ""
    correct = bool(re.fullmatch("[0-9]+", last)) and int(last) == row["answer"]
    return (
        correct,
        bool(match),
        bool(
            match
            and row["arm"] == "trace"
            and list(map(int, s.splitlines()[0].split(","))) == row["trace"]
        ),
    )


def report(path):
    groups = defaultdict(dict)
    gold = {r["id"]: r for r in examples("dev", 100)}
    for line in open(path):
        row = json.loads(line)
        arm = row["arm"]
        key = row["id"]
        if key in groups[arm] or any(row[k] != v for k, v in gold[key].items()):
            raise ValueError("Duplicate or mismatched record")
        groups[arm][key] = row
    for arm in ["direct", "trace"]:
        if groups[arm].keys() != gold.keys():
            raise ValueError("Incomplete arm")
        rows = list(groups[arm].values())
        correct, format_ok, traces = map(sum, zip(*(grade(r) for r in rows)))
        elapsed = sum(r["seconds"] for r in rows)
        print(
            arm,
            dict(
                correct=correct,
                format_ok=format_ok,
                exact_sequences=traces,
                length_stops=sum(r["stop"] == "length" for r in rows),
                correct_per_minute=round(correct * 60 / elapsed, 2),
                seconds=round(elapsed, 2),
                tokens=sum(r["usage"]["completion_tokens"] for r in rows),
            ),
        )
    for x, y in [(True, False), (False, True)]:
        print(
            "direct",
            x,
            "trace",
            y,
            sum(
                grade(groups["direct"][k])[0] == x and grade(groups["trace"][k])[0] == y
                for k in gold
            ),
        )


if __name__ == "__main__":
    report(sys.argv[1])
