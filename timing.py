"""Replay holdout latency and throughput before and after the client restart.

Only saved requests contribute elapsed time. Downtime and the interrupted
request are excluded. The p95 is the nearest rank, ceil(0.95 * n).
"""

import json
from math import fsum
from statistics import median

from analyze import grade, validated_records
from state_replay import inputs

ARMS = ("direct", "table", "rows")
BEFORE_RESTART = 285  # Three responses per program, 95 complete triples.


def window(records):
    """Count strict latency wins by ID and aggregate throughput over all requests."""
    groups = {arm: {} for arm in ARMS}
    for row, record in records:
        items = groups[record["arm"]]
        if row["id"] in items:
            raise ValueError("Duplicate program within an arm")
        items[row["id"]] = grade(record, row)

    rows = groups["rows"]
    if not rows or any(g.keys() != rows.keys() for g in groups.values()):
        raise ValueError("Expected a nonempty window of matched triples")

    report = {"programs": len(rows)}
    rates = {}
    for arm, items in groups.items():
        times = sorted(v["seconds"] for v in items.values())
        total = fsum(times)
        correct = sum(v["correct"] for v in items.values())
        rates[arm] = 60 * correct / total
        report[arm] = {
            "correct": correct,
            "seconds": round(total, 3),
            "correct_per_minute": round(rates[arm], 3),
            "median_seconds": round(median(times), 3),
            "p95_seconds": round(times[(95 * len(times) - 1) // 100], 3),
        }
    for arm in ("direct", "table"):
        report[f"rows_vs_{arm}"] = {
            "rows_faster": sum(
                rows[k]["seconds"] < groups[arm][k]["seconds"] for k in rows
            ),
            "correct_per_minute_ratio": round(rates["rows"] / rates[arm], 5)
            if rates[arm]
            else None,
        }
    return report


def replay():
    args = inputs("state-test.jsonl", ARMS, "test", 180, 20)
    records = list(validated_records(args))
    return {
        "all": window(records),
        "before_restart": window(records[:BEFORE_RESTART]),
        "after_restart": window(records[BEFORE_RESTART:]),
    }


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2, allow_nan=False))
