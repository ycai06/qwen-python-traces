"""Post-hoc controls and trace diagnostics. No execution of model output."""

from collections import Counter
from pilot import examples
from score import grade
import json, re


def controls():
    mode = Counter(r["answer"] for r in examples("train", 1024)).most_common(1)[0][0]
    rows = list(examples("dev", 100))
    print("Always zero", sum(r["answer"] == 0 for r in rows))
    print(
        "Most frequent training answer",
        mode,
        "correct",
        sum(r["answer"] == mode for r in rows),
    )
    print(
        "Expected uniform residue guesses",
        round(sum(1 / int(re.search(r"% (\d+)", r["code"])[1]) for r in rows), 2),
    )


def diagnostics():
    with open("constrained.jsonl") as f:
        rows = list(map(json.loads, f))
    trace = [r for r in rows if r["arm"] == "trace"]
    if len(trace) != 100:
        raise ValueError("Incomplete data")
    matches = [0] * 5
    for r in trace:
        if not grade(r)[1]:
            continue
        values = list(map(int, r["output"].splitlines()[0].split(",")))
        for i in range(5):
            matches[i] += int(values[: i + 1] == r["trace"][: i + 1])
    print("Exact prefixes after 1 to 5 steps", matches)
    for arm in ["direct", "trace"]:
        print(
            arm,
            "correct by family out of 25",
            [
                sum(grade(r)[0] for r in rows if r["arm"] == arm and r["family"] == k)
                for k in range(4)
            ],
        )


if __name__ == "__main__":
    controls()
    diagnostics()
