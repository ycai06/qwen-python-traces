"""Run locally on paired programs. Only generator-owned integer operations are executed."""

import json
import os
import random
import sys
import time
from pathlib import Path


def examples(split, count):
    rng = random.Random({"train": 17, "dev": 29, "test": 43}[split])
    for i in range(count):
        a, b = rng.sample(range(1, 18), 2)
        xs = rng.sample(range(1, 20), 5)
        m = rng.randrange(7, 23)
        kind = i % 4
        ops = {
            "train": ["a+x", "a*x+b", "a-b+x", "a^x"],
            "dev": ["a+x", "a*x+b", "a-b+x", "a^x"],
            "test": ["a*x-b", "b-x", "a+2*x", "(a+x)^b"],
        }[split]
        expr = ops[kind]
        body = f"a, b = b, ({expr}) % {m}"
        code = f"def f():\n    a, b = {a}, {b}\n    for x in {xs}:\n        {body}\n    return b"
        trace = []
        for x in xs:
            a, b = (
                b,
                (
                    [a + x, a * x + b, a - b + x, a ^ x]
                    if split != "test"
                    else [a * x - b, b - x, a + 2 * x, (a + x) ^ b]
                )[kind]
                % m,
            )
            trace.append(b)
        scope = {"__builtins__": {}}
        exec(code, scope)
        assert scope["f"]() == b
        yield dict(id=f"{split}-{i}", family=kind, code=code, trace=trace, answer=b)


def prompt(row, arm):
    instruction = (
        "Return only the integer."
        if arm == "direct"
        else "List b after each iteration separated by commas. End on a new line with just the final integer."
    )
    return "What does f() return in Python? " + instruction + "\n" + row["code"]


def worked_prompt(row, arm):
    demo = list(examples("train", 4))[row["family"]]
    values = ",".join(map(str, demo["trace"]))
    return (
        "Use the OLD a and b for the entire right side. Record b only AFTER each assignment. "
        "Exclude the starting b.\nWorked example:\n"
        + demo["code"]
        + f"\nUpdated b values: {values}\nReturn: {demo['answer']}\nNow solve this one.\n"
        + prompt(row, arm)
    )


def run(constrained=False, worked=False):
    constrained = constrained or worked
    root = Path(__file__).resolve().parents[1] / "qwen-serving-study"
    sys.path.insert(0, str(root))
    from checkpoint_bench import post, server

    with server(
        root / ".work/build/bin/llama-server",
        Path(os.environ["QWEN_GGUF"]),
        "stock-512",
        Path(
            "worked.log"
            if worked
            else "constrained.log"
            if constrained
            else "local.log"
        ),
    ) as (url, _):

        def query(text, arm=None):
            extra = {}
            if constrained and arm:
                integer = "[0-9] [0-9]?"
                trace = r' ("," " "? num){4} "\n" num' if arm == "trace" else ""
                extra["grammar"] = "root ::= num" + trace + "\nnum ::= " + integer
            return post(
                url,
                "/v1/chat/completions",
                dict(
                    **extra,
                    model="local",
                    messages=[dict(role="user", content=text)],
                    temperature=0,
                    seed=42,
                    cache_prompt=False,
                    max_tokens=64,
                    chat_template_kwargs=dict(enable_thinking=False),
                ),
            )

        query("Reply with 1.")
        rows = list(examples("dev", 100))
        random.Random(11).shuffle(rows)
        with open(
            "worked.jsonl"
            if worked
            else "constrained.jsonl"
            if constrained
            else "pilot.jsonl",
            "x",
        ) as out:
            for i, row in enumerate(rows if constrained and not worked else rows[:20]):
                for arm in ["direct", "trace"] if i % 2 == 0 else ["trace", "direct"]:
                    t = time.perf_counter()
                    result = query((worked_prompt if worked else prompt)(row, arm), arm)
                    elapsed = time.perf_counter() - t
                    choice = result["choices"][0]
                    text = choice["message"]["content"] or ""
                    print(
                        json.dumps(
                            dict(
                                **row,
                                arm=arm,
                                output=text,
                                seconds=elapsed,
                                usage=result["usage"],
                                stop=choice["finish_reason"],
                            )
                        ),
                        file=out,
                        flush=True,
                    )


if __name__ == "__main__":
    run("--constrained" in sys.argv, "--worked" in sys.argv)
