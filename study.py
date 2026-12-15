"""Run counterbalanced, resumable llama.cpp experiments on generated programs."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen

from pilot import examples

DEFAULT_ARMS = ("single", "direct", "table")
LIMITS = {
    "single": 384,
    "direct": 1024,
    "table": 1024,
    "compact": 1024,
    "state": 1024,
    "equation": 1024,
    "rows": 1024,
}


def schedule(split, count, arms, offset=0):
    if split == "lengths":
        from lengths import schedule_lengths

        yield from schedule_lengths(count, arms, offset)
        return
    # Shuffle within families, then take equal numbers from each family.
    rng = random.Random(2026)
    pools = [[] for _ in range(4)]
    for row in examples(split, {"dev": 100, "test": 200}[split]):
        pools[row["family"]].append(row)
    for pool in pools:
        rng.shuffle(pool)
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("Choose distinct arms")
    if offset < 0 or offset % 4:
        raise ValueError("Offset must be a nonnegative multiple of four")
    if count % 4 or not 0 < count <= 4 * len(pools[0]) - offset:
        raise ValueError("Choose a positive multiple of four within the split")
    for block in range((offset + count) // 4):
        order = list(range(4))
        rng.shuffle(order)
        if block < offset // 4:
            continue
        for family in order:
            rotation = (block + family) % len(arms)
            for arm in arms[rotation:] + arms[:rotation]:
                yield pools[family][block], arm


def payload(row, arm, model):
    code = row["code"]
    if arm == "single":
        code = code.replace("    return b", "        return b")
    instruction = {
        "single": "Compute the single update. Show the arithmetic briefly.",
        "direct": "Solve briefly in your preferred way.",
        "state": (
            "Track both variables after each simultaneous update. "
            "Write only five lines of the form x: (new_a,new_b) with numbers. "
            "Then write TRACE: n,n,n,n,n with the five successive new b values."
        ),
        "equation": (
            "Use one short line per x. Show both updated variables and the arithmetic "
            "using the OLD values, like x=4: (a,b)=(3,(7+4)%9)=(3,2). "
            "Adapt the expression to this function. No prose. "
            "Then write TRACE: n,n,n,n,n with the five successive new b values."
        ),
        "compact": (
            "Output only five short calculation lines, one per x, using this format: "
            "x: (substituted expression)%m=new_b. No prose. "
            "Then write TRACE: n,n,n,n,n on its own line with the five new b values."
        ),
        "rows": (
            "Write a plain text table. Each row must use the previous row's old b "
            "and new b as its old a and old b. Header: x | old a | old b | calculation | new b. "
            "Show substituted arithmetic including Python modulo. ^ is bitwise XOR. "
            "Only the header and five rows, no commentary. "
            "Then write TRACE: n,n,n,n,n with the five successive new b values."
        ),
        "table": (
            "Use a compact table with one row per iteration: x | old a | old b | "
            "arithmetic before modulo | new b. Use Python remainders. "
            "After the table write TRACE: n,n,n,n,n on its own line, replacing "
            "each n with the corresponding new b in order."
        ),
    }[arm]
    if arm == "rows":
        from lengths import LENGTHS

        n = code.split("for x in [", 1)[1].split("]", 1)[0].count(",") + 1
        instruction = instruction.replace("five", LENGTHS[n]).replace(
            "n,n,n,n,n", ",".join(["n"] * n)
        )
    text = (
        "What does f() return in Python? "
        + instruction
        + " End with a line of the form ANSWER: n replacing n with the final integer. "
        "Use plain text without Markdown.\n" + code
    )
    return {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "max_tokens": LIMITS[arm],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def fingerprint(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def validate(record, row, arm, model, run):
    body = payload(row, arm, model)
    expected = {"id": row["id"], "arm": arm, "request": fingerprint(body), "run": run}
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected request for {row['id']} {arm}")
    if record["stop"] not in ("stop", "length") or not isinstance(
        record["output"], str
    ):
        raise ValueError("Invalid response")
    if type(record["reasoning_present"]) is not bool:
        raise ValueError("Missing reasoning flag")
    seconds = record["seconds"]
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid duration")
    usage = record["usage"]
    p, c, t = (usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if (
        any(type(n) is not int or n < 0 for n in (p, c, t))
        or p == 0
        or p + c != t
        or c > LIMITS[arm]
    ):
        raise ValueError("Invalid usage")


def generate(url, body):
    req = Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urlopen(req, timeout=300) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - start
    choice = result["choices"][0]
    message = choice["message"]
    return {
        "output": message["content"] or "",
        "stop": choice["finish_reason"],
        "reasoning_present": bool(message.get("reasoning_content")),
        "seconds": elapsed,
        "usage": result["usage"],
    }


def run(args):
    # Keep offline replay importable on platforms without POSIX file locks.
    import fcntl

    jobs = list(schedule(args.split, args.count, args.arms, getattr(args, "offset", 0)))
    # Lock the output itself before reading the prefix. Closing this descriptor,
    # including on process exit, releases the lock without a stale lock file.
    with args.path.open("a+", encoding="utf-8", newline="\n") as out:
        try:
            fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BlockingIOError(f"Another writer holds {args.path}") from exc
        _resume(args, jobs, out)


def _resume(args, jobs, out):
    out.seek(0)
    # Literal Unicode line separators are valid inside JSON strings. Only
    # the terminating LF marks a complete record in this append-only file.
    saved = out.readlines()
    if saved and not saved[-1].endswith("\n"):
        raise ValueError("Unterminated final record. Inspect before resuming.")
    if len(saved) > len(jobs):
        raise ValueError("Existing run is longer than requested")
    for i, (row, arm) in enumerate(jobs):
        body = payload(row, arm, args.model)
        meta = {
            "id": row["id"],
            "arm": arm,
            "request": fingerprint(body),
            "run": args.run,
        }
        if i < len(saved):
            old = json.loads(saved[i])
            validate(old, row, arm, args.model, args.run)
            continue
        record = dict(**meta, **generate(args.url, body))
        validate(record, row, arm, args.model, args.run)
        out.write(json.dumps(record) + "\n")
        out.flush()
        os.fsync(out.fileno())


def parse_args(description, *, example=False):
    parser = argparse.ArgumentParser(description=description)
    if example:
        parser.add_argument("--example", help="Inspect one program by ID")
    parser.add_argument("path", type=Path)
    parser.add_argument("--run", required=True, help="Checkpoint/build identifier")
    parser.add_argument("--url", default="http://127.0.0.1:18347")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--split", choices=["dev", "test", "lengths"], default="dev")
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip this many scheduled programs before taking --count",
    )
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--arms", nargs="+", choices=LIMITS, default=list(DEFAULT_ARMS))
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms):
        parser.error("Duplicate arms")
    return args


if __name__ == "__main__":
    run(parse_args(__doc__))
