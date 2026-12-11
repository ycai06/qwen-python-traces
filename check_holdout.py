"""Check upstream integrity and exact duplicates without running any task code."""

import hashlib, json
from urllib.request import urlopen
from pilot import examples

URL = "https://raw.githubusercontent.com/facebookresearch/cruxeval/main/data/cruxeval.jsonl"
SHA = "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"


def check():
    with urlopen(URL, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Upstream dataset changed")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != 800 or len(set(r["id"] for r in rows)) != 800:
        raise ValueError("Unexpected inventory")
    code = {r["code"].strip() for r in rows}
    generated = {r["code"].strip() for r in examples("train", 1024)}
    if code & generated:
        raise ValueError("Exact training overlap")
    print(len(rows), "upstream records checked, no exact training code duplicates")


if __name__ == "__main__":
    check()
