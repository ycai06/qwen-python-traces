import json
from pathlib import Path

from pilot import examples, prompt


def prepare():
    seen = set()
    Path("data").mkdir(exist_ok=True)
    for split, count in [("train", 1024), ("dev", 100), ("test", 200)]:
        rows = list(examples(split, count))
        for r in rows:
            if r["code"] in seen:
                raise ValueError("duplicate")
            seen.add(r["code"])

        def save(name, items):
            Path("data/" + name + ".jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in items)
            )

        save(split, rows)
        if split == "train":
            for arm in ["direct", "trace"]:
                save(
                    arm,
                    [
                        dict(
                            id=r["id"],
                            messages=[
                                dict(role="user", content=prompt(r, arm)),
                                dict(
                                    role="assistant",
                                    content=(
                                        ",".join(map(str, r["trace"])) + "\n"
                                        if arm == "trace"
                                        else ""
                                    )
                                    + str(r["answer"]),
                                ),
                            ],
                        )
                        for r in rows
                    ],
                )


if __name__ == "__main__":
    prepare()
