import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from analyze import analyze, grade, paired
from study import DEFAULT_ARMS, payload, run, schedule


def response(output="ANSWER: 0"):
    return {
        "output": output,
        "stop": "stop",
        "reasoning_present": False,
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        "seconds": 2.0,
    }


class Study(unittest.TestCase):
    def test_balanced_and_nested(self):
        arms = list(DEFAULT_ARMS)
        for split, n in (("dev", 100), ("test", 200)):
            jobs = list(schedule(split, n, arms))
            self.assertEqual(jobs[:12], list(schedule(split, 4, arms)))
            self.assertEqual(len({(r["id"], a) for r, a in jobs}), 3 * n)
            for start in range(0, len(jobs), 12):
                block = jobs[start : start + 12]
                self.assertEqual({r["family"] for r, a in block}, set(range(4)))
            for f in range(4):
                first = [a for r, a in jobs[::3] if r["family"] == f]
                counts = [first.count(a) for a in arms]
                self.assertLessEqual(max(counts) - min(counts), 1)

    def test_single_return(self):
        for row, arm in list(schedule("dev", 100, ["single"])) + list(
            schedule("test", 200, ["single"])
        ):
            # Only generator-owned source in this test.
            text = payload(row, arm, "qwen4")["messages"][0]["content"]
            namespace = {"__builtins__": {}}
            exec(text.split("\n", 1)[1], namespace)  # noqa: S102
            self.assertEqual(namespace["f"](), row["trace"][0])

    def test_trace_and_format(self):
        row = {"answer": 5, "trace": [1, 2, 3, 4, 5]}
        record = {**response("TRACE: 1, 2,3,4,5\nANSWER: 5"), "arm": "table"}
        self.assertEqual(grade(record, row)["joint"], 1)
        self.assertEqual(grade(record, row)["trace_adjacent"], 1)
        record["output"] = "TRACE: 1,2,3,4,5\n  \nANSWER: 5"
        self.assertEqual(grade(record, row)["joint"], 1)
        self.assertEqual(grade(record, row)["trace_adjacent"], 0)
        record["output"] = "TRACE: 1,2,0,4,5\nANSWER: 5"
        scores = grade(record, row)
        self.assertEqual([scores[f"prefix_{i}"] for i in range(1, 6)], [1, 1, 0, 0, 0])
        self.assertEqual((scores["joint"], scores["correct"]), (0, 1))
        for output in ("ANSWER: 5\nmore", "5", "ANSWER: 5.0", "ANSWER: -5", ""):
            record["output"] = output
            self.assertEqual(grade(record, row)["parsed"], 0)
        record.update(output="ANSWER: 5", stop="length")
        self.assertEqual(grade(record, row)["correct"], 0)

    def test_exact(self):
        left = {i: {"correct": 0} for i in range(6)}
        right = {i: {"correct": 1} for i in range(6)}
        self.assertEqual(paired(left, right)["exact_mcnemar_p"], 0.03125)
        self.assertEqual(paired(left, left)["exact_mcnemar_p"], 1)

    @patch("study.generate")
    def test_interruption(self, generate):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                path=Path(tmp) / "run.jsonl",
                split="dev",
                count=4,
                arms=list(DEFAULT_ARMS),
                url="",
                model="qwen4",
                run="demo",
            )
            generate.side_effect = [response(), TimeoutError()]
            with self.assertRaises(TimeoutError):
                run(args)
            with self.assertRaises(ValueError):
                analyze(args)
            generate.side_effect = None
            generate.return_value = response()
            run(args)
            run(args)
            self.assertEqual(generate.call_count, 13)
            self.assertEqual(analyze(args)["direct"]["seconds"], 8)
            lines = args.path.read_text().splitlines()
            original = json.loads(lines[0])
            for changes in (
                {"seconds": float("nan")},
                {"run": "other"},
                {"request": "wrong"},
                {"stop": "error"},
                {"id": "dev-999"},
                {"arm": "compact"},
                {
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                    }
                },
                {
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 385,
                        "total_tokens": 387,
                    }
                },
            ):
                lines[0] = json.dumps({**original, **changes})
                args.path.write_text("\n".join(lines) + "\n")
                with self.assertRaises(ValueError):
                    run(args)
                with self.assertRaises(ValueError):
                    analyze(args)

    def test_invalid_count(self):
        for n in (0, -4, 3, 104):
            with self.assertRaises(ValueError):
                list(schedule("dev", n, DEFAULT_ARMS))

    def test_no_label_leakage(self):
        for arm in (*DEFAULT_ARMS, "compact"):
            row, _ = next(schedule("dev", 4, [arm]))
            body = payload(row, arm, "qwen4")
            self.assertEqual(body, payload({"code": row["code"]}, arm, "qwen4"))

    def test_separate_answer_and_trace(self):
        row = {"trace": [2, 4, 6, 8, 10], "answer": 10}
        r = {**response("TRACE: 2,4,6,8,10\nANSWER: 2"), "arm": "compact"}
        result = grade(r, row)
        self.assertEqual(
            (result["prefix_5"], result["joint"], result["correct"]), (1, 0, 0)
        )
        r["arm"] = "single"
        self.assertEqual(grade(r, row)["correct"], 1)

    def test_unmatched_ids(self):
        with self.assertRaises(ValueError):
            paired({"x": {"correct": 1}}, {"y": {"correct": 1}})
