import unittest
from collections import Counter

from analyze import grade
from intervals import compare
from pilot import examples
from study import payload, schedule
from transitions import audit, diagnostics


class ScheduleTests(unittest.TestCase):
    def test_unseen(self):
        arms = ["direct", "table", "rows"]
        all_jobs = list(schedule("test", 200, arms))
        unseen = list(schedule("test", 180, arms, 20))
        self.assertEqual(unseen, all_jobs[60:])
        old = {r["id"] for r, _ in schedule("test", 20, ["direct", "compact"])}
        self.assertTrue(old.isdisjoint({r["id"] for r, _ in unseen}))
        for family in range(4):
            for pos in range(3):
                self.assertEqual(
                    Counter(arm for r, arm in unseen[pos::3] if r["family"] == family),
                    Counter({arm: 15 for arm in arms}),
                )

    def test_bad_windows(self):
        for offset in (-4, 1, 24):
            with self.assertRaises(ValueError):
                list(schedule("test", 180, ["direct"], offset))
        for arms in ([], ["rows", "rows"]):
            with self.assertRaises(ValueError):
                list(schedule("test", 180, arms))

    def test_no_labels(self):
        row = next(examples("test", 1))
        for arm in ("rows", "state", "equation"):
            self.assertEqual(
                payload(row, arm, "qwen4"), payload({"code": row["code"]}, arm, "qwen4")
            )


class TransitionTests(unittest.TestCase):
    def test_reference(self):
        for split, n in (("train", 1024), ("dev", 100), ("test", 200)):
            for row in examples(split, n):
                steps = audit(row, row["trace"])
                self.assertEqual([v["kind"] for v in steps], ["consistent"] * 5)
                for i in range(5):
                    values = row["trace"].copy()
                    values[i] += 1
                    self.assertEqual(audit(row, values)[i]["kind"], "violation")

    def test_propagation(self):
        row = list(examples("dev", 17))[16]
        # For a+x, changing b at step 1 affects the implied a at step 3.
        steps = audit(row, [1, 2, 4, 0, 1])
        self.assertEqual(
            [s["kind"] for s in steps],
            ["violation", "consistent", "propagated", "consistent", "rejoined"],
        )
        with self.assertRaises(ValueError):
            audit({**row, "code": row["code"].replace("a+x", "unknown")}, row["trace"])

    def test_missing_and_cutoffs(self):
        row = list(examples("dev", 17))[16]
        record = {
            "arm": "rows",
            "output": "TRACE: 0,2,3,0,1\nANSWER: 1",
            "seconds": 1,
            "usage": {"completion_tokens": 50},
            "stop": "stop",
            "reasoning_present": False,
        }
        self.assertEqual(grade(record, row)["joint"], 1)
        record["stop"] = "length"
        self.assertEqual(grade(record, row)["correct"], 0)
        self.assertEqual(diagnostics([(row, record)])["rows"]["missing"], 1)


class Intervals(unittest.TestCase):
    def test_paired_resampling(self):
        left = {
            k: {"correct": 1, "joint": 1, "seconds": k + 1, "tokens": 20}
            for k in range(8)
        }
        right = {
            k: {**v, "seconds": v["seconds"] / 2, "tokens": 10, "joint": k % 2}
            for k, v in left.items()
        }
        families = {k: k % 2 for k in left}
        report = compare({"table": left, "rows": right}, families, "table", draws=100)
        self.assertEqual(report["accuracy_delta_pp"]["ci95"], [0, 0])
        self.assertEqual(report["joint_delta_pp"]["ci95"], [-50, -50])
        self.assertEqual(report["token_ratio"]["ci95"], [0.5, 0.5])
        self.assertEqual(report["correct_per_minute_ratio"]["ci95"], [2, 2])
        for item in left.values():
            item["correct"] = 0
        self.assertIsNone(
            compare({"table": left, "rows": right}, families, "table", draws=10)[
                "correct_per_minute_ratio"
            ]["ci95"]
        )
