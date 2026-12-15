"""Tests for matched loop lengths using only generator-owned source."""

import unittest
from collections import Counter

from analyze import grade, parse_output
from lengths import length_summary, schedule_lengths
from pilot import examples
from study import payload, schedule


def reply(row, trace=None, stop="stop"):
    values = row["trace"] if trace is None else trace
    return {
        "arm": "rows",
        "output": f"TRACE: {', '.join(map(str, values))}\nANSWER: {row['answer']}",
        "seconds": 2,
        "usage": {"completion_tokens": 30},
        "stop": stop,
        "reasoning_present": False,
    }


class LengthPrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = list(schedule_lengths(48, ["rows"]))

    def test_all_labels_and_inputs(self):
        for i in range(0, len(self.jobs), 3):
            group = self.jobs[i : i + 3]
            self.assertEqual(len({r["id"].rsplit("-", 1)[0] for r, _ in group}), 1)
            self.assertEqual(len({r["family"] for r, _ in group}), 1)
            runs = {}
            for row, arm in group:
                self.assertEqual(arm, "rows")
                n = len(row["trace"])
                self.assertTrue(row["id"].endswith(f"-{n}"))
                # Capture both x and the complete pre/post state in CPython.
                code = (
                    row["code"]
                    .replace(
                        "        a, b = b,",
                        "        observe((x, a, b))\n        a, b = b,",
                    )
                    .replace("    return b", "        save(b)\n    return b")
                )
                inputs, outputs = [], []
                env = {
                    "__builtins__": {},
                    "observe": inputs.append,
                    "save": outputs.append,
                }
                exec(code, env)  # noqa: S102
                self.assertEqual(env["f"](), row["answer"])
                self.assertEqual(outputs, row["trace"])
                self.assertEqual(len(inputs), n)
                runs[n] = (inputs, outputs)
            self.assertEqual(set(runs), {3, 5, 9})
            for n in (3, 5):
                self.assertEqual(runs[n], (runs[9][0][:n], runs[9][1][:n]))

    def test_balanced_schedule_and_windows(self):
        self.assertEqual(len(self.jobs), 144)
        self.assertEqual(self.jobs, list(schedule("lengths", 48, ["rows"])))
        self.assertEqual(self.jobs[24:72], list(schedule("lengths", 16, ["rows"], 8)))
        for start in range(0, 144, 24):
            self.assertEqual(
                {row["family"] for row, _ in self.jobs[start : start + 24 : 3]},
                set(range(8)),
            )
        for pos in range(3):
            counts = Counter(
                (r["family"], len(r["trace"])) for r, _ in self.jobs[pos::3]
            )
            self.assertEqual(counts, {(f, n): 2 for f in range(8) for n in (3, 5, 9)})

    def test_unique_and_disjoint_from_pilot(self):
        legacy = {
            r["code"]
            for split, count in (("train", 1024), ("dev", 100), ("test", 200))
            for r in examples(split, count)
        }
        codes = {r["code"] for r, _ in self.jobs}
        self.assertEqual(len(codes), 144)
        self.assertEqual(len({r["id"] for r, _ in self.jobs}), 144)
        self.assertTrue(codes.isdisjoint(legacy))

    def test_reject_misaligned_or_wrong_arms(self):
        for n, offset in ((0, 0), (7, 0), (16, -8), (8, 4)):
            with self.assertRaises(ValueError):
                list(schedule_lengths(n, ["rows"], offset))
        for arms in ([], ["direct"], ["rows", "table"]):
            with self.assertRaises(ValueError):
                list(schedule_lengths(8, arms))

    def test_prompt_for_each_length(self):
        for row, arm in self.jobs[:3]:
            n = len(row["trace"])
            text = payload(row, arm, "qwen4")["messages"][0]["content"]
            self.assertIn(f"TRACE: {','.join(['n'] * n)} ", text)
            self.assertIn({3: "three", 5: "five", 9: "nine"}[n] + " rows", text)
            self.assertTrue(text.endswith(row["code"]))


class LengthScoring(unittest.TestCase):
    def setUp(self):
        self.rows = {
            len(r["trace"]): r for r, _ in list(schedule_lengths(8, ["rows"]))[:3]
        }

    def test_correct_wrong_length_and_cutoff(self):
        for n, row in self.rows.items():
            full = reply(row)
            self.assertEqual(parse_output(full, n)[1], row["trace"])
            score = grade(full, row)
            self.assertEqual(score["joint"], 1)
            self.assertEqual(score[f"prefix_{n}"], 1)
            self.assertNotIn(f"prefix_{n + 1}", score)
            for trace in (row["trace"][:-1], row["trace"] + [1]):
                score = grade(reply(row, trace), row)
                self.assertEqual(
                    (score["correct"], score["joint"], score["trace_parsed"]), (1, 0, 0)
                )
            score = grade(reply(row, stop="length"), row)
            self.assertEqual(
                (score["correct"], score["joint"], score["trace_parsed"]), (0, 0, 0)
            )

    def test_matching_wrong_prefix_is_not_accuracy(self):
        records = []
        for row in self.rows.values():
            values = row["trace"].copy()
            values[2] += 1
            records.append((row, reply(row, values)))
        report = length_summary(records)
        for n in (3, 5, 9):
            stats = report[str(n)]
            self.assertEqual(stats["prefix"], [1, 1] + [0] * (n - 2))
            self.assertEqual((stats["joint"], stats["correct"]), (0, 1))
        for key in ("3_vs_5", "3_vs_9", "5_vs_9"):
            self.assertEqual(report[key], {"same_prefix": 1, "both_parsed": 1})

    def test_unparsed_and_incomplete_triples(self):
        records = [
            (r, reply(r, stop="length" if n == 9 else "stop"))
            for n, r in self.rows.items()
        ]
        report = length_summary(records)
        self.assertEqual(report["3_vs_5"]["both_parsed"], 1)
        self.assertEqual(report["3_vs_9"]["both_parsed"], 0)
        self.assertEqual(report["5_vs_9"]["both_parsed"], 0)
        self.assertEqual(report["9"]["count"], 1)
        self.assertEqual(report["9"]["cutoffs"], 1)
        self.assertEqual(report["9"]["correct_per_minute"], 0)
        with self.assertRaises(ValueError):
            length_summary(records[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            length_summary(records + [records[0]])

    def test_prefix_divergence_after_three_steps(self):
        records = []
        for n, row in self.rows.items():
            trace = row["trace"].copy()
            if n == 9:
                trace[3] += 1
            records.append((row, reply(row, trace)))
        report = length_summary(records)
        self.assertEqual(report["3_vs_9"]["same_prefix"], 1)
        self.assertEqual(report["5_vs_9"], {"both_parsed": 1, "same_prefix": 0})
        self.assertEqual(report["9"]["prefix"], [1, 1, 1, 0, 0, 0, 0, 0, 0])
