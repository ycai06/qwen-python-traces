import unittest

from timing import replay, window


def triple(index, direct, table, rows, cutoff=None):
    row = {"id": index, "trace": [1] * 5, "answer": 1}
    times = {"direct": direct, "table": table, "rows": rows}
    return [
        (
            row,
            {
                "arm": arm,
                "seconds": value,
                "usage": {"completion_tokens": 5},
                "reasoning_present": False,
                "output": "ANSWER: 1",
                "stop": "length" if arm == cutoff else "stop",
            },
        )
        for arm, value in times.items()
    ]


class TimingTests(unittest.TestCase):
    def test_paired_latency_and_aggregate_rate(self):
        records = triple(1, 1, 6, 2) + triple(2, 2, 4, 2) + triple(3, 12, 3, 2, "rows")
        report = window(records)
        self.assertEqual(report["rows"]["correct_per_minute"], 20)
        self.assertEqual(report["direct"]["correct_per_minute"], 12)
        self.assertEqual(report["rows_vs_direct"]["correct_per_minute_ratio"], 1.66667)
        self.assertEqual(report["rows_vs_direct"]["rows_faster"], 1)
        self.assertEqual(report["rows_vs_table"]["rows_faster"], 3)

    def test_nearest_rank_and_zero_baseline(self):
        records = [pair for i in range(1, 21) for pair in triple(i, i, i, i, "table")]
        report = window(records)
        self.assertEqual(report["rows"]["p95_seconds"], 19)
        self.assertEqual(report["rows"]["median_seconds"], 10.5)
        self.assertIsNone(report["rows_vs_table"]["correct_per_minute_ratio"])
        self.assertEqual(
            window(records + triple(21, 21, 21, 21))["rows"]["p95_seconds"], 20
        )

    def test_rejects_unmatched_windows(self):
        group = triple(1, 1, 1, 1)
        for records in ([], group[:-1], group + group):
            with self.assertRaises(ValueError):
                window(records)

    def test_interruption_boundary(self):
        report = replay()
        self.assertEqual(report["before_restart"]["programs"], 95)
        self.assertEqual(report["after_restart"]["programs"], 85)
        for arm in ("rows", "table", "direct"):
            self.assertEqual(
                report["all"][arm]["correct"],
                report["before_restart"][arm]["correct"]
                + report["after_restart"][arm]["correct"],
            )
