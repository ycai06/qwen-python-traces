"""Independent checks for the paired inference in PROTOCOL.md."""

import random
import unittest
from itertools import product

from analyze import paired
from intervals import compare


class ExactTest(unittest.TestCase):
    def test_two_sided_sign_flips_with_tied_programs(self):
        # Exhaust the null assignments of discordant pairs for small tables.
        for n in range(9):
            null = [abs(sum(signs)) for signs in product((-1, 1), repeat=n)]
            for wins in range(n + 1):
                outcomes = [(0, 1)] * wins + [(1, 0)] * (n - wins) + [(0, 0), (1, 1)]
                left = {i: {"correct": a} for i, (a, _) in enumerate(outcomes)}
                right = {i: {"correct": b} for i, (_, b) in enumerate(outcomes)}
                result = paired(left, right, "rows", "table")
                difference = 2 * wins - n
                expected = sum(x >= abs(difference) for x in null) / len(null)
                with self.subTest(n=n, wins=wins):
                    self.assertEqual(result["exact_mcnemar_p"], expected)
                    self.assertEqual(result["rows_only"], wins)
                    self.assertEqual(result["table_only"], n - wins)
                    self.assertEqual(
                        result["delta_pp"], round(100 * difference / (n + 2), 3)
                    )


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        # Unequal strata with one guaranteed baseline success. Deliberately
        # store the two arms in opposite orders to test pairing by ID.
        self.families = {0: 0, 1: 0, 2: 1, 3: 1, 4: 1}
        self.groups = {
            "direct": {
                i: {"correct": int(i != 2), "tokens": 10 + i, "seconds": 1 + i}
                for i in self.families
            },
            "rows": {
                i: {"correct": int(i >= 1), "tokens": 20 - i, "seconds": 10 - i}
                for i in reversed(self.families)
            },
        }

    def test_protocol_draws_and_percentiles(self):
        report = compare(self.groups, self.families, "direct")
        self.assertNotIn("joint_delta_pp", report)
        self.assertEqual(report["accuracy_delta_pp"]["estimate"], 0)
        self.assertEqual(report["token_ratio"]["estimate"], 1.5)
        self.assertEqual(report["correct_per_minute_ratio"]["estimate"], 0.375)

        # Compute the same statistics directly from sampled ID multiplicities,
        # without calling measures, choices or statistics.quantiles.
        rng = random.Random(2026)
        accuracy, tokens, throughput = [], [], []
        for _ in range(10_000):
            ids = [int(2 * rng.random()) for _ in range(2)]
            ids.extend(2 + int(3 * rng.random()) for _ in range(3))
            delta = ids.count(2) - ids.count(0)
            total = sum(ids)
            accuracy.append(20 * delta)
            tokens.append((100 - total) / (50 + total))
            base_rate = (5 - ids.count(2)) / (5 + total)
            rows_rate = (5 - ids.count(0)) / (50 - total)
            throughput.append(rows_rate / base_rate)
        for metric, samples in (
            ("accuracy_delta_pp", accuracy),
            ("token_ratio", tokens),
            ("correct_per_minute_ratio", throughput),
        ):
            samples.sort()
            # The two inclusive percentiles fall at indices 249.975 and 9749.025.
            low = (samples[249] + 39 * samples[250]) / 40
            high = (39 * samples[9749] + samples[9750]) / 40
            self.assertEqual(report[metric]["ci95"], [round(low, 5), round(high, 5)])

    def test_undefined_bootstrap_ratio_preserves_point_estimate(self):
        for i, record in self.groups["direct"].items():
            record["correct"] = int(i == 0)
        report = compare(self.groups, self.families, "direct", draws=100)
        rate = report["correct_per_minute_ratio"]
        self.assertEqual(rate["estimate"], 1.5)
        self.assertIsNone(rate["ci95"])
        self.assertIsNotNone(report["accuracy_delta_pp"]["ci95"])

    def test_rejects_invalid_comparisons(self):
        for families in ({}, {**self.families, 99: 0}):
            with self.assertRaises(ValueError):
                compare(self.groups, families, "direct")
        with self.assertRaises(ValueError):
            compare(self.groups, self.families, "rows")
        with self.assertRaises(ValueError):
            compare(self.groups, self.families, "direct", draws=1)
