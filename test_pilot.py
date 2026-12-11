import unittest

from pilot import examples
from score import grade


class Checks(unittest.TestCase):
    def test_split(self):
        rows = [
            r
            for split, n in [("train", 1024), ("dev", 100), ("test", 200)]
            for r in examples(split, n)
        ]
        self.assertEqual(len(set(r["code"] for r in rows)), 1324)
        for row in rows:
            self.assertEqual(row["trace"][-1], row["answer"])

    def test_lucky_answer(self):
        r = dict(
            arm="trace",
            answer=5,
            trace=[1, 2, 3, 4, 5],
            output="9,2,3,4,5\n5",
            stop="stop",
        )
        self.assertEqual(grade(r), (True, True, False))
        r["stop"] = "length"
        self.assertEqual(grade(r), (False, False, False))
