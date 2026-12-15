import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from inspect_errors import DATASETS, describe, load, main, matches
from pilot import examples
from study import schedule


class Browser(unittest.TestCase):
    def invoke(self, *args):
        stream = io.StringIO()
        with redirect_stdout(stream):
            main(args)
        return stream.getvalue()

    def test_exact_pair_and_propagation(self):
        data = json.loads(
            self.invoke("--arms", "rows", "table", "--id", "dev-17", "--json")
        )
        self.assertEqual(data["matched"], 1)
        replies = data["programs"][0]["arms"]
        self.assertEqual(list(replies), ["rows", "table"])
        self.assertFalse(replies["rows"]["correct"])
        self.assertTrue(replies["table"]["correct"])
        self.assertEqual(replies["table"]["first_bad_step"], 1)
        last = replies["rows"]["steps"][-1]
        self.assertEqual(
            (last["kind"], last["expected"], last["gold"]), ("propagated", 10, 2)
        )
        self.assertNotIn("output", replies["table"])

    def test_filters_require_same_arm(self):
        pair = load("dev", ["compact", "rows"])["dev-16"]
        self.assertTrue(matches(pair, "answer", 3))
        self.assertTrue(matches(pair, "split"))
        self.assertFalse(matches(pair, "lucky", 3))
        self.assertFalse(matches(pair, "trace", 1))

    def test_show_program_and_success(self):
        text = self.invoke("--id", "dev-16", "--arms", "rows")
        self.assertIn("def f():", text)
        self.assertIn("transition", text)
        self.assertIn("correct", text)
        self.assertNotIn("first mismatch", text)

    def test_malformed_trace(self):
        data = json.loads(
            self.invoke(
                "--arms", "rows", "--kind", "format", "--raw", "--json", "--limit", "1"
            )
        )
        self.assertEqual(data["matched"], 2)
        self.assertEqual(len(data["programs"]), 1)
        reply = data["programs"][0]["arms"]["rows"]
        self.assertIsNone(reply["first_bad_step"])
        self.assertIsNone(reply["answer"])
        self.assertTrue(reply["output"].endswith("```"))

    def test_last_step_on_long_loop(self):
        row = next(
            row for row, _ in schedule("lengths", 8, ["rows"]) if len(row["trace"]) == 9
        )
        values = row["trace"].copy()
        values[-1] += 1
        record = {
            "output": f"TRACE: {','.join(map(str, values))}\nANSWER: {row['answer']}",
            "stop": "stop",
            "arm": "rows",
            "reasoning_present": False,
            "usage": {"completion_tokens": 350},
            "seconds": 1,
        }
        details = describe(row, record)
        self.assertEqual(details["first_bad_step"], 9)
        self.assertTrue(matches({"arms": {"rows": details}}, "lucky", 9))

    def test_cutoff_is_not_a_step_failure(self):
        row = next(examples("dev", 1))
        record = {
            "output": "TRACE: 1,2,3,4,5\nANSWER: 5",
            "stop": "length",
            "arm": "rows",
            "reasoning_present": False,
            "usage": {"completion_tokens": 1024},
            "seconds": 10,
        }
        case = {"arms": {"rows": describe(row, record)}}
        self.assertTrue(matches(case, "format"))
        self.assertFalse(matches(case, "trace"))

    def test_presets(self):
        matches_list = json.loads(
            self.invoke(
                "--dataset", "transfer", "--kind", "split", "--limit", "0", "--json"
            )
        )
        self.assertEqual(len(matches_list["programs"]), 9)
        (source,) = DATASETS["holdout"]
        jobs = list(schedule(source.split, source.count, source.arms, source.offset))
        self.assertEqual(len(jobs), 540)
        self.assertTrue(
            {r["id"] for r, _ in jobs}.isdisjoint(load("transfer", ["direct"]))
        )

    def test_validate_last_record_even_for_first_id(self):
        source = next(s for s in DATASETS["dev"] if "rows" in s.arms)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.jsonl"
            lines = source.path.read_text().splitlines()
            lines[-1] = json.dumps({**json.loads(lines[-1]), "request": "changed"})
            path.write_text("\n".join(lines) + "\n")
            with (
                patch.object(source, "path", path),
                redirect_stderr(io.StringIO()) as errors,
            ):
                with self.assertRaises(SystemExit):
                    self.invoke("--arms", "rows", "--id", "dev-16")
                self.assertIn("Unexpected request", errors.getvalue())

    def test_missing_data_and_invalid_arms(self):
        (source,) = DATASETS["holdout"]
        with (
            patch.object(source, "path", Path("absent/study.jsonl")),
            self.assertRaisesRegex(ValueError, "Missing holdout responses"),
        ):
            load("holdout", ["rows"])
        for arms in (["rows", "rows"], ["single"], ["unknown"]):
            with self.assertRaises(ValueError):
                load("dev", arms)
