"""Exercise file locking and abrupt interruption without a model server."""

import json
import multiprocessing
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from analyze import analyze, validated_records
from replay import responses
from study import run
from test_study import response


def _writer(args, ready):
    """Pause inside the second request while the first row is on disk."""

    def pause_on_second(*_):
        if generate.call_count == 2:
            ready.set()
            # The parent terminates this process. Bound the wait if it crashes.
            time.sleep(30)
        return response()

    with patch("study.generate", side_effect=pause_on_second) as generate:
        run(args)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux advisory lock semantics")
class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = SimpleNamespace(
            path=Path(tmp.name) / "run.jsonl",
            split="dev",
            count=4,
            arms=["direct"],
            url="",
            model="qwen4",
            run="demo",
        )

    @patch("study.generate", return_value=response())
    def test_competing_writers_and_abrupt_exit(self, generate):
        ctx = multiprocessing.get_context("spawn")
        ready = ctx.Event()
        writer = ctx.Process(target=_writer, args=(self.args, ready))
        writer.start()
        try:
            self.assertTrue(ready.wait(10), "writer did not reach second request")
            path = self.args.path
            prefix = path.read_bytes()
            self.assertEqual(prefix.count(b"\n"), 1)
            alias = path.with_suffix(".alias")
            alias.hardlink_to(path)
            for candidate in (path, alias):
                with (
                    self.subTest(path=candidate),
                    self.assertRaisesRegex(BlockingIOError, "Another writer"),
                ):
                    run(SimpleNamespace(**{**vars(self.args), "path": candidate}))
            generate.assert_not_called()
            self.assertEqual(path.read_bytes(), prefix)
        finally:
            writer.terminate()
            writer.join(10)
            self.assertFalse(writer.is_alive())

        run(self.args)
        self.assertEqual(generate.call_count, 3)
        self.assertTrue(path.read_bytes().startswith(prefix))
        self.assertEqual(analyze(self.args)["direct"]["count"], 4)

    @patch("study.generate", return_value=response())
    def test_lock_precedes_validation_and_preserves_partial_line(self, generate):
        import fcntl

        path = self.args.path
        partial = b'{"id":"dev-'
        path.write_bytes(partial)
        with path.open("a", encoding="utf-8") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                run(self.args)
            # Locking a different run must still work.
            other = path.with_name("other.jsonl")
            run(SimpleNamespace(**{**vars(self.args), "path": other}))
            self.assertEqual(generate.call_count, 4)
        with self.assertRaisesRegex(ValueError, "Unterminated"):
            run(self.args)
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(path.read_bytes(), partial)

    @patch("study.generate", return_value=response())
    def test_unicode_separators_inside_a_record(self, generate):
        path = self.args.path
        run(self.args)
        first = json.loads(path.read_bytes().split(b"\n", 1)[0])
        first["output"] = "計算\u0085β\u2028値\u2029結果\nANSWER: 0"
        prefix = json.dumps(first, ensure_ascii=False).encode("utf-8") + b"\r\n"
        path.write_bytes(prefix)
        generate.reset_mock()
        run(self.args)
        self.assertEqual(generate.call_count, 3)
        self.assertTrue(path.read_bytes().startswith(prefix))
        records = list(validated_records(self.args))
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0][1], first)
        self.assertEqual(responses(path)[first["request"]], (first["output"], "stop"))

    @patch("study.generate", return_value=response())
    def test_complete_json_without_lf_still_requires_inspection(self, generate):
        path = self.args.path
        run(self.args)
        partial = path.read_bytes().rstrip(b"\n")
        path.write_bytes(partial)
        generate.reset_mock()
        with self.assertRaisesRegex(ValueError, "Unterminated"):
            run(self.args)
        generate.assert_not_called()
        self.assertEqual(path.read_bytes(), partial)
