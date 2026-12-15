"""Exercise serve_cpu.sh with a fake executable. No weights or server needed."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).with_name("serve_cpu.sh").resolve()


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux CPU launcher")
class CpuServerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="test qwen ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.server = self.root / "fake llama server"
        self.server.write_text("""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
Path('started').touch()
print(json.dumps({
    'args': sys.argv[1:],
    'gpu': os.getenv('CUDA_VISIBLE_DEVICES'),
    'inherited': [k for k in os.environ if k.startswith('LLAMA_ARG_')],
}))
""")
        self.server.chmod(0o700)
        self.model = self.root / "test $model's first shard.gguf"
        self.model.write_bytes(b"GGUF")
        self.env = {
            "PATH": os.pathsep.join(
                (str(self.root), str(Path(sys.executable).parent), os.defpath)
            ),
            "LLAMA_SERVER": str(self.server),
            "QWEN_GGUF": str(self.model),
            "CUDA_VISIBLE_DEVICES": "1",
            "LLAMA_ARG_HOST": "0.0.0.0",
            "LLAMA_ARG_PORT": "7777",
        }
        self.flags = shlex.split(
            "--host 127.0.0.1 --port 18347 --jinja --reasoning-format deepseek "
            "--ctx-size 4096 --fit off --n-gpu-layers 0 --parallel 1 "
            "--threads 8 --threads-batch 8 --alias qwen4"
        )

    def launch(self, *args):
        return subprocess.run(
            [str(LAUNCHER), *args],
            cwd=self.root,
            env=self.env,
            timeout=5,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_fixed_server_flags(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["args"], ["--model", str(self.model), *self.flags])
        self.assertEqual(data["gpu"], "")
        self.assertEqual(data["inherited"], [])

    def test_dry_run_does_not_execute(self):
        result = self.launch("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            shlex.split(result.stdout),
            [
                "CUDA_VISIBLE_DEVICES=",
                "nice",
                "-n",
                "12",
                "--",
                str(self.server),
                "--model",
                str(self.model),
                *self.flags,
            ],
        )
        self.assertFalse((self.root / "started").exists())

    def test_default_path_lookup(self):
        self.server.rename(self.root / "llama-server")
        del self.env["LLAMA_SERVER"]
        del self.env["LLAMA_ARG_HOST"]
        del self.env["LLAMA_ARG_PORT"]
        result = self.launch("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.root / "llama-server"), shlex.split(result.stdout))

    def test_invalid_inputs_never_launch(self):
        empty = self.root / "empty.gguf"
        empty.touch()
        for key, value in (
            ("QWEN_GGUF", ""),
            ("QWEN_GGUF", str(empty)),
            ("QWEN_GGUF", str(self.root)),
            ("QWEN_GGUF", str(self.root / "missing.gguf")),
            ("LLAMA_SERVER", str(self.model)),
            ("LLAMA_SERVER", str(self.root / "missing")),
            ("LLAMA_SERVER", "does-not-exist-on-path-llama"),
        ):
            with self.subTest(key=key, value=value):
                original = self.env[key]
                self.env[key] = value
                result = self.launch("--dry-run")
                self.env[key] = original
                self.assertEqual(result.returncode, 2)
                self.assertIn(key, result.stderr)
        for args in (("--host", "0.0.0.0"), ("--port=9000",), ("",)):
            self.assertEqual(self.launch(*args).returncode, 2)
        self.assertFalse((self.root / "started").exists())
