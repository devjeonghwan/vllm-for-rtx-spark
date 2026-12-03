"""Keep heavyweight numerical tests out of the parent's provider-import checks."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class LosslessHeadTests(unittest.TestCase):
    def test_codec_and_runtime_routing(self):
        root = Path(__file__).resolve().parent
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-m", "unittest", "discover",
             "-s", str(root), "-p", "lossless_head_*_cases.py"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stdout)
