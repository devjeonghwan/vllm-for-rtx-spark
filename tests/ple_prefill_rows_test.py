"""Run the installed vLLM metadata builder under its own kernel registrations."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import unittest


class PlePrefillRowsTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch") and find_spec("vllm"), "Requires installed Torch and vLLM")
    def test_prefill_checkpoint_rows(self):
        fixture = Path(__file__).with_name("ple_prefill_rows_cases.py")
        run = subprocess.run(
            [sys.executable, "-IB", str(fixture), "-v"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("Ran 3 tests", run.stdout)
        self.assertRegex(run.stdout, r"(?m)^OK\s*\Z")


if __name__ == "__main__":
    unittest.main()
