"""Check the scheduler's opt-in joint prefill of independent short prompts."""

from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest


prefill_short_burst = runpy.run_path(str(Path(__file__).resolve().parents[1] /
    "src/recipes/qwen3_8_flash_next/short_prefix.py"))["prefill_short_burst"]


def request(key, size=32):
    return SimpleNamespace(prompt_token_ids=[key] * size, num_prompt_tokens=size,
                           num_computed_tokens=0, num_output_tokens=0)


class ShortPrefixTests(unittest.TestCase):
    def setUp(self):
        self.scheduler = SimpleNamespace(connector=None, mamba_partial_cache_hit=True, hash_block_size=16,
            kv_cache_manager=SimpleNamespace(enable_caching=True), running=[], waiting=[request(i) for i in range(8)])
        self.current = self.scheduler.waiting[0]

    def test_requires_diverse_short_inputs_and_eight_arrivals(self):
        self.assertTrue(prefill_short_burst(self.scheduler, self.current))
        self.scheduler.waiting.pop()
        self.assertFalse(prefill_short_burst(self.scheduler, self.current))
        self.scheduler.running.append(request(99))
        self.assertTrue(prefill_short_burst(self.scheduler, self.current))
        self.scheduler.waiting[:] = [request(i % 2) for i in range(7)]
        self.assertFalse(prefill_short_burst(self.scheduler, self.current))

    def test_preserves_resume_decode_and_connector_lookups(self):
        for field in ("num_computed_tokens", "num_output_tokens"):
            with self.subTest(field=field):
                setattr(self.current, field, 1)
                self.assertFalse(prefill_short_burst(self.scheduler, self.current))
                setattr(self.current, field, 0)
        for size in (0, 15, 64, 4096):
            self.assertFalse(prefill_short_burst(self.scheduler, request(10, size)))
        self.scheduler.connector = object()
        self.assertFalse(prefill_short_burst(self.scheduler, self.current))


if __name__ == "__main__":
    unittest.main()
