"""Exercise explicit Humming availability and small-row scale layout without CUDA."""
from importlib.util import find_spec
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "scripts/load_source_package.py"))["load"]()


@unittest.skipUnless(find_spec("torch"), "PyTorch tensors required")
class HummingProjectionTests(unittest.TestCase):
    def test_missing_pack_rejects_the_selected_backend_before_weight_preparation(self):
        import torch
        from _rtx_spark.recipes.qwen3_8_flash_next import humming_attention as kernel

        props = SimpleNamespace(major=12, minor=1, multi_processor_count=48)
        with patch.object(kernel, "_ASSETS", ROOT / "tests" / "missing-humming-assets"), \
                patch.object(kernel.sys, "platform", "win32"), \
                patch.object(kernel.platform, "machine", return_value="ARM64"), \
                patch.object(torch.cuda, "get_device_properties", return_value=props), \
                patch.object(torch.ops, "load_library") as load:
            kernel._operators.cache_clear()
            try:
                with self.assertRaisesRegex(RuntimeError, "selected Humming projection backend"):
                    kernel._operators(torch.device("cuda:0"))
                load.assert_not_called()
            finally:
                kernel._operators.cache_clear()

    def test_group_scales_preserve_bytes_and_n64_lane_order(self):
        import torch
        from _rtx_spark.recipes.qwen3_8_flash_next import humming_attention as kernel

        data = torch.arange(256 * 64, dtype=torch.int32).view(128, 128).to(torch.uint8)
        lanes = [r + k * 8 for r in range(8) for k in range(8)]
        transposed = data.t().contiguous()
        expected = transposed.view(-1, 64)[:, lanes].contiguous().view(128, 128)
        for dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn):
            actual = kernel.group_scales(data.view(dtype))
            self.assertEqual(actual.dtype, dtype)
            self.assertTrue(torch.equal(expected, actual.view(torch.uint8)))
