"""Check the small routed-MoE dispatch contracts without a CUDA context."""
import importlib.util
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def tensor(shape, dtype):
    return SimpleNamespace(shape=shape, ndim=len(shape), dtype=dtype, device="meta",
                           is_contiguous=lambda: True)


def load_source():
    path = Path(__file__).resolve().parents[1] / "src/kernels/csf/verify_moe.py"
    spec = importlib.util.spec_from_file_location("rtx_verify_moe", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, torch=SimpleNamespace(uint8="uint8", int32="int32")):
        spec.loader.exec_module(module)
    return module


class CsfVerifyTests(unittest.TestCase):
    def test_startup_requires_current_marlin_experts_with_both_packed_scale_planes(self):
        dispatch = load_source()
        def carrier(vectors):
            scale = tensor((1,), "uint8")
            scale._mbx_csf = (tensor((vectors,), "uint8"), tensor((vectors, 2), "int32"), tensor((1, 4), "int32"))
            return scale
        experts = SimpleNamespace(_csf_moe_verify=True)
        layer = SimpleNamespace(
            quant_method=SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts)),
            w13_weight_scale=carrier(512 * 160 * 1280 // 16),
            w2_weight_scale=carrier(512 * 40 * 2560 // 16),
        )
        self.assertTrue(dispatch.supported_experts(layer, "meta"))
        experts._csf_moe_verify = False
        self.assertFalse(dispatch.supported_experts(layer, "meta"))
        experts._csf_moe_verify = True
        del layer.w2_weight_scale._mbx_csf
        self.assertFalse(dispatch.supported_experts(layer, "meta"))

    def test_worker_rejects_unavailable_runtime_kernels_and_skips_inherited_choices(self):
        root = Path(__file__).resolve().parents[1]
        runpy.run_path(root / "scripts/load_source_package.py")["load"]()
        from _rtx_spark.kernels import csf
        from _rtx_spark.kernels.cute import hc_aot
        from _rtx_spark.recipes.qwen3_8_flash_next.worker_kernels import validate_loaded_kernels
        from unittest.mock import Mock

        model = SimpleNamespace(modules=lambda: [object()])
        verify = SimpleNamespace(supported_experts=Mock(return_value=False), bind=Mock(return_value=None))
        with patch.object(csf, "verify_moe", verify, create=True):
            validate_loaded_kernels(model, "meta", {"moe_verify_backend": "inherit", "hc_down_silu_tile": 8})
            verify.supported_experts.assert_not_called()
            with self.assertRaisesRegex(ValueError, "target Marlin experts"):
                validate_loaded_kernels(model, "meta", {"moe_verify_backend": "csf"})
            verify.supported_experts.return_value = True
            with self.assertRaisesRegex(ValueError, "native CSF verification kernels"):
                validate_loaded_kernels(model, "meta", {"moe_verify_backend": "csf"})
        modules = {"torch": SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda _: (12, 1))),
                   "vllm": SimpleNamespace(envs=SimpleNamespace(VLLM_BATCH_INVARIANT=False))}
        with patch.dict(sys.modules, modules), patch.object(hc_aot, "available", return_value=False) as available:
            with self.assertRaisesRegex(ValueError, "Windows SM121 HC AOT"):
                validate_loaded_kernels(model, "meta", {"hc_down_silu_tile": 16})
            available.return_value = True
            with self.assertRaisesRegex(ValueError, "eligible fused BF16 HC down"):
                validate_loaded_kernels(model, "meta", {"hc_down_silu_tile": 16})

    def test_supported_row_geometry(self):
        dispatch = load_source()
        for rows in (1, 2, 4, 8, 16, 40, 64, 96, 128):
            self.assertTrue(dispatch.supports_routes((rows, 10)))
        for shape in ((), (40,), (1, 10, 1), (40, 8)):
            self.assertFalse(dispatch.supports_routes(shape))

    def test_large_or_empty_batches_skip_the_native_module(self):
        dispatch = load_source()
        for rows in (0, 129, 256, 1024):
            ids = tensor((rows, 10), "int32")
            self.assertIsNone(dispatch.select(None, None, None, None, None, None, None, ids, None, True))
        self.assertIsNone(dispatch.bind(None, None))

    def test_incompatible_scale_planes_are_rejected(self):
        dispatch = load_source()
        carrier = tensor((1,), "uint8")
        self.assertFalse(dispatch._valid_scale_planes(carrier, 32, carrier.device))
        base = tensor((32,), "uint8")
        offsets = tensor((32, 2), "int32")
        carrier._mbx_csf = (base, offsets, tensor((1, 4), "int32"))
        self.assertTrue(dispatch._valid_scale_planes(carrier, 32, carrier.device))
        carrier._mbx_csf = (base, offsets, tensor((1, 4), "int16"))
        self.assertFalse(dispatch._valid_scale_planes(carrier, 32, carrier.device))


if __name__ == "__main__":
    unittest.main()
