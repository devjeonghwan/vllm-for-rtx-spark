"""CPU routing and packed-buffer lifecycle checks for the candidate target quantizer."""

import contextlib
import importlib.util
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "scripts/load_source_package.py"))["load"]()
from _rtx_spark.recipes.qwen3_8_flash_next import nvfp4_attn_input as candidate

harness = NS(**runpy.run_path(str(ROOT / "tests/mxfp8_output_test.py")))


class TargetInputTest(unittest.TestCase):
    def setup_model(self):
        language, config, _, _, _, deps = harness.fixture()
        for block in language.model.layers:
            if hasattr(block, "linear_attn"):
                layer = block.linear_attn.in_proj_qkvz = block.linear_attn.out_proj
                width = 16384
            else:
                layer = block.self_attn.qkv_proj = block.self_attn.o_proj
                width = 13952
            layer.input_size_per_partition = 2560
            layer.output_size_per_partition = width
        packed = NS(
            weight=harness.Tensor((1,), "u8"),
            weight_scale=harness.Tensor((1,), "fp8"),
            weight_global_scale=harness.Tensor((1,), "fp32"),
        )
        make = Mock(return_value=packed)
        apply = Mock(return_value="nvfp4")
        package = "vllm._rtx_spark.recipes.qwen3_8_flash_next"
        deps[package] = NS(dflash_nvfp4_core=NS(make=make, marlin_input=lambda x: x))
        deps["torch"].inference_mode = contextlib.nullcontext
        deps["vllm.model_executor.layers.quantization.utils.marlin_utils_fp4"] = NS(
            apply_fp4_marlin_linear=apply
        )
        return language, config, deps, make, apply

    def test_exact_projection_selection_and_routing(self):
        language, config, deps, make, apply = self.setup_model()
        layer = language.model.layers[0].linear_attn.in_proj_qkvz
        first_qsa = language.model.layers[3].self_attn.qkv_proj
        with patch.dict(sys.modules, deps), patch.object(candidate, "unpack") as dequant:
            candidate.install(language, config)
            self.assertEqual(make.call_count, 48)
            self.assertEqual(dequant.call_count, 48)
            self.assertEqual(first_qsa._rtx_static_weight_projection, "target_nvfp4_attn_in")
            for rows in (2, 4, 7, 8):
                self.assertEqual(
                    layer.quant_method.kernel.apply_weights(layer, harness.Tensor((rows, 2560), "bf16")),
                    "nvfp4",
                )
            self.assertEqual(apply.call_count, 4)
            for x, bias in [
                (harness.Tensor((1, 2560), "bf16"), None),
                (harness.Tensor((9, 2560), "bf16"), None),
                (harness.Tensor((2, 2560), "bf16"), object()),
                (harness.Tensor((2, 2560), "fp8"), None),
                (harness.Tensor((2, 2560), "bf16", False), None),
                (harness.Tensor((2, 129), "bf16"), None),
            ]:
                self.assertEqual(layer.quant_method.kernel.apply_weights(layer, x, bias), "original")
            old = layer._rtx_attn_in_weight
            layer.quant_method.kernel.process_weights_after_loading(layer)
            self.assertTrue(layer.reloaded)
            self.assertIs(old, layer._rtx_attn_in_weight)
            old.copy_.assert_called_once()
            candidate.install(language, config)
            self.assertEqual(make.call_count, 49)

    def test_configuration_and_unsupported_geometry(self):
        language, config, deps, make, apply = self.setup_model()
        with patch.dict(sys.modules, deps), patch.object(candidate, "unpack"):
            config.kernel_config.linear_backend_per_quant = {"mxfp8": "marlin"}
            candidate.install(language, config)
            make.assert_not_called()
            config.kernel_config.linear_backend_per_quant = {"mxfp8": "b12x"}
            config.parallel_config.pipeline_parallel_size = 2
            with self.assertRaisesRegex(ValueError, "PP1"):
                candidate.install(language, config)
            config.parallel_config.pipeline_parallel_size = 1
            language.model.layers[3].self_attn.qkv_proj.bias = object()
            language.model.layers[0].linear_attn.in_proj_qkvz.input_size_per_partition = 6144
            candidate.install(language, config)
            self.assertEqual(make.call_count, 46)

    def test_rejects_wrong_scale_geometry_before_quantization(self):
        language, _, deps, _, _ = self.setup_model()
        layer = language.model.layers[0].linear_attn.in_proj_qkvz
        with self.assertRaisesRegex(ValueError, "block-32"):
            candidate.unpack(layer, deps["torch"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_unpacks_all_blocks_and_partial_last_chunk(self):
        import torch

        class CudaWeightView(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        values = torch.tensor([1, -1, 2.5, -3.5] * 48, dtype=torch.float32).reshape(3, 64)
        scales = torch.tensor([[126, 127], [128, 130], [124, 123]], dtype=torch.uint8)
        raw = NS(
            values=values.to(torch.float8_e4m3fn).as_subclass(CudaWeightView),
            scale_rows=scales.reshape(1, 3, 2),
        )
        layer = NS(
            output_size_per_partition=3, input_size_per_partition=64, b12x_mxfp8_packed_weight=NS(weight=raw)
        )
        expected = values * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
        actual = candidate.unpack(layer, torch, chunk_rows=2)
        self.assertTrue(torch.equal(actual, expected.bfloat16()))


if __name__ == "__main__":
    unittest.main()
