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

    def test_humming_uses_same_input_quantizer_and_falls_back_to_marlin_when_disabled(self):
        def humming_pack(layer, weights, scales, scale):
            layer._rtx_humming_config = "in4"
            return 1

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                language, config, deps, marlin_pack, _ = self.setup_model()
                core = deps["vllm._rtx_spark.recipes.qwen3_8_flash_next"].dflash_nvfp4_core
                quantizer = object()
                deps[candidate.__package__ + ".helpers.mbx_draft_head2"] = NS(_quant_nvfp4=quantizer)
                core.quantize_weight = Mock(return_value=("weight", "scales", 1.0))
                humming = NS(pack=Mock(side_effect=humming_pack),
                             apply=Mock(return_value="humming"))
                package = sys.modules[candidate.__package__]
                with patch.dict(sys.modules, deps), patch.object(package, "humming_attention", humming, create=True), \
                        patch.object(candidate, "unpack", return_value="original"):
                    candidate.install(language, config, "humming" if enabled else "marlin")
                    layer = language.model.layers[0].linear_attn.in_proj_qkvz
                    kernel = layer.quant_method.kernel
                    kernel.process_weights_after_loading(layer)
                    self.assertEqual(kernel.apply_weights(layer, harness.Tensor((8, 2560), "bf16")),
                                     "humming" if enabled else "nvfp4")
                    self.assertEqual(kernel.apply_weights(layer, harness.Tensor((1, 2560), "bf16")), "original")
                    self.assertEqual(humming.pack.call_count, 49 if enabled else 0)
                    self.assertEqual(marlin_pack.call_count, 0 if enabled else 49)
                    if enabled:
                        core.quantize_weight.assert_called_with("original", quantizer, chunk_rows=1024)

    def test_exact_projection_selection_and_routing(self):
        language, config, deps, make, apply = self.setup_model()
        layer = language.model.layers[0].linear_attn.in_proj_qkvz
        first_qsa = language.model.layers[3].self_attn.qkv_proj
        with patch.dict(sys.modules, deps), patch.object(candidate, "unpack") as dequant:
            candidate.install(language, config)
            self.assertEqual(make.call_count, 48)
            self.assertEqual(dequant.call_count, 48)
            self.assertEqual(first_qsa._rtx_static_weight_projection, "target_attention_projections.input")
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
            with self.assertRaisesRegex(ValueError, "requires B12x"):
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

    def test_explicit_input_projection_requires_an_eligible_layer(self):
        language, config, deps, make, _ = self.setup_model()
        for block in language.model.layers:
            layer = block.self_attn.qkv_proj if hasattr(block, "self_attn") else block.linear_attn.in_proj_qkvz
            layer.bias = object()
        with patch.dict(sys.modules, deps), self.assertRaisesRegex(ValueError, "did not match any"):
            candidate.install(language, config)
        make.assert_not_called()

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
