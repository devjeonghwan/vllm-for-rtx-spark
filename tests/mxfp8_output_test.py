"""CPU tests for routing and maintaining the second MXFP8 attention-output pack."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "scripts/load_source_package.py"))["load"]()
from _rtx_spark.recipes.qwen3_8_flash_next import mxfp8_output as output


class Tensor:
    def __init__(self, shape, dtype, is_cuda=True):
        self.shape, self.dtype, self.is_cuda = shape, dtype, is_cuda
        self.device = "cuda" if is_cuda else "cpu"
        self.ndim = len(shape)
        self.copy_ = Mock()

    def reshape(self, *shape):
        return Tensor(shape, self.dtype)

    def view(self, dtype):
        return Tensor(self.shape, dtype)

    def detach(self):
        return self

    def element_size(self):
        return 1

    def numel(self):
        from math import prod
        return prod(self.shape)


class B12x:
    def __init__(self, config=None):
        self.config = config

    def process_weights_after_loading(self, layer):
        layer.reloaded = True

    def apply_weights(self, layer, x, bias):
        return "original"


def fixture():
    raw = NS(values=Tensor((2560, 6144), "fp8"), scale_rows=Tensor((1, 2560, 192), "e8"))
    layers = []
    for i in range(48):
        layer = NS(quant_method=NS(kernel=B12x()), output_size_per_partition=2560, input_size_per_partition=6144,
                   b12x_mxfp8_packed_weight=NS(weight=raw), bias=None)
        def buffer(name, value, *, persistent, target=layer):
            assert not persistent
            setattr(target, name, value)
        layer.register_buffer = buffer
        layers.append(NS(linear_attn=NS(out_proj=layer)) if i%4 != 3 else NS(self_attn=NS(o_proj=layer)))
    language = type("Qwen4ExpForCausalLM", (), {})()
    language.model = NS(layers=layers)
    config = NS(additional_config={}, kernel_config=NS(linear_backend_per_quant={"mxfp8":"b12x"}, linear_backend="auto"),
                parallel_config=NS(tensor_parallel_size=1,pipeline_parallel_size=1), lora_config=None)
    torch = NS(Tensor=Tensor, bfloat16="bf16", uint8="u8", float8_e4m3fn="fp8", float8_e8m0fnu="e8",
               nn=NS(Module=NS, Parameter=lambda t, requires_grad: t), compiler=NS(is_compiling=lambda:False))
    pack = Mock()
    apply = Mock(return_value="marlin")
    deps = {"torch":torch, "vllm.model_executor.kernels.linear.mxfp8.b12x": NS(B12xMxfp8LinearKernel=B12x),
            "vllm.model_executor.layers.quantization.utils.marlin_utils_fp8": NS(
                prepare_mxfp8_layer_for_marlin=pack, apply_mxfp8_marlin_linear=apply)}
    return language, config, raw, pack, apply, deps


class Mxfp8OutputTests(unittest.TestCase):
    def test_humming_is_selected_per_config_for_initial_pack_and_reload(self):
        def humming_pack(layer, weights, scales):
            layer._rtx_humming_config = "out8"
            layer._rtx_humming_m16_config = "out8_m16"
            return 1

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                language, config, _, marlin_pack, _, deps = fixture()
                humming = NS(pack=Mock(side_effect=humming_pack), apply=Mock(return_value="humming"))
                package = sys.modules[output.__package__]
                with patch.dict(sys.modules, deps), patch.object(package, "humming_attention", humming, create=True):
                    output.install(language, config, "humming" if enabled else "marlin")
                    layer = language.model.layers[0].linear_attn.out_proj
                    kernel = layer.quant_method.kernel
                    kernel.process_weights_after_loading(layer)
                    self.assertEqual(kernel.apply_weights(layer, Tensor((8, 6144), "bf16")),
                                     "humming" if enabled else "marlin")
                    for rows in (1, 2, 3, 5, 6, 9, 12, 16, 17, 64):
                        x = Tensor((rows, 6144), "bf16")
                        expected = "humming" if enabled and rows <= 16 else "original"
                        self.assertEqual(kernel.apply_weights(layer, x), expected)
                        if enabled and rows <= 8:
                            humming.apply.assert_called_with(layer, x)
                        elif enabled and rows <= 16:
                            humming.apply.assert_called_with(layer, x, config="out8_m16")
                    self.assertEqual(humming.pack.call_count, 49 if enabled else 0)
                    self.assertEqual(marlin_pack.call_count, 0 if enabled else 49)

    def test_retains_b12x_for_other_rows_and_updates_packed_buffers_on_reload(self):
        language, config, raw, pack, apply, deps = fixture()
        first = language.model.layers[0].linear_attn.out_proj
        with patch.dict(sys.modules, deps):
            output.install(language, config)
            self.assertEqual(pack.call_count, 48)
            self.assertEqual(first._rtx_static_weight_projection, "target_attention_projections.output")
            kernel = first.quant_method.kernel
            for rows in (4, 7, 8):
                self.assertEqual(kernel.apply_weights(first, Tensor((rows,6144),"bf16")), "marlin")
            self.assertEqual(apply.call_count, 3)
            for x, bias in [(Tensor((32,6144),"bf16"),None), (Tensor((8,6144),"bf16"),object()),
                            (Tensor((8,6144),"fp8"),None), (Tensor((8,6144),"bf16",False),None)]:
                self.assertEqual(kernel.apply_weights(first,x,bias), "original")
            deps["torch"].compiler.is_compiling = lambda: True
            self.assertEqual(kernel.apply_weights(first,Tensor((8,6144),"bf16")), "original")
            stored = first._rtx_out_scale
            kernel.process_weights_after_loading(first)
            self.assertIs(first._rtx_out_scale, stored)
            stored.copy_.assert_called_once()
            self.assertTrue(first.reloaded)
            self.assertIs(first.b12x_mxfp8_packed_weight.weight, raw)
            output.install(language, config)
            self.assertEqual(pack.call_count, 49)

    def test_rejects_conflicting_provider_and_skips_nonmatching_layers(self):
        language, config, raw, pack, _, deps = fixture()
        first = language.model.layers[0].linear_attn.out_proj
        with patch.dict(sys.modules, deps):
            config.kernel_config.linear_backend_per_quant = {"mxfp8": "marlin"}
            with self.assertRaisesRegex(ValueError, "requires B12x"):
                output.install(language, config)
            pack.assert_not_called()
            config.kernel_config.linear_backend_per_quant = {"mxfp8": "b12x"}
            first.output_size_per_partition = 1280
            language.model.layers[3].self_attn.o_proj.quant_method.kernel = object()
            output.install(language, config)
            self.assertEqual(pack.call_count, 46)
            self.assertFalse(hasattr(first, "_rtx_static_weight_projection"))
            self.assertIs(type(first.quant_method.kernel), B12x)

    def test_explicit_output_projection_requires_an_eligible_layer(self):
        language, config, _, pack, _, deps = fixture()
        for block in language.model.layers:
            layer = block.self_attn.o_proj if hasattr(block, "self_attn") else block.linear_attn.out_proj
            layer.bias = object()
        with patch.dict(sys.modules, deps), self.assertRaisesRegex(ValueError, "did not match any"):
            output.install(language, config)
        pack.assert_not_called()

    def test_rejects_incompatible_scale_layout(self):
        language, config, raw, pack, _, deps = fixture()
        raw.scale_rows = Tensor((1, 2560, 48), "e8")
        with patch.dict(sys.modules, deps), self.assertRaisesRegex(ValueError, "block-32"):
            output.install(language, config)
        pack.assert_not_called()


if __name__ == "__main__":
    unittest.main()
