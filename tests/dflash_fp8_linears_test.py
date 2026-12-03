"""CPU contracts for the DFlash2 single-query projection option."""

from pathlib import Path
from importlib.util import find_spec
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "scripts/load_source_package.py"))["load"]()
from _rtx_spark.recipes.qwen3_8_flash_next import dflash_fp8_linears as fp8


class UnquantizedLinearMethod:
    def apply(self, layer, x, bias):
        return "bf16"

    def process_weights_after_loading(self, layer):
        pass


def fixture():
    def linear(shape):
        w = NS(shape=shape, dtype="torch.bfloat16", is_cuda=True)
        w.untyped_storage = lambda: NS(data_ptr=lambda: id(w))
        return NS(weight=w, bias=None, quant_method=UnquantizedLinearMethod())

    blocks = []
    for _ in range(5):
        block = NS(self_attn=NS(), mlp=NS(), attention_conv=object(), mlp_conv=object())
        for parent, name, shape in fp8._LAYERS:
            setattr(getattr(block, parent), name, linear(shape))
        blocks.append(block)
    draft = type("DFlash2Qwen3ForCausalLM", (), {})()
    draft.model = NS(layers=blocks, _fused_kv_weight=object(), candidate_selector=object())
    draft.lm_head = object()
    target_linear = linear((2560, 7680))
    target = NS(modules=lambda: [target_linear], parameters=lambda: [target_linear.weight])
    return NS(parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1)), draft, target, target_linear


class DFlashFp8LinearsTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "CPU tensor checks require torch")
    def test_row_scaling_is_independent_of_chunks_and_preserves_weights(self):
        import torch

        module = "vllm.model_executor.layers.quantization.utils.marlin_utils_fp8"
        with patch.dict(sys.modules, {module: NS(apply_fp8_marlin_linear=None, prepare_fp8_layer_for_marlin=None)}):
            projection = runpy.run_path(str(Path(fp8.__file__).with_name("draft_fp8_projection.py")))
        quantize = projection["quantize_rows"]
        weight = torch.tensor([[0, 0, 0], [-20, 10, 2], [0.01, -0.03, 0.04]], dtype=torch.bfloat16)
        original = weight.clone()
        quantized, scales = quantize(weight, chunk_rows=2)
        single, single_scales = quantize(weight, chunk_rows=1)
        self.assertTrue(torch.equal(weight, original))
        self.assertTrue(torch.equal(quantized.view(torch.uint8), single.view(torch.uint8)))
        self.assertTrue(torch.equal(scales, single_scales))
        self.assertEqual(scales[0].item(), 1.0)
        torch.testing.assert_close(quantized.float() * scales[:, None], weight.float(), rtol=0.05, atol=0.00001)

    def test_selects_private_draft_weights_and_preserves_all_other_callers(self):
        config, draft, target, target_linear = fixture()
        layers = fp8.draft_layers(draft, target)
        target_weight, target_method = target_linear.weight, target_linear.quant_method
        retained = [layer.weight for layer in layers]
        untouched = (draft.model._fused_kv_weight, draft.model.candidate_selector, draft.lm_head,
                     draft.model.layers[0].attention_conv, draft.model.layers[0].mlp_conv)
        projections = Mock(side_effect=lambda _: lambda x: "fp8")
        module = fp8.__package__ + ".draft_fp8_projection"
        deps = {module: NS(build_projection=projections),
                "vllm.model_executor.layers.linear": NS(UnquantizedLinearMethod=UnquantizedLinearMethod)}
        with patch.dict(sys.modules, deps):
            fp8.install(config, draft, target)
            fp8.install(config, draft, target)
            self.assertEqual(projections.call_count, 20)
            for layer, weight in zip(layers, retained):
                self.assertIs(layer.weight, weight)
                self.assertEqual(layer._rtx_static_weight_projection, "dflash2_fp8_linears")
                self.assertEqual(layer.quant_method.apply(layer, NS(ndim=2, shape=(8, 2560))), "fp8")
                self.assertEqual(layer.quant_method.apply(layer, NS(ndim=2, shape=(16, 2560))), "bf16")
            layers[0].quant_method.process_weights_after_loading(layers[0])
            self.assertEqual(projections.call_count, 21)
        self.assertIs(target_linear.weight, target_weight)
        self.assertFalse(hasattr(target_linear, "_rtx_static_weight_projection"))
        self.assertIs(target_linear.quant_method, target_method)
        self.assertEqual(untouched, (draft.model._fused_kv_weight, draft.model.candidate_selector, draft.lm_head,
                                     draft.model.layers[0].attention_conv, draft.model.layers[0].mlp_conv))

    def test_target_shared_storage_is_rejected_before_conversion(self):
        _, draft, target, target_linear = fixture()
        draft.model.layers[-1].mlp.down_proj.weight = target_linear.weight
        with self.assertRaisesRegex(ValueError, "shared with the target"):
            fp8.draft_layers(draft, target)

    def test_batched_projections_select_bounded_query_shapes(self):
        config, draft, target, _ = fixture()
        layers = fp8.draft_layers(draft, target)
        projections = Mock(side_effect=lambda _: lambda x: "fp8")
        module = fp8.__package__ + ".draft_fp8_projection"
        with patch.dict(sys.modules, {module: NS(build_projection=projections),
                        "vllm.model_executor.layers.linear": NS(UnquantizedLinearMethod=UnquantizedLinearMethod)}):
            fp8.install(config, draft, target, batched=True)
            for layer in layers:
                for rows in (0, 1, 2, 3, 4, 8, 16, 56, 64, 65, 96):
                    x = NS(ndim=2, shape=(rows, 2560))
                    self.assertEqual(layer.quant_method.apply(layer, x), "fp8" if 2 <= rows <= 64 else "bf16")
                    self.assertEqual(layer.quant_method.apply(layer, x, bias=object()), "bf16")
            self.assertEqual(projections.call_count, 20)
