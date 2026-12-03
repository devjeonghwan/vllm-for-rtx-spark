"""Verify that the target uses only its own packed copy and the original fallback otherwise."""

import importlib.util
from contextlib import nullcontext
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("requires PyTorch")
import torch


class Original(torch.nn.Module):
    def __init__(
        self, vocab_size=248320, org_vocab_size=248320, scale=1.0, logits_as_input=False, soft_cap=None
    ):
        super().__init__()
        self.vocab_size, self.org_vocab_size = vocab_size, org_vocab_size
        self.scale, self.logits_as_input, self.soft_cap = scale, logits_as_input, soft_cap
        self.use_all_gather, self.head_dtype = True, None

    def _apply_head(self, head, hidden_states, bias):
        return "fallback"


class Method:
    pass


class CudaView(torch.Tensor):
    @property
    def is_cuda(self):
        return True


class HeadRoutingTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "src/recipes/qwen3_8_flash_next"
        self.pack = Mock()
        self.env = NS(VLLM_BATCH_INVARIANT=False)
        modules = {
            "vllm": NS(envs=self.env),
            "vllm.model_executor.layers.logits_processor": NS(LogitsProcessor=Original),
            "vllm.models.qwen4_exp.nvidia.low_latency_gemm": NS(Qwen4ExpLowLatencyEmbeddingMethod=Method),
            "stage": ModuleType("stage"),
            "stage.head_codec": NS(pack=self.pack),
        }
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        spec = importlib.util.spec_from_file_location("stage.lossless_head", root / "lossless_head.py")
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def test_install_is_idempotent_and_preserves_original_head(self):
        # Use a weak-referenceable owner for an existing head.
        class Weight:
            shape, dtype, device, is_cuda = (248320, 2560), torch.bfloat16, "cuda", True

            def is_contiguous(self):
                return True

        weight = Weight()
        head = NS(weight=weight, quant_method=Method(), tp_size=1)
        model = type("Qwen4ExpForCausalLM", (), {})()
        model.lm_head, model.logits_processor = head, Original()
        config = NS(lora_config=None, parallel_config=NS(pipeline_parallel_size=1))
        planes = [torch.empty(2, dtype=torch.uint8) for _ in range(4)]
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 1)),
            patch.object(self.mod, "load_native", return_value=(object(), Mock())),
        ):
            self.pack.return_value = planes, True
            self.mod.install(model, config)
            self.assertIs(type(model.logits_processor), Original)
            self.assertFalse(hasattr(head, "_rtx_static_weight_projection"))
            self.pack.return_value = planes, False
            self.mod.install(model, config)
            result = model.logits_processor
            self.mod.install(model, config)
            self.assertIs(result, model.logits_processor)
            self.assertEqual(self.pack.call_count, 2)
            self.assertIs(model.lm_head.weight, weight)
            self.assertEqual(head._rtx_static_weight_projection, "target_lossless_bf16_head")
            self.assertFalse(result.state_dict())

    def test_routes_only_original_contiguous_input(self):
        method, launch = Method(), Mock(return_value=0)
        weight = torch.empty(1, dtype=torch.bfloat16)
        head = NS(weight=weight, quant_method=method)
        orig = Original()
        planes = [torch.empty(2, dtype=torch.uint8) for _ in range(4)]
        with patch.object(self.mod, "load_native", return_value=(object(), launch)):
            proc = self.mod.TargetLosslessLogitsProcessor(orig, weight, planes)

        def make(m):
            return torch.empty(m, 2560, dtype=torch.bfloat16).as_subclass(CudaView)

        with (
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "current_stream", return_value=NS(cuda_stream=1)),
        ):
            for m in self.mod._ROWS:
                self.assertEqual(tuple(proc._apply_head(head, make(m), None).shape), (m, 248320))
            self.assertEqual(launch.call_count, len(self.mod._ROWS))
            other = NS(weight=weight.clone(), quant_method=method)
            for h, x, b in [
                (other, make(2), None),
                (head, make(7), None),
                (head, make(2), 1),
                (head, torch.empty(2, 2560, dtype=torch.bfloat16), None),
                (head, make(2).float(), None),
                (head, make(4)[::2], None),
            ]:
                self.assertEqual(proc._apply_head(h, x, b), "fallback")
            self.env.VLLM_BATCH_INVARIANT = True
            self.assertEqual(proc._apply_head(head, make(2), None), "fallback")


if __name__ == "__main__":
    unittest.main()
