"""Compare the installed sparse projection against the checkpoint's complete BF16 head."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class MaskedHeadCudaTests(unittest.TestCase):
    def test_per_row_logits_and_fallback(self):
        from vllm._rtx_spark.runtime.bootstrap import initialize
        initialize()
        import numpy as np
        import torch
        from safetensors import safe_open
        from vllm._rtx_spark.recipes.qwen3_8_flash_next.head_codec import pack
        from vllm._rtx_spark.recipes.qwen3_8_flash_next.lossless_head import TargetLosslessLogitsProcessor
        from vllm._rtx_spark.recipes.qwen3_8_flash_next.masked_head import try_project
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.models.qwen4_exp.nvidia.low_latency_gemm import Qwen4ExpLowLatencyEmbeddingMethod

        revision = "b9ce18a6887e18c089fdea8509a33e63429a3300"
        default = (Path.home() / ".cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local"
                   / "snapshots" / revision)
        snapshot = Path(os.environ.get("RTX_SPARK_QWEN_SNAPSHOT", default))
        index_file = snapshot / "model.safetensors.index.json"
        if not index_file.is_file():
            self.skipTest(f"Qwen target snapshot missing at {snapshot}")
        shard = json.loads(index_file.read_bytes())["weight_map"]["lm_head.weight"]
        rng = np.random.default_rng(351)
        with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
            with safe_open(snapshot / shard, framework="pt", device="cpu") as source:
                weight = source.get_tensor("lm_head.weight").cuda()
            vocab, width = weight.shape
            planes, unusual = pack(weight, torch)
            self.assertFalse(unusual)
            packed = TargetLosslessLogitsProcessor(LogitsProcessor(vocab), weight, planes)
            head = SimpleNamespace(weight=weight, quant_method=Qwen4ExpLowLatencyEmbeddingMethod(), tp_size=1)
            language = SimpleNamespace(logits_processor=packed, lm_head=head)
            runner = SimpleNamespace(model=SimpleNamespace(get_language_model=lambda: language))
            generator = torch.Generator(device=weight.device).manual_seed(351)
            for rows in (2, 4, 8):
                batch = SimpleNamespace(num_reqs=1, req_ids=["r"], cu_num_logits_np=np.array([0, rows]))
                allow = np.zeros((rows, vocab), dtype=np.uint8)
                masks = [allow.copy()]
                allow[0, [0, 31, vocab - 1]] = 1
                allow[-1, 32:64] = 1
                masks.append(allow.copy())
                # Two thousand distinct IDs in a bounded set of words. Each
                # verification row can admit a different subset of the union.
                words = rng.choice(vocab // 32, 200, replace=False)
                pool = (words[:, None] * 32 + np.arange(32)).ravel()
                ids = rng.choice(pool, 2048, replace=False)
                for row in range(rows):
                    allow[row, ids[row::rows]] = 1
                masks.append(allow)
                x = torch.randn((rows, width), device=weight.device, dtype=weight.dtype, generator=generator)
                for hidden in (torch.zeros_like(x), x):
                    dense = packed._apply_head(head, hidden, None).view(torch.int16)
                    for admitted in masks:
                        mask = np.packbits(admitted, axis=1, bitorder="little").view(np.int32)
                        grammar = SimpleNamespace(structured_output_request_ids=["r"], grammar_bitmask=mask)
                        actual = try_project(runner, batch, grammar, hidden)
                        self.assertIsNotNone(actual)
                        keep = torch.from_numpy(admitted).to(weight.device, dtype=torch.bool)
                        self.assertTrue(torch.equal(actual.view(torch.int16)[keep], dense[keep]))
                        self.assertTrue(torch.isneginf(actual[~keep]).all().item())
                grammar.grammar_bitmask = np.full((rows, vocab // 32), -1, dtype=np.int32)
                self.assertIsNone(try_project(runner, batch, grammar, x))
