"""Compare the SM121 eight-row HC dispatch with the original split-K kernel."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class HcDownSiluTests(unittest.TestCase):
    def test_eight_rows_match_across_graph_replays(self):
        import torch
        from vllm._rtx_spark.kernels.cute import configure

        configure("aot")
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl import hc_down_silu as hc
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import _get_kernel

        baseline = _get_kernel(320, 4, 10240, False, False)
        gemm = _get_kernel(320, 4, 10240, False, True)
        for tile, kernel in ((8, baseline), (16, gemm)):
            cfg = SimpleNamespace(additional_config={"rtx_spark": {"hc_down_silu_tile": tile}})
            with (
                patch("vllm.config.get_current_vllm_config_or_none", return_value=cfg),
                patch.object(kernel, "request_warmup") as warmup,
            ):
                hc.request_hc_down_silu_warmup([8], 320, 4, 10240)
                warmup.assert_called_once_with({8})
        original = ("mma", 6, 5, 8)
        self.assertIsNot(baseline, gemm)
        self.assertEqual(baseline.dispatch(8), original)
        self.assertEqual(gemm.dispatch(7), original)
        self.assertEqual(gemm.dispatch(8), ("mma", 6, 5, 16))
        self.assertEqual(gemm.dispatch(9), original)
        baseline.compile(baseline.dispatch(8))
        gemm.compile(gemm.dispatch(8))

        rng = torch.Generator(device="cuda").manual_seed(341)
        weight = torch.randn(336, 10240, generator=rng, device="cuda", dtype=torch.bfloat16)
        x = weight.new_zeros((8, 10240))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            expected = baseline(x, weight)[:, :324]
            result = gemm(x, weight)[:, :324]
        for _ in range(4):
            x.normal_(generator=rng)
            graph.replay()
            self.assertTrue(torch.equal(result, expected))
