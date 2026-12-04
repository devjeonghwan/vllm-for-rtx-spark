"""Check the short Marlin route layout across CUDA graph replays."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class CsfRouteAlignmentTests(unittest.TestCase):
    def test_verify_dispatch_requires_an_explicit_opt_in(self):
        import torch
        from vllm._rtx_spark.kernels.csf import route_alignment, verify_moe
        from vllm.model_executor.layers.fused_moe.experts import marlin_moe

        # Only the routing entry point is exercised; the selected aligner
        # terminates before the reduced fixture weights reach a GEMM.
        hidden = torch.zeros((4, 16), dtype=torch.bfloat16, device="cuda")
        w1 = torch.empty((512, 1, 1), dtype=torch.int32, device="cuda")
        w2 = torch.empty((512, 1, 32), dtype=torch.int32, device="cuda")
        scale = torch.empty(1, dtype=torch.uint8, device="cuda")
        scale._mbx_csf = ()
        ids = torch.zeros((4, 10), dtype=torch.int32, device="cuda")
        mixture = torch.ones_like(ids, dtype=torch.float32)
        for option in ({}, {"moe_verify_backend": "inherit"}, {"moe_verify_backend": "csf"}):
            config = SimpleNamespace(additional_config={"rtx_spark": option})
            with (
                self.subTest(option=option),
                patch("vllm.config.get_current_vllm_config_or_none", return_value=config),
                patch.object(marlin_moe.mk.FusedMoEExpertsModular, "__init__", return_value=None),
                patch.object(marlin_moe, "moe_align_block_size", side_effect=StopIteration) as stock,
                patch.object(route_alignment, "align_short_routes", side_effect=StopIteration) as short,
                patch.object(verify_moe, "select", return_value=None) as select,
            ):
                experts = marlin_moe.MarlinExperts(None, SimpleNamespace(use_mxfp4_w4a16=False, use_nvfp4_w4a16=True))
                with self.assertRaises(StopIteration):
                    marlin_moe.fused_marlin_moe(
                        hidden, w1, w2, None, None, scale, scale, mixture, ids,
                        562949953487106, csf_moe_verify=experts._csf_moe_verify,
                    )
                enabled = option.get("moe_verify_backend") == "csf"
                self.assertEqual((stock.called, short.called, select.called), (not enabled, enabled, enabled))

    def test_replayed_routes_match_reference(self):
        import torch
        from vllm._rtx_spark.kernels.csf.route_alignment import align_short_routes

        generator = torch.Generator().manual_seed(121)
        for rows in (1, 4, 8, 15, 16):
            count = rows * 10
            ids = torch.zeros((rows, 10), dtype=torch.int32, device="cuda")
            align_short_routes(ids, 8, 512)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                sorted_ids, expert_ids, extent = align_short_routes(ids, 8, 512)

            inputs = [
                torch.full((count,), -1), torch.full((count,), 511),
                torch.arange(count), torch.arange(count) % 3,
                torch.tensor([-1, 512, 0, 511, 2**31 - 1] * (count // 5)),
                *(torch.randint(-2, limit, (count,), generator=generator)
                  for limit in (5, 23, 514) for _ in range(8)),
            ]
            for sample, values in enumerate(inputs):
                with self.subTest(rows=rows, sample=sample):
                    ids.copy_(values.reshape_as(ids))
                    graph.replay()
                    groups = {}
                    for index, expert in enumerate(values.tolist()):
                        if 0 <= expert < 512:
                            groups.setdefault(expert, []).append(index)
                    routes, blocks = [], []
                    for expert, indices in sorted(groups.items()):
                        tiles = (len(indices) + 7) // 8
                        blocks.extend([expert] * tiles)
                        routes.extend(indices + [count] * (tiles * 8 - len(indices)))
                    self.assertEqual(extent.item(), len(routes))
                    self.assertEqual(expert_ids.tolist(), blocks + [-1] * (count - len(blocks)))
                    self.assertEqual(sorted_ids.tolist(), routes + [count] * (8 * count - len(routes)))
