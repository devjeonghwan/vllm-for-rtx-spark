"""Run with RTX_SPARK_TEST_CUDA=1 in the prepared native vLLM environment."""

import os
from pathlib import Path
import runpy
import unittest


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class GreedyVerifyCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

        root = Path(__file__).resolve().parents[1]
        runpy.run_path(str(root / "scripts/load_source_package.py"))["load"]()
        from _rtx_spark.kernels.sampling.greedy import verify

        cls.torch = torch
        cls.reference = staticmethod(rejection_sample)
        cls.verify = staticmethod(verify)

    def test_committed_prefix_matches_stock(self):
        torch = self.torch
        for rows, width, vocab, dtype in (
            (8, 7, 248320, torch.bfloat16), (5, 7, 9761, torch.float32), (1, 7, 9761, torch.float16)
        ):
            device = torch.device("cuda")
            target = torch.full((rows, vocab), -1.0, dtype=dtype, device=device)
            # An exact tie straddles the upstream 8192-wide tile boundary.
            target[:, 8191:8193] = 2
            pos = torch.arange(rows, dtype=torch.int64, device=device)
            local = pos.int()
            state = torch.zeros(1, dtype=torch.int32, device=device)
            slot = state.expand(rows).contiguous()
            offsets = torch.tensor([0, rows], dtype=torch.int32, device=device)
            temperature = state.float()
            seed = state.long()
            for case in ("all", "mismatch", "placeholder", "nan", "masked"):
                with self.subTest(rows=rows, case=case):
                    logits = target.clone()
                    ids = torch.full((rows,), 8191, dtype=torch.int32, device=device)
                    if case == "mismatch":
                        ids[1:2] = 8192
                    elif case == "placeholder":
                        ids[-1] = -1
                    elif case == "nan":
                        logits[:, 0] = float("nan")
                    elif case == "masked":
                        logits.fill_(-float("inf"))
                    a, ac = self.reference(logits, None, ids, offsets, pos, state, slot, local, temperature,
                                           seed, width, None, use_block_verification=True)
                    b, bc = self.verify(logits, ids, width)
                    self.assertEqual(ac.item(), bc.item())
                    self.assertTrue(torch.equal(a[:, :ac.item()], b[:, :bc.item()]))
