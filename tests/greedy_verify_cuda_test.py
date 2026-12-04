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

    def test_ragged_prefixes_match_stock_in_permuted_slots(self):
        torch = self.torch
        device = torch.device("cuda")
        lengths = [8, 1, 4, 7, 2]
        width, vocab = 7, 9763
        offsets = torch.tensor([0, 8, 9, 13, 20, 22], dtype=torch.int32, device=device)
        slots = torch.tensor([6, 3, 2, 7, 0], dtype=torch.int32, device=device)
        expanded = torch.cat([slots[i].expand(length) for i, length in enumerate(lengths)])
        local = torch.cat([torch.arange(n, dtype=torch.int32, device=device) for n in lengths])
        position = local.long() + 211
        states = torch.zeros(8, device=device)
        logits = torch.zeros((sum(lengths), vocab), dtype=torch.bfloat16, device=device)
        logits[:, 8191:8193] = 2
        logits[::2, 8191] = -float("inf")
        ids = torch.full((sum(lengths),), -1, dtype=torch.int32, device=device)
        for i, size in enumerate(lengths):
            start = sum(lengths[:i])
            ids[start + 1:start + size] = logits[start:start + size - 1].argmax(-1).int()
        ids[10], ids[18] = -1, 2
        expected, counts = self.reference(logits, None, ids, offsets, position, slots, expanded, local,
                                          states, states.long(), width, None, use_block_verification=True)
        actual, actual_counts = self.verify(logits, ids, width, offsets)
        self.assertTrue(torch.equal(counts, actual_counts))
        for i, size in enumerate(counts.tolist()):
            self.assertTrue(torch.equal(actual[i, :size], expected[i, :size]))
