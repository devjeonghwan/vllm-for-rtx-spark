"""Compare variable GDN verification windows to full-width CUDA execution."""

import os
import unittest
from itertools import accumulate


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class GDNVerifyTailCudaTests(unittest.TestCase):
    def test_mixed_windows_match_full_width_without_writing_padding(self):
        import torch
        from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import gdn_recoverssm_verify
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        for capacity, lengths in ((1, (0, 1, 1)),
                                  (3, (1, 3, 2, 0, 2)),
                                  (8, (4, 8, 5, 0, 1, 7, 2))):
            for state_dtype in (torch.bfloat16, torch.float32):
                with self.subTest(capacity=capacity, dtype=state_dtype):
                    torch.manual_seed(17 + capacity)
                    batch = len(lengths)
                    heads, value_heads, dim = 16, 48, 128
                    device = "cuda"
                    slots = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
                    slots[-1] = NULL_BLOCK_ID
                    inputs = torch.randn(
                        (batch, capacity, (2 * heads + value_heads) * dim),
                        device=device, dtype=torch.bfloat16,
                    )
                    a, b = torch.randn((2, batch, capacity, value_heads), device=device,
                                       dtype=torch.bfloat16)
                    log_a, bias = torch.rand((2, value_heads), device=device)
                    checkpoint = torch.randn((batch + 1, value_heads, dim, dim),
                                             device=device, dtype=state_dtype)
                    original_checkpoint = checkpoint.clone()
                    cache_shape = (batch + 1, value_heads, capacity, 2 * dim + 1)
                    sentinel = -731.0

                    def run(widths):
                        def pack(tensor):
                            return torch.cat([row[:n] for row, n in zip(tensor, widths, strict=True)])

                        total = sum(widths)
                        mixed = pack(inputs)
                        sizes = (heads * dim, heads * dim, value_heads * dim)
                        q, k, v = [x.reshape(1, total, -1, dim) for x in mixed.split(sizes, -1)]
                        offsets = torch.tensor([0, *accumulate(widths)], dtype=torch.int32, device=device)
                        records = torch.full(cache_shape, sentinel, dtype=torch.float32, device=device)
                        output = gdn_recoverssm_verify(
                            log_a, pack(a), pack(b), bias, q, k, v, checkpoint_state=checkpoint,
                            replay_cache=records, query_start_loc=offsets, state_indices=slots,
                            spec_query_len=capacity,
                        )
                        return output[0], records

                    # Filler tokens make every reference request iterate to full
                    # capacity. The recurrence cannot see those tokens in its prefix.
                    reference, reference_records = run((capacity,) * batch)
                    result, records = run(lengths)
                    expected_records = torch.full_like(records, sentinel)
                    expected_output = []
                    for row, length in enumerate(lengths):
                        expected_output.append(reference[row * capacity:row * capacity + length])
                        if row < batch - 1:
                            expected_records[row + 1, :, :length] = reference_records[row + 1, :, :length]
                    self.assertTrue(torch.equal(result, torch.cat(expected_output)))
                    self.assertTrue(torch.equal(records, expected_records))
                    self.assertTrue(torch.equal(checkpoint, original_checkpoint))

    def test_cuda_graph_replay_reads_updated_request_lengths(self):
        import torch
        from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import gdn_recoverssm_verify

        torch.manual_seed(81)
        device = "cuda"
        rows, heads, value_heads, dim, capacity = 16, 2, 4, 128, 8
        q, k = torch.randn((2, 1, rows, heads, dim), dtype=torch.bfloat16, device=device)
        v = torch.randn((1, rows, value_heads, dim), dtype=torch.bfloat16, device=device)
        a, b = torch.randn((2, rows, value_heads), dtype=torch.bfloat16, device=device)
        log_a, bias = torch.rand((2, value_heads), device=device)
        slots = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
        offsets = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32, device=device)
        checkpoint = torch.randn((5, value_heads, dim, dim), dtype=torch.float32, device=device)
        records = torch.empty((5, value_heads, capacity, 2 * dim + 1), device=device)
        output = torch.empty_like(v)

        def run(cache, out):
            gdn_recoverssm_verify(log_a, a, b, bias, q, k, v, checkpoint_state=checkpoint,
                                  replay_cache=cache, query_start_loc=offsets, state_indices=slots,
                                  spec_query_len=capacity, out=out)

        run(records, output)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(records, output)
        reference_records = torch.empty_like(records)
        reference_output = torch.empty_like(output)
        for widths in ((8, 0, 3, 5), (0, 8, 7, 1), (4, 4, 4, 4)):
            with self.subTest(widths=widths):
                offsets.copy_(torch.tensor([0, *accumulate(widths)], device=device, dtype=torch.int32))
                records.fill_(-731)
                reference_records.fill_(-731)
                graph.replay()
                run(reference_records, reference_output)
                self.assertTrue(torch.equal(records, reference_records))
                self.assertTrue(torch.equal(output, reference_output))


if __name__ == "__main__":
    unittest.main()
