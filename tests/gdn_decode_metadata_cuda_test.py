"""Check the staged C1 metadata across widths, page changes and CUDA graph replays."""

import os
from types import SimpleNamespace
import unittest


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class GDNDecodeMetadataTests(unittest.TestCase):
    def test_decode_metadata_reuses_graph_buffers_and_preserves_padding(self):
        import torch
        from vllm._rtx_spark.kernels.gdn_decode_metadata import stage_single_decode

        def buffer(*shape, dtype=torch.int32):
            return torch.full(shape, False if dtype == torch.bool else 17, dtype=dtype, device="cuda")

        state = SimpleNamespace(
            num_spec=7, kv_cache_spec=SimpleNamespace(num_speculative_blocks=0, block_size=16),
            spec_state_indices_tensor=buffer(4, 8), spec_token_indx=buffer(32),
            non_spec_token_indx=buffer(32), spec_sequence_masks=buffer(4, dtype=torch.bool),
            spec_query_start_loc=buffer(5), num_accepted_tokens=buffer(4),
            _stage_spec_decode=lambda *counts: True,
        )
        table = torch.tensor([[31, -1, 47, -1, 59, -1]], dtype=torch.int32, device="cuda")[:, ::2]
        case = SimpleNamespace(
            num_reqs=1, batch_size=lambda: 1, is_prefilling=torch.tensor([False]),
            seq_lens=buffer(1), block_table_tensor=table, query_start_loc=buffer(2),
        )
        count = buffer(1)
        drafts = torch.tensor([1], dtype=torch.int32)
        original = {k: v for k, v in vars(state).items() if isinstance(v, torch.Tensor)}
        expected = {k: v.cpu() for k, v in original.items()}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = {k: v.clone() for k, v in original.items()}

        for width, length, accepted, page in ((4, 16, 1, 31), (8, 17, 6, 47), (3, 33, 0, 59)):
            with self.subTest(width=width, length=length):
                offsets = torch.tensor([0, width], dtype=torch.int32)
                case.num_actual_tokens = width
                case.max_seq_len = length
                case.query_start_loc_cpu = offsets
                case.query_start_loc.copy_(offsets)
                case.seq_lens.fill_(length)
                count.fill_(accepted)
                fields = stage_single_decode(state, case, count, drafts)
                self.assertEqual(fields.uniform_spec_sequence_length, width)
                self.assertEqual(fields.spec_state_indices_tensor.data_ptr(),
                                 original["spec_state_indices_tensor"].data_ptr())
                self.assertEqual(fields.non_spec_token_indx.numel(), 0)
                expected["spec_state_indices_tensor"][0].fill_(page)
                expected["spec_token_indx"][:width] = torch.arange(width)
                expected["spec_sequence_masks"][0] = True
                expected["spec_query_start_loc"][:2] = offsets
                expected["num_accepted_tokens"][0] = accepted
                graph.replay()
                for name, observed in outputs.items():
                    self.assertTrue(torch.equal(observed.cpu(), expected[name]), name)

        for name, value in (("is_prefilling", torch.tensor([True])), ("num_reqs", 2), ("max_seq_len", 49),
                            ("query_start_loc_cpu", torch.tensor([0, 1, 3]))):
            old = getattr(case, name)
            setattr(case, name, value)
            self.assertIsNone(stage_single_decode(state, case, count, drafts))
            setattr(case, name, old)
        self.assertIsNone(stage_single_decode(state, case, count, torch.tensor([-1])))


if __name__ == "__main__":
    unittest.main()
