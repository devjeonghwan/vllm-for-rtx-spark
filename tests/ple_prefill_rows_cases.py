"""Exercise the recipe checkpoint helper against real CPU PLE attention metadata."""
from itertools import accumulate
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class PlePrefillRowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from vllm._rtx_spark.runtime.bootstrap import initialize
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest('Requires the pinned vLLM and Torch installation') from exc
        initialize()
        from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
        from vllm.v1.attention.backend import CommonAttentionMetadata
        from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadataBuilder
        from vllm.v1.kv_cache_interface import MambaSpec

        cls.enterClassContext(patch('vllm.utils.torch_utils.is_pin_memory_available', return_value=False))
        cls.torch = torch
        cls.metadata = CommonAttentionMetadata
        helper = Path(__file__).resolve().parents[1] / 'src/recipes/qwen3_8_flash_next/helpers/mbx_ple_ckpt.py'
        cls.recipe = runpy.run_path(str(helper))
        # Build on CPU with ordinary block tables. Only full-CUDA-graph and
        # decode-state allocations from the normal constructor are unnecessary.
        builder = object.__new__(PleShortConvAttentionMetadataBuilder)
        builder.num_spec_tokens = builder.num_spec = 7
        builder.use_spec_decode = True
        builder.use_replayssm = builder.use_flashinfer_replayssm = False
        builder.use_full_cuda_graph = False
        builder.decode_cudagraph_max_bs = 0
        builder.kv_cache_spec = MambaSpec(block_size=6912, shapes=((2, 4),), dtypes=(torch.bfloat16,),
                                         num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16)
        builder.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(
            mamba_cache_mode='align', hash_block_size=16, cache_hit_alignment_tokens=16), speculative_config=None)
        builder._mbx_ckpt_builder = MambaPrefillCheckpointBuilder(builder.vllm_config, builder.kv_cache_spec)
        cls.builder = builder

    def check(self, query_lengths, seq_lens, prefilling, drafts, expected_rows):
        t = self.torch
        qsl = t.tensor([0, *accumulate(query_lengths)], dtype=t.int32)
        seq = t.tensor(seq_lens, dtype=t.int32)
        count = len(query_lengths)
        table = t.arange(1, count * 4 + 1, dtype=t.int32).reshape(count, 4)
        m = self.metadata(query_start_loc=qsl, query_start_loc_cpu=qsl, seq_lens=seq, num_reqs=count,
                          num_actual_tokens=sum(query_lengths), max_query_len=max(query_lengths), max_seq_len=max(seq_lens),
                          block_table_tensor=table, slot_mapping=t.zeros(0, dtype=t.int64),
                          is_prefilling=t.tensor(prefilling, dtype=t.bool), seq_lens_cpu_upper_bound=seq)
        draft_counts = None if drafts is None else t.tensor(drafts, dtype=t.int32)
        meta = self.builder._mbx_build_inner(0, m, num_accepted_tokens=t.ones(count, dtype=t.int32),
                                             num_decode_draft_tokens_cpu=draft_counts)
        self.assertEqual(self.recipe['prefill_rows'](m, meta, draft_counts), expected_rows)
        self.assertEqual(meta.num_prefills, len(expected_rows))
        if expected_rows:
            self.assertEqual(meta.query_start_loc_p.diff().tolist(), [query_lengths[i] for i in expected_rows])
        return self.recipe['attach'](self.builder, meta, m, draft_counts).mbx_ple_checkpoint

    def test_cold_one_token_prefill_and_stateful_one_token_update(self):
        self.assertIsNone(self.check([1], [1], [True], [-1], [0]))
        self.assertIsNone(self.check([1], [65], [True], [-1], []))

    def test_one_token_prefill_alongside_real_checkpoint_and_padding(self):
        ck = self.check([1, 1, 7009, 0], [65, 1, 7009, 0], [True, True, True, False], None, [1, 2, 3])
        self.assertEqual(ck.request_rows.tolist(), [1, 2, 3])
        self.assertEqual(ck.checkpoint_offsets.tolist(), [0, 7008, 0])
        self.assertEqual(ck.state_indices.tolist()[1], 9)

    def test_interleaved_speculative_requests_keep_native_gather_order(self):
        ck = self.check([3, 1, 7009, 2, 0, 65], [51, 45, 7009, 130, 0, 65],
                        [False, False, True, False, False, True], [2, -1, -1, 1, -1, -1], [2, 5])
        self.assertEqual(ck.request_rows.tolist(), [2, 5])
        self.assertEqual(ck.checkpoint_offsets.tolist(), [7008, 0])


if __name__ == '__main__':
    unittest.main()
