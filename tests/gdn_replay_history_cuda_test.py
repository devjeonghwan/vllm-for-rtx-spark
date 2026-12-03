"""Compare captured FP32 history replay against the original eager commits."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class GDNReplayHistoryCudaTests(unittest.TestCase):
    def test_warmup_uses_private_pages_and_releases_every_synthetic_request(self):
        import torch
        from vllm.v1.kv_cache_interface import MambaSpec
        from vllm.v1.worker.gpu.warmup import warmup_kernels

        def settings(schedule, number_of_pages):
            spec = SimpleNamespace(
                uses_dynamic_speculative_decoding=lambda: bool(schedule),
                num_speculative_tokens_per_batch_size=schedule,
            )
            cache = MambaSpec(block_size=6912, shapes=((3, 4),), dtypes=(torch.float32,),
                              mamba_cache_mode="align")
            return SimpleNamespace(
                vllm_config=SimpleNamespace(is_mm_encoder_only=False, speculative_config=spec,
                                            num_lookahead_tokens=7),
                kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=cache)],
                                                num_blocks=number_of_pages + 1),
                scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=8192),
                model_state=SimpleNamespace(), max_num_reqs=16, max_model_len=262144,
                num_speculative_steps=7, decode_query_len=8, is_pooling_model=False,
                is_encoder_decoder=False, is_last_pp_rank=False, kv_block_zeroer=None,
                kv_connector=SimpleNamespace(set_disabled=lambda _: None),
                adaptive_verification=None, rejection_sampler=None,
            )

        for schedule, pages, width in (([(1, 7, 7), (8, 16, 3)], 16, 3), ([], 16, 7), ([], 7, 0)):
            with self.subTest(width=width):
                calls = []
                with patch.object(torch.accelerator, "synchronize"):
                    warmup_kernels(settings(schedule, pages), calls.append, lambda _: None, serving_shapes=True)
                if not width:
                    self.assertEqual(calls, [])
                    continue
                prefill, *decodes, cleanup = calls
                requests = prefill.scheduled_new_reqs
                self.assertEqual(len(requests), 16)
                ids = {r.req_id for r in requests}
                self.assertTrue(all(req.startswith("_warmup_") for req in ids))
                self.assertEqual(sorted(block for r in requests for group in r.block_ids for block in group),
                                 list(range(1, 17)))
                self.assertEqual(len(decodes), 5)
                self.assertEqual(cleanup.finished_req_ids, ids)
                computed = [9] * 16
                for index, step in enumerate(decodes):
                    self.assertEqual(step.num_spec_tokens_to_schedule, width)
                    self.assertEqual(list(step.scheduled_cached_reqs.num_computed_tokens), computed)
                    spans = list(step.num_scheduled_tokens.values())
                    if index < 4:
                        self.assertEqual(spans, [width + 1] * 16)
                    else:
                        self.assertEqual(set(spans), set(range(2, width + 2)))
                    self.assertTrue(all(len(step.scheduled_spec_decode_tokens[key]) == value - 1
                                        for key, value in step.num_scheduled_tokens.items()))
                    self.assertEqual(sum(spans), step.total_num_scheduled_tokens)
                    computed = [position + span for position, span in zip(computed, spans, strict=True)]
                self.assertLessEqual(max(computed), 9 + 5 * 8)

    def test_graph_reordering_partial_commits_and_page_migration(self):
        import torch
        from vllm._rtx_spark.kernels.gdn_history import GDNReplayPipeline
        from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import (
            GDNRecoverSSMCommitContext, gdn_recoverssm_verify,
        )

        torch.manual_seed(122)
        gpu, rows, layers, pages, width = "cuda", 16, 2, 20, 8
        heads, value_heads, dim = 16, 48, 128
        state = torch.randn((layers, pages, value_heads, dim, dim), device=gpu)
        records = torch.full((layers, pages, value_heads, width, 2 * dim + 1), -7.0, device=gpu)
        candidate_state, candidate_records = state.clone(), records.clone()
        conv = torch.zeros((layers, pages, 4, width + 2), device=gpu, dtype=torch.bfloat16)

        def context(checkpoints, updates):
            return GDNRecoverSSMCommitContext.from_tensors(
                conv.unbind(), checkpoints.unbind(), updates.unbind(),
                spec_query_len=width, max_num_reqs=rows,
            )

        baseline = context(state, records)
        candidate = context(candidate_state, candidate_records)
        pipeline = GDNReplayPipeline()
        group = pipeline.add_group(candidate, [SimpleNamespace() for _ in range(layers)], 128)
        candidate.replay_group = group, pipeline
        capacity = rows * width
        sizes = (heads * dim, heads * dim, value_heads * dim)
        qkv = torch.randn((1, capacity, sum(sizes)), device=gpu, dtype=torch.bfloat16)
        q, k, v = (part.reshape(1, capacity, -1, dim) for part in qkv.split(sizes, dim=-1))
        a, beta = torch.randn((2, capacity, value_heads), device=gpu, dtype=torch.bfloat16)
        log_a, bias = torch.rand((2, value_heads), device=gpu)
        offsets = torch.arange(0, capacity + 1, width, device=gpu, dtype=torch.int32)
        slots = torch.arange(1, rows + 1, device=gpu, dtype=torch.int32)
        output = torch.empty((layers, 1, capacity, value_heads, dim), device=gpu, dtype=a.dtype)
        candidate_output = torch.empty_like(output)

        def verify(checkpoints, updates, dest, buffered):
            for layer in range(layers):
                gdn_recoverssm_verify(
                    log_a, a, beta, bias, q, k, v, checkpoint_state=checkpoints[layer],
                    replay_cache=updates[layer], spec_query_len=width, query_start_loc=offsets,
                    state_indices=slots, out=dest[layer],
                    commit_log=(group.metadata, group.history[layer]) if buffered else None,
                )

        verify(state, records, output, False)
        verify(candidate_state, candidate_records, candidate_output, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            verify(candidate_state, candidate_records, candidate_output, True)

        pending_seen = False
        for step in range(10):
            if step in (3, 5, 8):
                pipeline.flush()
                self.assertTrue(torch.equal(state, candidate_state))
            if step == 3:
                for checkpoint in (state, candidate_state):
                    checkpoint[:, 17].copy_(checkpoint[:, 1])
            active = torch.arange(1, rows + 1, dtype=slots.dtype, device=gpu)
            if step >= 3:
                active[0] = 17
            if step >= 9:
                active[1] = 18
            slots.copy_(active.roll(step))
            widths = 1 + (torch.arange(rows, device=gpu, dtype=slots.dtype) + step) % width
            if step == 8:
                widths[slots == 2] = 4
            offsets[1:].copy_(widths.cumsum(0))
            pipeline.eligible = step not in (3, 8)
            qkv.normal_()
            a.normal_()
            beta.normal_()
            output.fill_(-312)
            candidate_output.fill_(-312)
            verify(state, records, output, False)
            graph.replay()
            pipeline.after_forward()
            self.assertTrue(torch.equal(output, candidate_output))
            self.assertTrue(torch.equal(records, candidate_records))

            accepted = torch.minimum(torch.randint_like(widths, width + 1), widths)
            table = torch.stack((slots, slots), dim=1)
            computed = torch.full_like(slots, 30 + step)
            maximum = 64
            if step == 6:
                table[0, 0] = 19
            if step == 8:
                accepted[slots == 2] = 4
                computed[slots == 2] = 126
                table[slots == 2, 1] = 18
                maximum = 130
            for ctx in (baseline, candidate):
                ctx.commit(accepted, slots, offsets, block_table=table, num_computed_tokens=computed,
                           mamba_block_size=128, commit_conv=False, max_seq_len=maximum)
            pending_seen |= bool(group.phase)
        pipeline.flush()
        self.assertTrue(pending_seen)
        self.assertTrue(torch.equal(state, candidate_state))
        self.assertTrue(torch.equal(records, candidate_records))
