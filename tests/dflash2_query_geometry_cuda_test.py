"""Native DFlash2 parity at both physical widths on shared request buffers."""

import os
import unittest


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class QueryGeometryCudaTests(unittest.TestCase):
    def test_compiled_convolution_replays_both_request_spans_at_the_same_row_count(self):
        import torch
        from vllm._rtx_spark.recipes.qwen3_8_flash_next.dflash_query import convolution_width
        from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv

        torch.manual_seed(911)
        rows, channels, group = 32, 2560, 64
        x = torch.randn((rows, channels), dtype=torch.bfloat16, device="cuda")
        delta = torch.randn((rows, 2, channels // group), dtype=x.dtype, device=x.device)
        base = torch.randn((2, channels), dtype=x.dtype, device=x.device)

        # A compiled DFlash2 model passes its trained span (8) even when
        # short requests pack this 32-row input as eight independent blocks.
        @torch.compile(backend="eager", fullgraph=True)
        def model_conv(x, delta, base):
            return dflash2_grouped_conv(x, delta, base, 8, group)

        graphs = {}
        for span in (8, 4):
            token = convolution_width.set(span)
            try:
                model_conv(x, delta, base)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = model_conv(x, delta, base)
                graphs[span] = (graph, result)
            finally:
                convolution_width.reset(token)
        for span in (8, 4, 8, 4):
            x.normal_()
            graph, result = graphs[span]
            graph.replay()
            expected = dflash2_grouped_conv(x, delta, base, span, group)
            self.assertTrue(torch.equal(result, expected))
            # Boundary row four has a predecessor only for an eight-row span.
            other = dflash2_grouped_conv(x, delta, base, 12 - span, group)
            self.assertFalse(torch.equal(result[4], other[4]))

    def test_sampled_ids_and_rejection_logits_match_native_width_across_slot_reuse(self):
        import torch
        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler

        torch.manual_seed(812)
        slots, candidates, vocab = 16, 16, 73
        device = torch.device("cuda")
        sampler = CandidateSampler(slots, 7, candidates, device)
        output = torch.full((slots, 7), -1, device=device, dtype=torch.int64)
        logits = torch.full((slots, 7, vocab), -torch.inf, device=device)
        temperature = torch.linspace(0.0, 1.5, slots, device=device)
        seeds = torch.arange(200, 200 + slots, device=device)

        for step, (batch, width) in enumerate(((1, 7), (8, 3), (16, 3), (7, 7), (9, 3), (1, 7))):
            # Requests change physical state slots as the batch drains/refills.
            state = (torch.arange(batch, device=device) * 5 + step) % slots
            mapping = state.repeat_interleave(width)
            pos = 40 + torch.arange(batch * width, device=device) + step * 100
            ids = (torch.arange(candidates, device=device)[None, None, :]
                   + pos.view(batch, width, 1)) % vocab
            scores = torch.randn((batch, width, candidates, candidates), device=device)
            reference = CandidateSampler(slots, width, candidates, device)
            reference_output = torch.full((slots, width), -1, device=device, dtype=torch.int64)
            reference_logits = torch.full((slots, width, vocab), -torch.inf, device=device)
            previous = logits.clone()
            reference.sample(ids, scores, batch, pos, mapping, temperature, seeds,
                             reference_output, reference_logits, False)
            sampler.sample(ids, scores, batch, pos, mapping, temperature, seeds,
                           output, logits, False, active_steps=width)
            self.assertTrue(torch.equal(output[:batch, :width], reference_output[:batch]))
            self.assertTrue(torch.all(output[:batch, width:] == -1).item())
            self.assertTrue(torch.equal(logits[state, :width], reference_logits[state]))
            # Only the realized active prefix may replace the previous q rows.
            previous[state, :width] = reference_logits[state]
            self.assertTrue(torch.equal(logits, previous))


if __name__ == "__main__":
    unittest.main()
