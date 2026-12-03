"""Exercise JSON lexing across token splits, request reuse and realized draft scores."""

import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark.kernels.dflash2.json_draft_lex import State, token_transitions


class JsonDraftTests(unittest.TestCase):
    def test_json_tokens_may_split_escapes_literals_and_utf8(self):
        document = json.dumps({"fields": [1.4e-13, False, None, "값🎨", '"\\\n'], "": []},
                              ensure_ascii=False).encode()
        tokens = [bytes([byte]) for byte in document] + [document, b"@", b"[SPECIAL]"]
        transitions = token_transitions(tokens, [len(tokens)-1])
        state = State.VALUE
        for token in range(len(document)):
            state = int(transitions[token, state])
            self.assertGreaterEqual(state, 0)
        self.assertEqual(state, State.AFTER_VALUE)
        self.assertEqual(transitions[len(document), State.VALUE], state)
        self.assertEqual(transitions[-2, State.VALUE], -1)
        np.testing.assert_array_equal(transitions[-1], np.arange(len(State)))


@unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in native CUDA parity")
class JsonDraftCudaTests(unittest.TestCase):
    def test_trained_selector_edges_at_width_32(self):
        import torch
        from vllm.model_executor.models.qwen3_dflash2 import _score_edges

        device = torch.device("cuda")
        rng = torch.Generator(device=device).manual_seed(726)
        # Integral BF16 inputs give exactly representable FP32 products and
        # sums, including through the fused codebook gather kernel.
        def rows(shape):
            return torch.randint(-2, 3, shape, generator=rng, device=device).bfloat16()

        batch, steps, k, rank, vocab = 3, 7, 32, 256, 193
        predecessor, successor = rows((vocab, rank)), rows((vocab, rank))
        ids = torch.randint(vocab, (batch, steps, k), generator=rng, device=device)
        anchor = torch.arange(2 * batch, device=device)[::2]
        hidden = rows((batch, steps, rank))
        unary = rows((batch, steps, k)).float()
        pred_ids = torch.cat((anchor[:, None, None].expand(-1, 1, k), ids[:, :-1]), dim=1)
        want = torch.einsum("blpr,blcr->blpc", predecessor[pred_ids] * hidden[:, :, None], successor[ids])
        got = _score_edges(predecessor, successor, ids, unary, hidden, anchor, k)
        self.assertTrue(torch.equal(got, unary[:, :, None] + want))

    def test_realized_logits_and_preempted_slots(self):
        import torch
        from _rtx_spark.kernels.dflash2.json_draft_gpu import JsonDraft
        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler

        vocab = [bytes([i]) for i in range(32, 96)]
        slots, steps, width = 3, 3, 32
        table = token_transitions(vocab)
        policy = JsonDraft.__new__(JsonDraft)
        policy.table = torch.from_numpy(table).cuda()
        policy.cpu = table
        policy.states = torch.full((slots,), -1, dtype=torch.int32, device="cuda")
        policy.eligible_slots = set()
        policy.disabled_slots = set(range(slots))
        request = SimpleNamespace(sampling_params=SimpleNamespace(
            structured_outputs=SimpleNamespace(json={}, json_object=False)),
            prefill_token_ids=[0, ord("[")-32], prompt_len=1)
        policy.add(2, request)
        self.assertEqual(policy.states[2].item(), State.FIRST_ELEMENT)
        sampler = CandidateSampler(slots, 7, width, torch.device("cuda"))
        sampler.json_lex = policy
        mapping = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
        rng = torch.Generator(device="cuda").manual_seed(123)
        ids = torch.rand((2, steps, len(vocab)), generator=rng, device="cuda").argsort(-1)[:, :, :width]
        edges = torch.randn(2, steps, width, width, generator=rng, device="cuda")
        q = torch.full((slots, 7, len(vocab)), -torch.inf, device="cuda")
        output = torch.full((2, 7), -1, device="cuda", dtype=torch.int64)
        positions = torch.arange(2*steps, device="cuda", dtype=torch.int32) + 50
        sampler.sample(ids, edges, 2, positions, mapping.repeat_interleave(steps),
                       torch.ones(slots, device="cuda"), torch.arange(slots, device="cuda"),
                       output, q, False, active_steps=steps)
        expected = torch.full_like(q, -torch.inf)
        for row, slot in enumerate(mapping.tolist()):
            state = policy.states[slot].item()
            previous = 0
            for step in range(steps):
                candidates = ids[row, step]
                scores = edges[row, step, previous].clone()
                token = output[row, step].item()
                if state >= 0:
                    legal = policy.table[candidates, state] >= 0
                    if legal.any():
                        scores.masked_fill_(~legal, -torch.inf)
                    state = int(table[token, state])
                expected[slot, step, candidates] = scores
                previous = candidates.tolist().index(token)
                self.assertTrue(torch.isfinite(scores[previous]))
        self.assertTrue(torch.equal(q, expected))
        policy.commit(mapping, output, torch.tensor([1, 0], dtype=torch.int32, device="cuda"))
        self.assertEqual(policy.states[2].item(), table[output[0, 0].item(), State.FIRST_ELEMENT])
        policy.remove(2)
        request.sampling_params.structured_outputs = None
        policy.add(2, request)
        self.assertEqual(policy.states[2].item(), -1)
        self.assertFalse(policy.eligible_slots)
        self.assertIn(2, policy.disabled_slots)
        policy.add(2, request)
        self.assertEqual(policy.states[2].item(), -1)
