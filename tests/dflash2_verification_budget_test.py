from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import sys

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark.recipes.qwen3_8_flash_next.verification_budget import (
    VerificationBudget, choose_sampled_query, parse_costs,
)
from _rtx_spark.recipes.qwen3_8_flash_next.confidence_budget import (
    DraftConfidenceBudget, budget_for_scores, selector_confidence,
)
import numpy as np


class VerificationBudgetTests(unittest.TestCase):
    def test_confidence_scratch_matches_configured_sampler_frontier(self):
        config = SimpleNamespace(speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dflash_config={"selector_top_k": 16}))),
            additional_config={"rtx_spark": {"dflash2_verify_cost_us": {"3": 52, "7": 64},
                                              "dflash2_selector_top_k": 32}})
        torch = Mock()
        with patch.dict(sys.modules, {"torch": torch}):
            DraftConfidenceBudget(config)
        self.assertEqual(torch.empty.call_args_list[0].args, ((7, 32),))

    def test_current_scores_price_this_window(self):
        costs = parse_costs({"3": 55000, "7": 65000})
        scores = np.zeros((7, 16), dtype=np.float32)
        width, _ = budget_for_scores(selector_confidence(scores), -0.2, costs)
        self.assertEqual(width, 3)
        scores[:, 0] = 20
        width, _ = budget_for_scores(selector_confidence(scores), -0.2, costs)
        self.assertEqual(width, 7)

    def test_worker_trim_keeps_reservation_and_request_ownership_consistent(self):
        policy = object.__new__(DraftConfidenceBudget)
        policy.costs = parse_costs({3: 55, 7: 65})
        waits = []
        policy.ready = SimpleNamespace(synchronize=lambda: waits.append(True))
        policy.scores = SimpleNamespace(numpy=lambda: np.zeros((7, 16), dtype=np.float32))
        policy.count = [2]
        def scheduled(*requests):
            return SimpleNamespace(num_scheduled_tokens=dict.fromkeys(requests, 8),
                                   scheduled_spec_decode_tokens={r: list(range(7)) for r in requests},
                                   total_num_scheduled_tokens=8 * len(requests), has_structured_output_requests=False)
        policy.reset("first")
        policy.pending = "first"
        output = scheduled("first")
        policy.trim(output)
        self.assertEqual(output.total_num_scheduled_tokens, 4)
        self.assertEqual(output.scheduled_spec_decode_tokens["first"], [0, 1, 2])
        self.assertEqual(output.num_scheduled_tokens, {"first": 4})
        policy.pending = "first"
        mixed = scheduled("first", "second")
        policy.trim(mixed)
        self.assertEqual(mixed.total_num_scheduled_tokens, 16)
        self.assertEqual(len(waits), 1)
        self.assertIsNone(policy.previous)
        policy.reset("first")
        policy.pending = "first"
        second = scheduled("second")
        policy.trim(second)
        self.assertEqual(second.num_scheduled_tokens["second"], 8)
        self.assertEqual(len(waits), 1)

    def test_costs_require_comparable_full_and_short_rounds(self):
        self.assertEqual(parse_costs({"7": 4, 3: 2}), ((3, 2), (7, 4)))
        for values in ({"0": 2, "7": 4}, {"7": 4}, {3: -1, 7: 4}, {3: float("nan"), 7: 4}):
            with self.assertRaises(ValueError):
                parse_costs(values)

    def test_sparse_acceptance_and_later_recovery(self):
        state = VerificationBudget()
        costs = parse_costs({"3": 55, "7": 65})
        for _ in range(4):
            self.assertEqual(state.choose(costs), 7)
            state.observe(7, 1)
        self.assertEqual(state.choose(costs), 3)
        after_short = state.survival[3:]
        for _ in range(12):
            state.observe(3, 3)
        self.assertEqual(after_short, state.survival[3:])
        self.assertEqual(state.choose(costs), 7)
        for _ in range(24):
            state.observe(7, 7)
        self.assertEqual(state.choose(costs), 7)

    def test_sampled_budget_learns_only_from_current_verified_prefix(self):
        costs = parse_costs({3: 52, 7: 64})
        req = SimpleNamespace(sampling_params=SimpleNamespace(temperature=1), is_prefill_chunk=False)
        self.assertEqual(choose_sampled_query(req, costs), 7)
        state = req._dflash_sampled_query
        for _ in range(4):
            state.observe_query(7, 7, 1)
        self.assertEqual(choose_sampled_query(req, costs), 3)
        before = list(state.survival)
        state.observe_query(0, 3, 0)
        state.observe_query(3, 4, 1)
        state.observe_query(7, 3, 5)
        self.assertEqual(state.survival, before)
        state.observe_query(7, 3, 3)
        self.assertEqual(state.last_full, state.rounds)
        self.assertEqual(state.survival[3:], before[3:])

    def test_new_request_and_unsupported_sampling(self):
        costs = parse_costs({3: 55, 7: 65})
        def request(t):
            return SimpleNamespace(sampling_params=SimpleNamespace(temperature=t),
                                   use_structured_output=False, is_prefill_chunk=False)
        first, second = request(1), request(1)
        self.assertEqual(choose_sampled_query(first, costs), 7)
        for _ in range(4):
            first._dflash_sampled_query.observe(7, 0)
        self.assertEqual(choose_sampled_query(first, costs), 3)
        self.assertEqual(choose_sampled_query(second, costs), 7)
        greedy = request(0.)
        self.assertEqual(choose_sampled_query(greedy, costs), 7)
        self.assertFalse(hasattr(greedy, "_dflash_sampled_query"))
