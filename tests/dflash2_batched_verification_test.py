"""CPU contracts for exact Qwen DFlash2 16-request verification."""

import ast
import runpy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from support import ROOT, SOURCE, SOURCE_REQUIRED


RECIPE = ROOT / "src/recipes/qwen3_8_flash_next"
policy = runpy.run_path(str(RECIPE / "deep_c16.py"))
IDS = tuple(f"req-{i}" for i in range(16))


class CompleteProbeTests(unittest.TestCase):
    def setUp(self):
        self.policy = policy["DeepBatch"]()
        self.schedule = dict.fromkeys(IDS, 4)
        self.requests = {r: NS(is_prefill_chunk=False, use_structured_output=False, sampling_params=NS(temperature=0)) for r in IDS}

    def step(self, count):
        width, epoch = self.policy.choose(self.schedule, self.requests, 3)
        self.policy.observe(epoch, self.schedule, [True] * count + [False] * (16 - count))
        return width, epoch

    def test_six_complete_rounds_hysteresis_and_uncensored_probes(self):
        for _ in range(4):
            self.assertEqual(self.step(8), (3, 1))
        self.assertEqual(self.step(6), (5, 1))
        for _ in range(4):
            self.step(3)
        self.assertEqual(self.policy.width, 3)
        observed = [self.step(0) for _ in range(8)]
        self.assertEqual(sum(bool(epoch) for _, epoch in observed), 1)

    def test_censored_stale_reordered_and_scheduled_cohorts(self):
        width, old = self.step(8)
        self.policy.observe(old, self.schedule, [True] * 15)
        self.assertEqual(list(self.policy.history), [8])
        self.assertEqual(self.policy.choose(dict(reversed(self.schedule.items())), self.requests, 3), (3, old))
        self.requests[IDS[0]].is_prefill_chunk = True
        self.assertEqual(self.policy.choose(self.schedule, self.requests, 3), (3, 0))
        self.requests[IDS[0]].is_prefill_chunk = False
        _, new = self.policy.choose(self.schedule, self.requests, 3)
        self.assertGreater(new, old)
        self.policy.observe(old, self.schedule, [True] * 16)
        self.policy.observe(0, self.schedule, [True] * 16)
        self.assertEqual(list(self.policy.history), [])
        self.requests[IDS[1]].sampling_params.temperature = 1
        self.assertEqual(self.policy.choose(self.schedule, self.requests, 3), (3, 0))
        self.assertEqual(self.policy.choose({IDS[0]: 8}, self.requests, 7), (7, 0))

    def test_grammar_valid_prefix_widths(self):
        widths = [3, 3, 2, 3]
        req_ids = ["u", "c", "a", "b"]
        grammar = NS(structured_output_request_ids=["b", "a", "c"], num_acceptable_drafts=[0, 4, 1])
        self.assertEqual(policy["verified_widths"](widths, req_ids, grammar), [3, 1, 2, 0])
        grammar.num_acceptable_drafts = None
        self.assertEqual(policy["verified_widths"](widths, req_ids, grammar), [3, 0, 0, 0])
        self.assertEqual(widths, [3, 3, 2, 3])

    def test_greedy_depth_uses_complete_verdicts_and_leaves_other_requests_at_k3(self):
        self.requests[IDS[0]].sampling_params.temperature = 1
        self.assertEqual(self.step(16), (3, 0))
        for request in self.requests.values():
            request.sampling_params.temperature = 0.
            request.use_structured_output = False
        for _ in range(4):
            self.assertEqual(self.step(8), (3, 1))
        self.assertEqual(self.step(2), (5, 1))
        self.requests[IDS[-1]].use_structured_output = True
        self.assertEqual(self.step(16), (3, 0))
        self.requests[IDS[-1]].use_structured_output = False
        self.requests[IDS[2]].sampling_params.temperature = .5
        self.assertEqual(self.step(16), (3, 0))
        self.requests[IDS[2]].sampling_params.temperature = 0.
        self.assertEqual(self.step(0), (3, 2))
        self.policy.observe(1, self.schedule, [True] * 16)
        self.assertEqual(list(self.policy.history), [0])

    def test_disabled_defaults_and_unsupported_worker_configuration(self):
        runpy.run_path(str(ROOT / "scripts/load_source_package.py"))["load"]()
        from _rtx_spark.recipes.qwen3_8_flash_next import _validate_options, validate

        defaults = _validate_options({})
        key = "dflash2_greedy_deep_c16"
        base = dict(dflash2_native_batch_queries=True, dflash2_scheduled_tail=True)
        self.assertFalse(defaults[key])
        with self.assertRaisesRegex(ValueError, "native_batch_queries"):
            _validate_options({key: True})
        parallel = NS(**dict.fromkeys(("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
                                      "prefill_context_parallel_size", "decode_context_parallel_size"), 1),
                      use_ubatching=False)
        spec = NS(method="dflash", num_speculative_tokens=7, enable_adaptive_verification=False,
                  num_speculative_tokens_per_batch_size=[(1, 7, 7), (8, 16, 3)],
                  draft_model_config=NS(hf_config=NS(architectures=["DFlash2DraftModel"])))
        config = NS(parallel_config=parallel, speculative_config=spec, use_v2_model_runner=True, lora_config=None,
                    scheduler_config=NS(max_num_seqs=16),
                    model_config=NS(hf_config=NS(architectures=["Qwen4ExpForConditionalGeneration"])))
        options = dict(base, dflash2_greedy_deep_c16=True)
        validate(config, options)
        self.assertTrue(config.additional_config["rtx_spark"][key])
        adaptive = dict(base, dflash2_adaptive_greedy_batches=True)
        self.assertFalse(defaults["dflash2_adaptive_greedy_batches"])
        with self.assertRaisesRegex(ValueError, "native_batch_queries"):
            _validate_options({"dflash2_adaptive_greedy_batches": True})
        with self.assertRaises(TypeError):
            _validate_options({"dflash2_adaptive_greedy_batches": "true"})
        config.compilation_config = NS(cudagraph_mode=NS(has_full_cudagraphs=lambda: True))
        validate(config, adaptive)
        self.assertFalse(config.additional_config["rtx_spark"][key])
        config.compilation_config.cudagraph_mode.has_full_cudagraphs = lambda: False
        with self.assertRaisesRegex(ValueError, "full decode graphs"):
            validate(config, adaptive)
        config.compilation_config.cudagraph_mode.has_full_cudagraphs = lambda: True
        spec.num_speculative_tokens_per_batch_size = [(1, 3, 7), (4, 16, 3)]
        with self.assertRaisesRegex(ValueError, "K7"):
            validate(config, adaptive)
        config.use_v2_model_runner = False
        with self.assertRaisesRegex(ValueError, "V2"):
            validate(config, options)

    def test_small_greedy_batches_learn_costs_across_cohorts_and_ignore_stale_feedback(self):
        controller = policy["DeepBatch"](adaptive_batches=True, deep_c16=False)
        clock = 0
        with patch.dict(controller.small.observe.__func__.__globals__, {"perf_counter_ns": lambda: clock}):
            for best, offset in ((3, 0), (7, 1), (3, 0)):
                group = dict.fromkeys(IDS[offset:offset + 5], 8)
                visits = []
                for i in range(100):
                    width, epoch = controller.choose(group, self.requests, 7)
                    visits.append(width)
                    controller.choose({}, self.requests, 7)
                    clock += (50 if width == 3 else 75) * 1_000_000
                    count = 2 + i % 2 if best == 3 else (4 if width == 3 else 7)
                    controller.small.observe(epoch, group, [(width, count)] * 5)
                self.assertGreaterEqual(visits[-50:].count(best), 40)
            state = controller.small
            before = list(state.emitted[3])
            state.observe(epoch - 2, group, [(3, 4)] * 5)
            state.observe(epoch, group, [(3, 4)] * 4)
            state.observe(epoch, group, [(7, 8)] + [(3, 4)] * 4)
            self.assertEqual(list(state.emitted[3]), before)
            self.assertIsNone(state.last)
            self.assertEqual(controller.choose(self.schedule, self.requests, 3), (3, 0))
            self.requests[IDS[0]].sampling_params.temperature = 1
            self.assertEqual(controller.choose(group, self.requests, 7), (7, 0))
            self.requests[IDS[0]].sampling_params.temperature = 0
            self.requests[IDS[0]].use_structured_output = True
            self.assertEqual(controller.choose(group, self.requests, 7), (7, 0))


@unittest.skipUnless(SOURCE, SOURCE_REQUIRED)
class WorkerRoutingTests(unittest.TestCase):
    def test_small_batch_verdict_censors_preemptions_mismatches_invalid_tokens_and_stops(self):
        tree = ast.parse((SOURCE / "vllm/v1/core/sched/scheduler.py").read_text(encoding="utf8"))
        method = next(n for n in ast.walk(tree) if getattr(n, "name", "") == "update_from_output")
        branch = next(n for n in ast.walk(method) if isinstance(n, ast.If)
                      and "batch_observed is not None" in ast.unparse(n.test)
                      and "output_is_stale" in ast.unparse(n.test))
        code = compile(ast.Module([branch], type_ignores=[]), "<small-batch-verdict>", "exec")
        for stale, stopped, verified, cut, ids, expected in (
            (False, False, 3, 0, [1, 2, 3], [(3, 3)]),
            (True, False, 3, 0, [1, 2], []),
            (False, True, 3, 0, [1, 2], []),
            (False, False, 2, 0, [1], []),
            (False, False, 3, 1, [1], []),
            (False, False, 3, 0, [1, -1], []),
        ):
            context = dict(batch_observed=[], stopped=stopped, output_is_stale=stale,
                           scheduled_spec_token_ids=[-1]*3, generated_token_ids=ids, req_id="r", req_index=1,
                           model_runner_output=NS(previous_query_widths=[7, 3], verified_draft_widths=[7, verified]),
                           invalid_drafts_for_metrics={"r": cut})
            exec(code, context)
            self.assertEqual(context["batch_observed"], expected)

    def test_probe_feedback_skips_invalid_truncated_or_stale_target_verdicts(self):
        path = SOURCE / "vllm/v1/core/sched/scheduler.py"
        tree = ast.parse(path.read_text("utf8"))
        method = next(n for n in ast.walk(tree) if getattr(n, "name", "") == "update_from_output")
        checks = [n for n in ast.walk(method) if isinstance(n, ast.If) and isinstance(n.test, ast.BoolOp)]
        counts = next(n for n in checks if "deep_observed is not None" in ast.unparse(n.test)
                      and "output_is_stale" in ast.unparse(n.test))
        append = next(n for n in checks if "third_accepted is not None" in ast.unparse(n.test))
        code = compile(ast.Module([counts, append], type_ignores=[]), str(path), "exec")
        for ids, cut, stale, stopped, expected in [
            ([20, 21, 22, 23], 0, False, False, [True]),
            ([20], 0, False, False, [False]),
            ([20, 21, -1, 23], 0, False, False, []),
            ([20, 21], 1, False, False, []),
            ([20, 21, 22, 23, 24], 0, False, False, []),
            ([20, 21, 22, 23], 0, True, False, []),
            ([20, 21], 0, False, True, []),
        ]:
            env = dict(deep_observed=[], third_accepted=None, stopped=stopped, req_id="r",
                       num_accepted=len(ids) - 1, num_draft_tokens=3, invalid_drafts_for_metrics={"r": cut},
                       output_is_stale=stale, generated_token_ids=ids)
            exec(code, env)
            self.assertEqual(env["deep_observed"], expected)

if __name__ == "__main__":
    unittest.main()
