"""Memory and draft-KV profiles preserve the verified fast execution settings."""

from collections import defaultdict
from pathlib import Path
import unittest

from pydantic import TypeAdapter, ValidationError
import yaml


ROOT = Path(__file__).resolve().parents[1]
QWEN = ROOT / "configs/qwen3.8-flash-next"
CAPTURE_SIZES = [
    1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16, 18, 20, 21,
    24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128,
]


def uniform_decode_routes(capture_sizes, minimum_depth, maximum_depth, max_requests):
    """Model the pinned runner's token-group lookup without importing Torch.

    The runner first selects the nearest token-count group, then checks its
    query width. A matching width in a later group does not make a FULL hit.
    Unmatched uniform batches retain the existing PIECEWISE route.
    """
    by_tokens = defaultdict(set)
    max_tokens = max_requests * (maximum_depth + 1)
    for size in capture_sizes:
        for width in range(minimum_depth + 1, maximum_depth + 2):
            requests = (size + width - 1) // width
            tokens = requests * width
            if requests <= max_requests and tokens <= min(max_tokens, max(capture_sizes)):
                by_tokens[tokens].add((width, requests))

    routes = {}
    for depth in range(minimum_depth, maximum_depth + 1):
        width = depth + 1
        for requests in range(1, max_requests + 1):
            nearest = min(tokens for tokens in by_tokens if tokens >= width * requests)
            full = any(w == width and n >= requests for w, n in by_tokens[nearest])
            routes[depth, requests] = "FULL" if full else "PIECEWISE"
    return routes


class ProfileTests(unittest.TestCase):
    def test_default_uses_the_measured_dual_proposer_and_cache_settings(self):
        profile = yaml.safe_load((QWEN / "gpu-96gb-dflash2-mtp.yaml").read_bytes())
        options = profile["additional-config"]["rtx_spark"]
        self.assertTrue(options["dual_draft_cache"])
        self.assertTrue(options["greedy_verify"])
        self.assertTrue(options["target_lossless_bf16_head"])
        self.assertTrue(options["dflash2_nvfp4_head"])
        self.assertEqual(profile["max-model-len"], 262144)
        self.assertEqual(profile["max-num-seqs"], 16)
        self.assertEqual(profile["kv-cache-memory-bytes"], 13_524_516_864)
        self.assertEqual(profile["prefix-match-unit"], 16)
        self.assertEqual(profile["speculative-config"]["revision"], "a22a1744e85c17364dcc54a6a420af7135d4c7f6")
        self.assertEqual(profile["speculative-config"]["method"], "dflash")
        self.assertEqual(profile["model-loader-extra-config"], {"enable_multithread_load": True, "num_threads": 4})

    def test_dflash2_performance_uses_the_selected_kernels_and_greedy_batch_policy(self):
        default = yaml.safe_load((QWEN / "gpu-96gb-dflash2-mtp.yaml").read_bytes())
        performance = yaml.safe_load((QWEN / "gpu-96gb-dflash2-mtp-performance.yaml").read_bytes())
        options = default["additional-config"]["rtx_spark"]["optimizations"]
        self.assertEqual(options, {
            "target_attention_projections": {"input": "nvfp4", "output": "mxfp8", "backend": "marlin"},
        })
        options["target_attention_projections"]["backend"] = "humming"
        options["moe_verify_backend"] = "csf"
        options["hc_down_silu_tile"] = 16
        options["dflash2_adaptive_greedy_batches"] = True
        options["dflash2_sampled_c1_head"] = "full"
        default["additional-config"]["rtx_spark"]["dflash2_verify_cost_us"] = {
            "1": 40005, "3": 46194, "6": 56044, "7": 56761,
        }
        self.assertEqual(performance, default)

    def test_fast_mtp_uses_the_measured_standalone_profile(self):
        common = yaml.safe_load((QWEN / "gpu-96gb-fast-mtp.yaml").read_bytes())
        self.assertEqual(common["kv-cache-memory-bytes"], 18_000_000_000)
        self.assertEqual(common["kv-cache-dtype-skip-layers"], ["48"])
        expected = {
            "load-format": "mbx",
            "model-loader-extra-config": {"enable_multithread_load": True, "num_threads": 4},
            "distributed-executor-backend": "mp",
            "gpu-memory-utilization": 0.88,
            "kv-cache-dtype": "fp8",
            "max-model-len": 409600,
            "block-size": 3456,
            "prefix-match-unit": 64,
            "max-num-seqs": 16,
            "max-num-batched-tokens": 8192,
            "enable-prefix-caching": True,
            "async-scheduling": True,
            "use-replayssm": True,
            "dtype": "bfloat16",
            "tensor-parallel-size": 1,
            "pipeline-parallel-size": 1,
            "mamba-cache-mode": "align",
        }
        self.assertEqual({key: common[key] for key in expected}, expected)
        self.assertEqual(common["kernel-config"], {
            "linear_backend_per_quant": {"mxfp8": "b12x"}, "moe_backend": "marlin",
        })
        self.assertEqual(common["engram-config"], {"cpu_offload": False})
        self.assertEqual(common["additional-config"], {
            "gdn_prefill_backend": "flashinfer",
            "rtx_spark": {
                "model": "qwen3.8-flash-next", "draft_fp8": True,
                "draft_head2": True, "draft_min_depth": 3,
            },
        })
        self.assertEqual(common["speculative-config"], {
            "method": "mtp", "num_speculative_tokens": 7,
            "rejection_sample_method": "block", "draft_sample_method": "probabilistic",
            "max_model_len": 409600,
        })
        self.assertEqual(common["hf-overrides"], {"text_config": {
            "max_position_embeddings": 409600,
            "rope_parameters": {
                "rope_type": "yarn", "factor": 1.5625,
                "original_max_position_embeddings": 262144, "rope_theta": 10000000,
                "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
        }})
        compilation = common["compilation-config"]
        self.assertEqual(compilation, {
            "cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": CAPTURE_SIZES,
            "compile_ranges_endpoints": [32],
        })
        # These seven routes are existing sparse-list behavior, not new coverage.
        routes = uniform_decode_routes(CAPTURE_SIZES, 3, 7, 16)
        self.assertEqual(len(routes), 80)
        self.assertEqual({shape for shape, mode in routes.items() if mode == "PIECEWISE"}, {
            (3, 15), (4, 9), (4, 11), (4, 14), (5, 9), (5, 13), (6, 9),
        })
        self.assertEqual(sum(mode == "FULL" for mode in routes.values()), 73)

        # NVMe PLE is supplied by runtime.bootstrap (covered by runtime_test),
        # rather than invented vLLM YAML flags or a CPU offload substitution.
        self.assertTrue(all(not key.startswith("MBX_") for key in common))
        self.assertTrue({"env", "environment", "cpu-offload-gb", "swap-space"}.isdisjoint(common))

    def test_dflash2_schedule_survives_pydantic_tuple_conversion(self):
        path = QWEN / "gpu-96gb-dflash2-mtp.yaml"
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))["speculative-config"]
        # This is the pinned SpeculativeConfig field type. Pydantic converts
        # YAML list rows to tuples; the Tail admission must handle that shape.
        adapter = TypeAdapter(list[tuple[int, int, int]] | None)
        parsed = adapter.validate_python(spec["num_speculative_tokens_per_batch_size"])
        self.assertEqual(parsed, [(1, 7, 7), (8, 16, 3)])
        self.assertTrue(all(type(row) is tuple for row in parsed))
        self.assertEqual(tuple(tuple(row) for row in parsed), ((1, 7, 7), (8, 16, 3)))
        lookup = {batch: depth for start, end, depth in parsed for batch in range(start, end + 1)}
        self.assertEqual(lookup, {batch: 7 if batch < 8 else 3 for batch in range(1, 17)})
        for invalid in ([[1, 7]], [[1, 7, "invalid"]]):
            with self.subTest(schedule=invalid), self.assertRaises(ValidationError):
                adapter.validate_python(invalid)


if __name__ == "__main__":
    unittest.main()
