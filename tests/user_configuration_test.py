"""Custom config precedence, immutable policy inputs and real spawn replay."""

from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark import runtime
from _rtx_spark.kernels import cute, csf
from _rtx_spark.optimizations import compilation
from _rtx_spark.recipes import qwen3_8_flash_next as qwen
from _rtx_spark.recipes.qwen3_8_flash_next import dflash_nvfp4_core as core
from _rtx_spark.runtime import bootstrap, qwen_dual_cache
from _rtx_spark.runtime.depth import get_depth_helper


def _spawn_read(queue, config):
    try:
        bootstrap.initialize()
        compilation.prepare_compilation_policy(config)
        runtime.configure_engine(config)
        options = config.additional_config["rtx_spark"]
        result = {"model": options["model"], "spawn": os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")}
        result["dual_draft_cache"] = qwen_dual_cache.enabled()
        if options["model"] == "none":
            result["depth_disabled"] = get_depth_helper(config) is None
        else:
            settings, _ = qwen._head2_settings(qwen._validate_options(options))
            result["head2"] = settings
            result["environment"] = [os.environ[name] for name in
                ("MBX_DRAFT_HEAD2", "MBX_DRAFT_HEAD2_K", "MBX_DRAFT_HEAD2_SCORER")]
            result["policy"] = json.loads(Path(os.environ["MBX_DEPTH_CFG"]).read_bytes())
        queue.put(result)
    except BaseException as error:
        queue.put({"error": repr(error)})


class UserConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        parent = ROOT / ".build/user-configuration-tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=parent)))
        self.stack.enter_context(patch.dict(os.environ))
        for name in list(os.environ):
            if name.startswith(("MBX_DRAFT", "MBX_DEPTH", "MBX_PLE")):
                os.environ.pop(name)
        os.environ.pop("VLLM_USE_BREAKABLE_CUDAGRAPH", None)
        self.stack.enter_context(patch.object(qwen, "_head2_projection", {}))
        self.stack.enter_context(patch.object(qwen, "_depth_projection", None))
        self.stack.enter_context(patch.object(compilation, "_projection", None))
        self.stack.enter_context(patch.object(bootstrap, "_initialized", False))
        self.stack.enter_context(patch.object(qwen_dual_cache, "_enabled", False))
        os.environ["LOCALAPPDATA"] = str(self.directory / "local")
        self.stack.enter_context(patch.object(runtime, "cache_root", return_value=self.directory / "cache"))
        self.basis = self.directory / "custom.basis.pt"
        self.basis.write_bytes(b"CPU fixture; no tensor loading")

    def prepare(self, *, engine=None, **options):
        args = NS(model="custom-variant", speculative_config={"num_speculative_tokens": 7},
                  parallel_config=NS(tensor_parallel_size=1),
                  additional_config={"rtx_spark": dict(model="qwen3.8-flash-next", **options)})
        if engine:
            vars(args).update(engine)
        with patch.object(bootstrap, "initialize"), patch.object(cute, "configure"), \
                patch.object(csf, "resolve_csf_provider", return_value={"library": Path("fixture.dll")}):
            runtime.prepare_engine_args(args)
        return args

    def spawn(self, config):
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        child = context.Process(target=_spawn_read, args=(queue, config))
        child.start()
        try:
            result = queue.get(timeout=30)
            child.join(timeout=15)
            self.assertFalse(child.is_alive())
            self.assertEqual(child.exitcode, 0)
            self.assertNotIn("error", result)
            return result
        finally:
            if child.is_alive():
                child.terminate()
                child.join(timeout=10)
            queue.close()
            queue.join_thread()

    def test_head2_explicit_grouped_settings_override_environment_and_serialize(self):
        os.environ.update(MBX_DRAFT_HEAD2="missing.pt", MBX_DRAFT_HEAD2_K="invalid",
                          MBX_DRAFT_HEAD2_SCORER="invalid")
        with self.assertLogs("vllm.rtx_spark", level="INFO") as logs:
            args = self.prepare(optimizations={"draft_head2_basis": str(self.basis),
                "draft_head2_k": 512, "draft_head2_scorer": "fp4"})
        settings = args.additional_config["rtx_spark"]
        self.assertEqual(settings["draft_head2_k"], 512)
        self.assertEqual(settings["draft_head2_scorer"], "fp4")
        self.assertNotIn("optimizations", settings)
        qwen.validate(args, settings)
        self.assertEqual(os.environ["MBX_DRAFT_HEAD2"], str(self.basis.resolve()))
        self.assertEqual(os.environ["MBX_DRAFT_HEAD2_K"], "512")
        self.assertTrue(any("sources=" in line and "config" in line for line in logs.output))

    def test_greedy_verify_requires_explicit_opt_in(self):
        os.environ.pop("MBX_GREEDY_VERIFY", None)
        self.prepare()
        self.assertNotIn("MBX_GREEDY_VERIFY", os.environ)
        for enabled in (True, False):
            args = self.prepare(optimizations={"greedy_verify": enabled})
            self.assertEqual(args.additional_config["rtx_spark"]["greedy_verify"], enabled)
            self.assertEqual(os.environ["MBX_GREEDY_VERIFY"], "1" if enabled else "0")

    def test_kernel_choices_reach_workers_independently_with_head2_off(self):
        choices = {
            "target_attention_projections": {"output": "mxfp8", "backend": "humming"},
            "moe_verify_backend": "csf",
            "hc_down_silu_tile": 16,
        }
        defaults = {"target_attention_projections": {}, "moe_verify_backend": "inherit", "hc_down_silu_tile": 8}
        for name, choice in choices.items():
            with self.subTest(name=name):
                args = self.prepare(engine={"load_format": "mbx", "kernel_config": {"moe_backend": "marlin"}},
                                    draft_head2=False, optimizations={name: choice})
                runtime.configure_engine(args)
                runtime.configure_engine(args)  # Serialized configuration must resolve the same way.
                settings = args.additional_config["rtx_spark"]
                self.assertEqual({key: settings.get(key, default) for key, default in defaults.items()},
                                 {**defaults, name: choice})

    def test_invalid_kernel_choices_fail_during_preparation(self):
        for options in (
            {"target_attention_projections": {"backend": "humming"}},
            {"target_attention_projections": {"input": "mxfp8"}},
            {"target_attention_projections": {"output": "mxfp8", "backend": "triton"}},
            {"target_attention_projections": {"ouptut": "mxfp8"}},
            {"target_nvfp4_attn_in": True, "target_attention_projections": {"input": "nvfp4"}},
            {"dual_draft_cache": True, "target_attention_projections": {"output": "mxfp8"}},
            {"moe_verify_backend": "marlin"},
            {"hc_down_silu_tile": True}, {"hc_down_silu_tile": 32},
        ):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                self.prepare(engine={"load_format": "mbx"}, optimizations=options)

    def test_kernel_choices_respect_upstream_backend_precedence(self):
        projections = {"input": "nvfp4", "backend": "marlin"}
        for engine, options in (
            ({"kernel_config": {"linear_backend_per_quant": {"mxfp8": "cutlass"}}},
             {"target_attention_projections": projections}),
            ({"kernel_config": {"moe_backend": "marlin"}, "moe_backend": "cutlass"},
             {"moe_verify_backend": "csf"}),
            ({"load_format": "safetensors"}, {"target_attention_projections": projections}),
        ):
            with self.subTest(engine=engine), self.assertRaises(ValueError):
                self.prepare(engine={"load_format": "mbx", **engine}, optimizations=options)
        # A per-quantization backend takes precedence over the global linear backend.
        args = self.prepare(engine={"load_format": "mbx", "linear_backend": "cutlass",
                                    "kernel_config": {"linear_backend_per_quant": {"mxfp8": "b12x"}}},
                            target_attention_projections=projections)
        self.assertEqual(args.additional_config["rtx_spark"]["target_attention_projections"], projections)

    def test_published_projection_flags_resolve_to_marlin(self):
        for enabled, expected in (
            ({"target_nvfp4_attn_in": True}, {"input": "nvfp4"}),
            ({"target_mxfp8_marlin_out": True}, {"output": "mxfp8"}),
            ({"target_nvfp4_attn_in": True, "target_mxfp8_marlin_out": True},
             {"input": "nvfp4", "output": "mxfp8"}),
        ):
            with self.subTest(enabled=enabled):
                args = self.prepare(engine={"load_format": "mbx"}, **enabled)
                settings = args.additional_config["rtx_spark"]
                self.assertEqual(settings["target_attention_projections"], {**expected, "backend": "marlin"})
                self.assertFalse(settings.keys() & enabled.keys())

    def test_legacy_kernel_flags_reach_workers_as_canonical_choices(self):
        legacy = {"target_nvfp4_attn_in": True, "target_mxfp8_marlin_out": True,
                  "humming_attention": True, "csf_moe_verify": True, "hc_down_silu_tile16": True}
        args = self.prepare(engine={"load_format": "mbx", "kernel_config": {"moe_backend": "marlin"}},
                            draft_head2=False, **legacy)
        runtime.configure_engine(args)
        settings = args.additional_config["rtx_spark"]
        self.assertFalse(settings.keys() & legacy.keys())
        self.assertEqual(settings["target_attention_projections"],
                         {"input": "nvfp4", "output": "mxfp8", "backend": "humming"})
        self.assertEqual(settings["moe_verify_backend"], "csf")
        self.assertEqual(settings["hc_down_silu_tile"], 16)

    def test_legacy_kernel_keys_cannot_override_new_selections(self):
        for legacy, canonical in (
            ({"humming_attention": False}, {"target_attention_projections": {"output": "mxfp8"}}),
            ({"csf_moe_verify": True}, {"moe_verify_backend": "inherit"}),
            ({"hc_down_silu_tile16": True}, {"hc_down_silu_tile": 8}),
        ):
            with self.subTest(legacy=legacy), self.assertRaisesRegex(ValueError, "cannot be combined"):
                self.prepare(engine={"load_format": "mbx"}, optimizations=canonical, **legacy)

    def test_default_cache_selection_reaches_spawn_and_clears_for_other_configs(self):
        dual = {"dual_draft_cache": True, "target_attention_projections": {"input": "nvfp4"}}
        args = self.prepare(engine={"load_format": "mbx"}, draft_head2_basis=str(self.basis), **dual)
        self.assertTrue(qwen_dual_cache.enabled())
        self.assertTrue(self.spawn(args)["dual_draft_cache"])
        self.prepare()
        self.assertFalse(qwen_dual_cache.enabled())
        self.prepare(engine={"load_format": "mbx"}, optimizations=dual)
        runtime.prepare_engine_args(NS(model="unrelated", additional_config={}))
        self.assertFalse(qwen_dual_cache.enabled())
        self.assertNotIn(qwen_dual_cache._SPAWN_FLAG, os.environ)

    def test_ple_buffered_setting_preserves_environment_unless_explicit(self):
        self.prepare()
        self.assertNotIn("MBX_PLE_NVME_BUFFERED", os.environ)
        os.environ["MBX_PLE_NVME_BUFFERED"] = "1"
        self.prepare()
        self.assertEqual(os.environ["MBX_PLE_NVME_BUFFERED"], "1")
        for enabled, value in ((False, "0"), (True, "1")):
            args = self.prepare(optimizations={"ple_buffered": enabled})
            self.assertEqual(os.environ["MBX_PLE_NVME_BUFFERED"], value)
            self.assertEqual(args.additional_config["rtx_spark"]["ple_buffered"], enabled)

    def test_batched_draft_query_option_requires_packed_linears(self):
        self.assertFalse(qwen._validate_options({})["dflash2_fp8_batched_queries"])
        with self.assertRaisesRegex(ValueError, "requires dflash2_fp8_linears"):
            qwen._validate_options({"dflash2_fp8_batched_queries": True})
        options = {"dflash2_fp8_linears": True, "dflash2_fp8_batched_queries": True}
        self.assertTrue(qwen._validate_options({"optimizations": options})["dflash2_fp8_batched_queries"])

    def test_neural_depth_can_be_capped_below_proposal_width(self):
        self.prepare(draft_min_depth=5, draft_max_depth=7)
        policy = json.loads(Path(os.environ["MBX_DEPTH_CFG"]).read_bytes())
        self.assertEqual((policy["min"], policy["max"]), (5, 7))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.prepare(draft_min_depth=7, draft_max_depth=5)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.prepare(draft_max_depth=8)

    def test_environment_precedes_defaults_and_another_preparation_can_change_it(self):
        os.environ.update(MBX_DRAFT_HEAD2=str(self.basis), MBX_DRAFT_HEAD2_K="768",
                          MBX_DRAFT_HEAD2_SCORER="fp8")
        first = self.prepare()
        self.assertEqual(first.additional_config["rtx_spark"]["draft_head2_k"], 768)
        self.prepare(draft_head2_k=512)
        again = self.prepare()
        self.assertEqual(again.additional_config["rtx_spark"]["draft_head2_k"], 768)
        self.assertEqual(os.environ["MBX_DRAFT_HEAD2_K"], "768")

    def test_invalid_and_disabled_head2_settings_fail_before_initialization(self):
        cases = ({"draft_head2_k": 0}, {"draft_head2_k": True}, {"draft_head2_k": "512"},
                 {"draft_head2_basis": "missing.pt"}, {"draft_head2_scorer": "typo"},
                 {"draft_head2": False, "draft_head2_k": 512})
        for supplied in cases:
            args = NS(model="Qwen3.8-Flash-Next-FP4-Local", additional_config={"rtx_spark": supplied})
            with self.subTest(options=supplied), patch.object(bootstrap, "initialize") as initialize:
                with self.assertRaises((TypeError, ValueError)):
                    runtime.prepare_engine_args(args)
                initialize.assert_not_called()

    def test_real_spawn_reads_frozen_head2_and_preserved_external_policy(self):
        policy = self.directory / "depth.json"
        original = {"mode": "dynamic", "min": 2, "window": 96, "promote": [80, 70], "demote": [20, 10]}
        policy.write_text(json.dumps(original), encoding="utf-8")
        before = policy.read_bytes()
        os.environ["MBX_DEPTH_CFG"] = str(policy)
        args = self.prepare(draft_head2_basis=str(self.basis), draft_head2_k=1024,
                            draft_head2_scorer="fp8", draft_min_depth=3)
        result = self.spawn(args)
        self.assertEqual(result["head2"], {key: args.additional_config["rtx_spark"][key] for key in
            ("draft_head2_basis", "draft_head2_k", "draft_head2_scorer")})
        self.assertEqual(result["environment"], [str(self.basis.resolve()), "1024", "fp8"])
        self.assertEqual(result["policy"], dict(original, min=3))
        self.assertEqual(policy.read_bytes(), before)

    def test_real_spawn_opt_out_keeps_native_initialization_without_qwen_policy(self):
        args = NS(model="Qwen3.8-Flash-Next-FP4-Local",
                  additional_config={"rtx_spark": {"model": "none"}})
        runtime.prepare_engine_args(args)
        result = self.spawn(args)
        self.assertEqual(result, {"model": "none", "spawn": "spawn", "depth_disabled": True, "dual_draft_cache": False})
        self.assertNotIn("MBX_DEPTH_CFG", os.environ)

    def test_unreadable_or_nonobject_external_policy_is_not_silently_replaced(self):
        os.environ["MBX_DEPTH_CFG"] = str(self.directory / "missing.json")
        with self.assertRaises(FileNotFoundError):
            self.prepare(draft_min_depth=3)
        source = self.directory / "invalid.json"
        source.write_text("[]", encoding="utf-8")
        os.environ["MBX_DEPTH_CFG"] = str(source)
        with self.assertRaisesRegex(ValueError, "JSON object"):
            self.prepare(draft_min_depth=3)
        self.assertEqual(source.read_text(encoding="utf-8"), "[]")

    def test_nvfp4_storage_admits_other_geometries_and_preserves_known_baseline(self):
        self.assertEqual(core.expected_storage_bytes(248320, 2560), 357580804)
        self.assertEqual(core.expected_storage_bytes(128, 128), 9220)
        for shape in ((0, 128), (128, 0), (128, 127)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                core.expected_storage_bytes(*shape)

    def test_kernel_choices_reject_unreachable_shapes_and_execution_modes(self):
        projections = {"target_attention_projections": {"output": "mxfp8"}}
        humming = {"output": "mxfp8", "backend": "humming"}
        args = self.prepare(engine={"load_format": "mbx", "max_num_batched_tokens": 1},
                            target_attention_projections=humming)
        self.assertEqual(args.additional_config["rtx_spark"]["target_attention_projections"], humming)
        for engine, options, error in (
            ({"max_num_batched_tokens": 3}, projections, "max-num-batched-tokens"),
            ({"max_num_batched_tokens": 1}, {"target_attention_projections": dict(humming, input="nvfp4")},
             "target_attention_projections.input"),
            ({"enable_lora": True}, projections, "LoRA"),
            ({"pipeline_parallel_size": 1, "parallel_config": NS(pipeline_parallel_size=2)},
             projections, "PP1"),
            ({"model_config": NS(dtype="float16")}, {"hc_down_silu_tile": 16}, "bfloat16"),
            ({"model_config": NS(hf_text_config=NS(num_experts_per_tok=4))},
             {"moe_verify_backend": "csf"}, "num_experts_per_tok"),
        ):
            with self.subTest(engine=engine, options=options), self.assertRaisesRegex(ValueError, error):
                self.prepare(engine={"load_format": "mbx", **engine}, optimizations=options)
        with patch.dict(os.environ, {"VLLM_BATCH_INVARIANT": "1"}):
            with self.assertRaisesRegex(ValueError, "VLLM_BATCH_INVARIANT"):
                self.prepare(hc_down_silu_tile=16)
            self.assertEqual(self.prepare(hc_down_silu_tile=8).additional_config["rtx_spark"]["hc_down_silu_tile"], 8)

    def test_csf_accepts_auto_without_forcing_the_global_moe_backend(self):
        args = self.prepare(engine={"kernel_config": {"moe_backend": "auto"}},
                            moe_verify_backend="csf")
        self.assertEqual(args.kernel_config["moe_backend"], "auto")
        self.assertEqual(args.additional_config["rtx_spark"]["moe_verify_backend"], "csf")


if __name__ == "__main__":
    unittest.main()
