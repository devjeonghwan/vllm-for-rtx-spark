"""CPU contracts for changing the physical query geometry with one DFlash2 model."""
import ast
import importlib.util
import runpy
import sys
import unittest
from types import SimpleNamespace as NS, ModuleType
from unittest.mock import patch

from support import ROOT, SOURCE, SOURCE_REQUIRED
import dflash2_graph_test as graph


HELPER = "vllm._rtx_spark.recipes.qwen3_8_flash_next.dflash_query"
spec = importlib.util.spec_from_file_location(HELPER, ROOT / "src/recipes/qwen3_8_flash_next/dflash_query.py")
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


@unittest.skipUnless(SOURCE, SOURCE_REQUIRED)
class PhysicalQueryTests(unittest.TestCase):
    def setUp(self):
        config = ModuleType("vllm.config.compilation")
        config.CUDAGraphMode = graph.Mode
        self.modules = patch.dict(sys.modules, {HELPER: geometry, config.__name__: config})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_graph_managers_capture_one_exact_width_for_every_batch(self):
        # Use the real upstream candidate builder and dispatcher. Four long
        # requests and eight short requests have identical total row count.
        methods = graph.functions(SOURCE / graph.BUDGET_REL)
        class Manager:
            def __init__(self, config, device, mode, decode_query_len):
                self.vllm_config, self.cudagraph_mode = config, mode
                self.compilation_config = config.compilation_config
                self.decode_query_len = decode_query_len
                self.max_num_reqs = 16
                self._mbx_depth = None
                self._fixed_draft_query_width = True
                self.varlen_decode = False
                self.lora_capture_cases = [0]
                self._capture_descs, self._candidates = {}, {}
                self._maybe_ubatch_twin = lambda descriptor: None
                self._resolve_effective_loras = lambda count: count
                self._graphs_captured = True
                methods["_init_candidates"](self)
            def dispatch(self, b, n, width):
                return methods["dispatch"](self, b, n, width, 0)
        config = NS(speculative_config=NS(uses_dynamic_speculative_decoding=lambda: True, method="dflash"),
                    num_speculative_tokens=7, cache_config=NS(use_recoverssm=True),
                    compilation_config=NS(cudagraph_capture_sizes=range(4,129,4), max_cudagraph_capture_size=128))
        long = Manager(config, None, graph.Mode.DECODE_ONLY, 8)
        owner = NS(_native_batch_queries=True, _speculator_name="DFlash2", num_speculative_steps=7,
                   _scheduled_tail=True, max_num_reqs=16, device=None, vllm_config=config,
                   draft_watermarker=None, query_cudagraph_manager=long,
                   _draft_tail_active_steps=lambda b: 7 if b < 8 else 3)
        geometry.init_short_graphs(owner)
        short = owner._short_query_manager
        self.assertEqual(len(long._capture_descs[graph.Mode.FULL]),7)
        self.assertEqual(len(short._capture_descs[graph.Mode.FULL]),9)
        for b in range(1,17):
            manager, other, width, other_width = (long,short,8,4) if b<8 else (short,long,4,8)
            desc = manager.dispatch(b,b*width,width)
            self.assertEqual((desc.cg_mode,desc.num_reqs,desc.num_tokens,desc.uniform_token_count),
                             (graph.Mode.FULL,b,b*width,width))
            self.assertNotEqual(other.dispatch(b,b*other_width,other_width).cg_mode, graph.Mode.FULL)
        owner._sampled_c1_query = True
        owner.query_cudagraph_manager = Manager(config, None, graph.Mode.DECODE_ONLY, 8)
        geometry.init_short_graphs(owner)
        self.assertEqual(owner._short_query_manager.dispatch(1, 4, 4).cg_mode, graph.Mode.FULL)
        self.assertNotEqual(owner._short_query_manager.dispatch(2, 8, 4).cg_mode, graph.Mode.FULL)
        owner._adaptive_greedy_batches = True
        owner.query_cudagraph_manager = Manager(config, None, graph.Mode.DECODE_ONLY, 8)
        geometry.init_short_graphs(owner)
        for size in range(2, 8):
            for manager, rows in ((owner._short_query_manager, 4), (owner.query_cudagraph_manager, 8)):
                desc = manager.dispatch(size, size * rows, rows)
                self.assertEqual((desc.cg_mode, desc.num_reqs, desc.num_tokens), (graph.Mode.FULL, size, size * rows))
        for base, width in ((owner._short_query_manager, 4), (owner.query_cudagraph_manager, 8)):
            sampled = geometry.single_query_graphs(owner, base)
            self.assertEqual(len(sampled._capture_descs[graph.Mode.FULL]), 1)
            self.assertEqual(sampled.dispatch(1, width, width).cg_mode, graph.Mode.FULL)
            self.assertNotEqual(sampled.dispatch(2, 2 * width, width).cg_mode, graph.Mode.FULL)
        owner._deep_c16 = True
        owner.query_cudagraph_manager = Manager(config, None, graph.Mode.DECODE_ONLY, 8)
        geometry.init_short_graphs(owner)
        deep = owner._deep_query_manager
        self.assertEqual([(d.num_reqs, d.num_tokens, d.uniform_token_count)
                          for d in deep._capture_descs[graph.Mode.FULL]], [(16, 96, 6)])
        self.assertEqual(deep.dispatch(16, 96, 6).cg_mode, graph.Mode.FULL)

    def test_live_transition_shares_kv_and_q_and_uses_the_requested_convolution_span(self):
        tree = ast.parse((SOURCE/graph.TAIL_REL).read_text("utf8"))
        cls = next(n for n in tree.body if getattr(n,"name",None)=="DFlash2Speculator")
        methods = [n for n in cls.body if getattr(n,"name",None) in {"propose","_run_model","_draft_tail_active_steps"}]
        class Parent:
            def _run_model(self):
                return geometry.convolution_width.get() or 8
            def propose(self,batch,*args,**kw):
                return (self.num_query_per_req, self._draft_tail_active_steps(batch.num_reqs), self._run_model(),
                        self.draft_logits, self.draft_tokens, self._context_slot_mappings, self.candidate_sampler)
        cls = ast.ClassDef(name="Owner", bases=[ast.Name(id="Parent",ctx=ast.Load())],keywords=[],
                           body=methods,decorator_list=[])
        owner = graph.compile_source([cls],{"Parent":Parent,"CUDAGraphMode":NS(FULL="FULL")})["Owner"]()
        owner.num_speculative_steps, owner.num_query_per_req, owner.max_num_reqs = 7,8,16
        owner._speculator_name = "DFlash2"
        owner._native_batch_queries = owner._scheduled_tail = True
        owner._draft_tail_lookup = (0, *([7]*7), *([3]*9))
        owner.draft_logits, owner.draft_tokens, owner._context_slot_mappings, owner.candidate_sampler = shared = tuple(object() for _ in range(4))
        def manager(width):
            def dispatch(b,n,*,uniform_token_count,num_active_loras):
                self.assertEqual((n,uniform_token_count,num_active_loras),(b*width,width,0))
                return NS(cg_mode="FULL",num_reqs=b,num_tokens=n,uniform_token_count=width)
            return NS(_graphs_captured=True,dispatch=dispatch)
        owner.query_cudagraph_manager,owner._short_query_manager = manager(8),manager(4)
        for b in (1,7,8,16,9,7,12,1):
            k = 7 if b<8 else 3
            result=owner.propose(NS(num_reqs=b),*[None]*10,num_speculative_tokens=k)
            self.assertEqual(result,(k+1,k,k+1,*shared))
            self.assertIsNone(geometry.convolution_width.get())
            self.assertEqual(owner.num_speculative_steps,7)
        for kwargs in ({"dummy_run": True},{"is_profile":True},{"num_speculative_tokens":7}):
            options={"num_speculative_tokens":3,**kwargs}
            self.assertEqual(owner.propose(NS(num_reqs=16),*[None]*10,**options)[:3],(8,7,8))
        owner._sampled_c1_query = True
        owner._adaptive_greedy_batches = True
        for size in range(2, 8):
            for width in (7, 3):
                self.assertEqual(owner.propose(NS(num_reqs=size), *[None]*10, num_speculative_tokens=width),
                                 (width+1, width, width+1, *shared))
        for width in (7, 3, 3, 7):
            self.assertEqual(owner.propose(NS(num_reqs=1), *[None]*10, num_speculative_tokens=width),
                             (width+1, width, width+1, *shared))
        owner._deep_c16, owner._deep_query_manager = True, manager(6)
        for width in (3, 5, 3, 5):
            self.assertEqual(owner.propose(NS(num_reqs=16), *[None]*10, num_speculative_tokens=width),
                             (width+1, width, width+1, *shared))
        self.assertEqual(owner.propose(NS(num_reqs=15), *[None]*10, num_speculative_tokens=5)[:3], (8, 7, 8))

    def test_deep_target_preserves_explicit_single_request_k5_capture(self):
        path = SOURCE / graph.BUDGET_REL
        target = graph.manager(path, False, costs={"5": 60, "7": 64})
        target.vllm_config.additional_config["rtx_spark"]["dflash2_greedy_deep_c16"] = True
        target._capture_descs, target._candidates = {}, {}
        graph.functions(path)["_init_candidates"](target)
        full = target._capture_descs[graph.Mode.FULL]
        self.assertEqual({d.num_reqs for d in full if d.uniform_token_count == 6}, {1, 16})
        for n in (1, 16):
            desc = target.dispatch(n, 6*n, 6)
            self.assertEqual((desc.cg_mode, desc.num_reqs, desc.num_tokens), (graph.Mode.FULL, n, 6*n))


class SelectorAndSlotTests(unittest.TestCase):
    def test_sampled_full_head_requires_effective_32_candidate_selector(self):
        runpy.run_path(str(ROOT / "scripts/load_source_package.py"))["load"]()
        from _rtx_spark.recipes.qwen3_8_flash_next import _validate_options, validate

        options = {"dual_draft_cache": True, "target_attention_projections": {"input": "nvfp4"},
                   "dflash2_sampled_c1_head": "full"}
        with self.assertRaisesRegex(ValueError, "dflash2_selector_top_k: 32"):
            _validate_options(dict(options, dflash2_selector_top_k=16))
        checkpoint = NS(architectures=["DFlash2DraftModel"], dflash_config={"selector_top_k": 16})
        parallel = NS(**dict.fromkeys(("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
                                       "prefill_context_parallel_size", "decode_context_parallel_size"), 1))
        config = NS(load_format="mbx", parallel_config=parallel,
                    model_config=NS(hf_config=NS(architectures=["Qwen4ExpForConditionalGeneration"])),
                    speculative_config=NS(method="dflash", draft_model_config=NS(hf_config=checkpoint)))
        with self.assertRaisesRegex(ValueError, "dflash2_selector_top_k: 32"):
            validate(config, options)
        validate(config, dict(options, dflash2_selector_top_k=32))
        checkpoint.dflash_config["selector_top_k"] = 32
        validate(config, options)

    def test_single_sampled_head_uses_live_slot_only_on_decode(self):
        rows = [0.0, 0.7]
        batch = NS(num_reqs=1, has_prefill=False, idx_mapping_np=[1])
        owner = NS(_sampled_long_graphs=object(), _sampled_short_graphs=object(),
                   _use_original_head=False, query_cudagraph_manager=object(), draft_logits=object())
        full = geometry.sampled_head_query(owner, owner, batch, rows)
        self.assertTrue(full._use_original_head)
        self.assertIs(full.query_cudagraph_manager, owner._sampled_long_graphs)
        self.assertIs(full.draft_logits, owner.draft_logits)
        self.assertFalse(owner._use_original_head)
        short = NS()
        self.assertIs(geometry.sampled_head_query(owner, short, batch, rows), short)
        self.assertIs(short.query_cudagraph_manager, owner._sampled_short_graphs)
        for size, prefill, slot in ((1, True, 1), (2, False, 1), (1, False, -1), (1, False, 2)):
            skipped = NS(num_reqs=size, has_prefill=prefill, idx_mapping_np=[slot])
            self.assertIs(geometry.sampled_head_query(owner, owner, skipped, rows), owner)
        rows[1] = 0.0
        self.assertIs(geometry.sampled_head_query(owner, owner, batch, rows), owner)

    def test_selector_and_realized_cache_width_share_configuration(self):
        config = NS(additional_config={"rtx_spark": {}})
        checkpoint = {"selector_top_k": 16, "other_top_k": 8}
        self.assertEqual(geometry.selector_width(config, checkpoint, "selector_top_k"), 16)
        config.additional_config["rtx_spark"]["dflash2_selector_top_k"] = 32
        self.assertEqual(geometry.selector_width(config, checkpoint, "selector_top_k"), 32)
        self.assertEqual(geometry.selector_width(config, checkpoint, "other_top_k"), 8)
        self.assertEqual(checkpoint["selector_top_k"], 16)

    def test_slot_reuse_and_batch_reorder(self):
        slots = [None] * 16
        first = NS(req_ids=["a", "b"], idx_mapping_np=[8, 1])
        geometry.record_query_width(slots, first, 7)
        geometry.record_query_width(slots, NS(req_ids=["b"], idx_mapping_np=[1]), 3)
        reused = NS(req_ids=["b", "a", "c", "padding"], idx_mapping_np=[1, 8, 3, -1])
        self.assertEqual(geometry.previous_query_widths(slots, reused), [3, 7, 0, 0])
        self.assertEqual(geometry.previous_query_widths(slots, NS(req_ids=["new"], idx_mapping_np=[8])), [0])

if __name__=="__main__":
    unittest.main()
