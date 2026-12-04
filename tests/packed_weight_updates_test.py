"""CPU entry-point checks for hot reloads of captured post-load projections."""

import __future__
import ast
from contextlib import nullcontext
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace as NS, MethodType
import unittest
from unittest.mock import Mock, patch

from support import source_path


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark.recipes.qwen3_8_flash_next import weight_updates


def entry(file, name, scope, owner=None):
    path = source_path(f"vllm/{file}.py")
    nodes = ast.parse(path.read_text(encoding="utf-8")).body
    if owner:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner).body
    definition = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[definition], type_ignores=[])
    definitions = {}
    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), scope, definitions)
    return definitions[name]


class Parameter:
    device, is_meta = "cpu", False

    def __init__(self, storage):
        self.storage = storage
        self.copy_ = Mock()

    def numel(self):
        return 3

    def untyped_storage(self):
        return NS(data_ptr=lambda: self.storage)


class Model:
    def __init__(self, ptr=1, option=None):
        self.weight = Parameter(ptr)
        if option:
            self._rtx_static_weight_projection = option

    def modules(self):
        return [self]

    def parameters(self, recurse=True):
        return [self.weight]

    def named_parameters(self):
        return [("weight", self.weight)]


class WeightUpdateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(sys.modules, {
            "vllm._rtx_spark.recipes.qwen3_8_flash_next.weight_updates": weight_updates,
        }))

    def test_both_runners_reject_disk_checkpoint_and_packed_iterator_before_mutation(self):
        scope = {"logger": Mock(), "time": time,
                 "get_parameter_for_reload": lambda model, name: model.weight}
        reload = entry("model_executor/model_loader/reload/inplace", "reload_weights", scope)
        for path in ("v1/worker/gpu/model_runner", "v1/worker/gpu_model_runner"):
            run = entry(path, "reload_weights", {"reload_weights": reload}, "GPUModelRunner")
            model = Model(option="target_attention_projections.input")
            cfg = NS(model_config=NS(model="old", quantization="modelopt"), load_config=None, lora_config=None)
            runner = NS(vllm_config=cfg, get_model=lambda: model, _rtx_gdn_pipeline=None,
                        reset_lora_state=Mock(), reset_encoder_cache=Mock(), reset_mm_cache=Mock())
            start_iter = Mock()
            def weights():
                start_iter()
                yield "weight", "new"
            for args in ((None, "new_path", True), (weights(), None, True), (weights(), None, False)):
                with self.subTest(path=path, checkpoint=args[2]), self.assertRaisesRegex(
                        RuntimeError, "target_attention_projections.input.*restart"):
                    run(runner, *args)
                self.assertEqual(cfg.model_config.model, "old")
                model.weight.copy_.assert_not_called()
                start_iter.assert_not_called()
                runner.reset_lora_state.assert_not_called()
            del model._rtx_static_weight_projection
            run(runner, weights(), None, False)
            model.weight.copy_.assert_called_once_with("new")
            runner.reset_lora_state.assert_called_once()

    def test_streamed_sessions_check_before_retarget_and_preserve_independent_updates(self):
        scope = {"set_current_vllm_config": lambda _: nullcontext()}
        path = "v1/worker/gpu_worker"
        start = entry(path, "_start_weight_update", scope, "Worker")
        target_start = entry(path, "start_weight_update", scope, "Worker")
        draft_start = entry(path, "start_draft_weight_update", scope, "Worker")
        target = Model(1, "target_attention_projections.output")
        draft = Model(2)
        engine = Mock(supports_draft_weight_update=True)
        worker = NS(vllm_config=None, get_model=lambda: target, get_draft_model=lambda: draft,
                    _weight_update_active=False, _check_weight_transfer_engine=Mock(),
                    weight_transfer_engine=engine, _set_draft_weight_update_target=Mock())
        worker._start_weight_update = MethodType(start, worker)
        with self.assertRaisesRegex(RuntimeError, "target_attention_projections.output"):
            target_start(worker)
        draft.weight.storage = 1  # Distinct module and Parameter, aliased target storage.
        with self.assertRaisesRegex(RuntimeError, "target_attention_projections.output"):
            draft_start(worker)
        draft.weight.storage = 2
        draft._rtx_static_weight_projection = "dflash2_fp8_linears"
        with self.assertRaisesRegex(RuntimeError, "dflash2_fp8_linears"):
            draft_start(worker)
        engine.start_weight_update.assert_not_called()
        worker._set_draft_weight_update_target.assert_not_called()
        self.assertFalse(worker._weight_update_active)
        del draft._rtx_static_weight_projection
        draft_start(worker)
        engine.start_weight_update.assert_called_once()
        worker._set_draft_weight_update_target.assert_called_once()
        self.assertTrue(worker._weight_update_active)


if __name__ == "__main__":
    unittest.main()
