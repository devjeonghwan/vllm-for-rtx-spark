"""Check staged expert weights against the original MBX checkpoint iterator."""

import json
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark.recipes.qwen3_8_flash_next.helpers import expert_reader, loader_core
from _rtx_spark.recipes.qwen3_8_flash_next.helpers.loader_core import CSFCheckpoint, iterate_original


class ExpertReaderTest(unittest.TestCase):
    def test_thread_count_defaults_only_for_the_multithread_iterator(self):
        class DefaultLoader:
            DEFAULT_NUM_THREADS = 4
            local_expert_ids = None

            def __init__(self, config):
                self.load_config = config

            def _get_weights_iterator(self, source):
                options = self.load_config.model_loader_extra_config
                if options["enable_multithread_load"]:
                    return multi_thread_safetensors_weights_iterator(
                        [], False, max_workers=options.get("num_threads", self.DEFAULT_NUM_THREADS))
                return safetensors_weights_iterator([], False)

        source = SimpleNamespace(model_or_path=".", subfolder=None, is_unused_weight=None)
        for enabled, workers in ((False, 0), (True, 4)):
            config = SimpleNamespace(safetensors_load_strategy=None, model_loader_extra_config={
                "enable_multithread_load": enabled, "num_threads": None})
            loader = loader_core.make_loader_class(DefaultLoader)(config)
            with patch.object(loader_core, "CSFCheckpoint") as checkpoint, patch.object(
                    loader_core, "iterate_original", return_value=()) as iterator:
                checkpoint.return_value.__enter__.return_value.stats = {}
                list(loader._get_weights_iterator(source))
                self.assertEqual(iterator.call_args.kwargs["workers"], workers)

    def test_order_views_scales_selection_and_ple_survive_batch_reuse(self):
        import torch
        from safetensors.torch import save_file

        prefix = "model.layers.0.mlp.experts"
        weights = {}
        for expert in range(4):
            proj = f"{prefix}.{expert}.up_proj"
            weights[proj + ".weight"] = torch.full((16, 16), expert, dtype=torch.uint8)
            weights[proj + expert_reader.FIXED] = torch.full((1, 32), expert, dtype=torch.uint8)
            exceptions = [] if expert % 2 else [0xFC000001]
            weights[proj + expert_reader.EXCEPTIONS] = torch.tensor(exceptions, dtype=torch.uint32)
            weights[proj + ".weight_scale_2"] = torch.tensor(1.0 + expert)
        ple = "model.ple_embedding.ngram_embedding.shard_0.weight"
        weights[ple] = torch.arange(15)
        weights["model.norm.weight"] = torch.tensor([0.25])
        omitted = prefix + ".2.up_proj.weight"
        other = prefix + ".1.up_proj" + expert_reader.EXCEPTIONS
        # Deliberately keep one exception plane in another shard.
        index = {name: "b.safetensors" if name == other else "a.safetensors" for name in weights}
        config = {"quantization_config": {"quantized_layers": {
            prefix: {"quant_algo": "NVFP4", "weight_scale_encoding": "csf", "group_size": 16},
        }}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for filename in set(index.values()):
                save_file({name: value for name, value in weights.items() if index[name] == filename},
                          str(root / filename))
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            (root / "config.json").write_text(json.dumps(config))
            with CSFCheckpoint(root) as checkpoint, patch.object(expert_reader, "STAGING_BYTES", 400):
                files = sorted(checkpoint._paths.values())
                def read(workers):
                    return list(iterate_original(checkpoint, files, selected=lambda n: n != omitted,
                                                 workers=workers, device="cpu"))
                original = read(0)
                staged = read(4)
                self.assertGreater(checkpoint.stats["expert_batches"], 1)
                self.assertNotIn(omitted, dict(staged))
                self.assertTrue(dict(staged)[ple].is_meta)
                for (name, value), (actual_name, actual) in zip(original, staged, strict=True):
                    self.assertEqual(name, actual_name)
                    self.assertEqual((value.dtype, value.shape), (actual.dtype, actual.shape))
                    if not value.is_meta:
                        self.assertTrue(torch.equal(value.reshape(-1).view(torch.uint8),
                                                    actual.reshape(-1).view(torch.uint8)), name)
