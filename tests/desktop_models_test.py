"""Desktop model library: pinned resources, offline reuse and partial downloads."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_monitor import models
QWEN_DEFAULT = "qwen3.8-flash-next/gpu-96gb-dflash2-mtp.yaml"
QWEN_FAST = "qwen3.8-flash-next/gpu-96gb-fast-mtp.yaml"
QWEN_PERF = "qwen3.8-flash-next/gpu-96gb-dflash2-mtp-performance.yaml"
GEMMA = "gemma4-12b-fp8/text.yaml"


class ModelLibraryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        storage = patch.object(models, "DEFAULT_STORAGE", self.temp / "models")
        storage.start()
        self.addCleanup(storage.stop)
        self.configs = self.temp / "configs"
        shutil.copytree(ROOT / "configs", self.configs)
        self.models = models.Models(self.configs, self.temp / "settings")
        self.models.hf_cache = self.temp / "external-hub"
        for repo, asset in self.models.weights.items():
            asset["files"] = {"config.json": len(self.config(repo)), "tensors/one.safetensors": 12}
        self.draft = self.models._presets[QWEN_DEFAULT]["draft_repo"]

    @staticmethod
    def config(repo):
        return json.dumps({"model_type": models.MODEL_TYPES.get(repo, "draft")}).encode()

    def materialize(self, repo, hub=None, path=None):
        data = self.models.weights[repo]
        if not path:
            path = models._snapshot(hub or self.models.hf_cache, repo, data["revision"])
        for name, size in data["files"].items():
            file = path / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(self.config(repo) if name == "config.json" else b"x" * size)
        return path

    def test_model_download_plan_and_shared_import_survive_restart(self):
        self.assertEqual(self.models.profiles()[0]["id"], QWEN_DEFAULT)
        target_size = sum(self.models.weights[models.QWEN]["files"].values())
        draft_size = sum(self.models.weights[self.draft]["files"].values())
        self.assertEqual(self.models.status(QWEN_DEFAULT)["download_bytes"], target_size + draft_size)
        target = self.materialize(models.QWEN, path=self.temp / "my local model")
        self.models.import_model(QWEN_DEFAULT, target)
        draft = self.models.status(QWEN_PERF)
        self.assertEqual(draft["missing"], [self.draft])
        self.assertEqual(draft["download_bytes"], draft_size)
        self.assertEqual(draft["model_path"], str(target))
        self.assertTrue(self.models.status(QWEN_FAST)["ready"])
        self.assertEqual(self.models.status(GEMMA)["missing"], [models.GEMMA])
        restored = models.Models(self.configs, self.models.data_dir)
        restored.weights = self.models.weights
        restored.hf_cache = self.models.hf_cache
        self.assertEqual(restored.launch(QWEN_FAST)[0], str(target))

    def test_wrong_size_or_missing_shard_prevents_import(self):
        target = self.materialize(models.QWEN, path=self.temp / "import")
        (target / "tensors/one.safetensors").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "one.safetensors"):
            self.models.import_model(QWEN_FAST, target)
        self.assertFalse(self.models.settings_path.exists())

    def test_wrong_model_config_prevents_import(self):
        target = self.materialize(models.QWEN, path=self.temp / "import")
        (target / "config.json").write_bytes(self.config(models.QWEN).replace(b"qwen4_exp", b"wrongtype"))
        with self.assertRaisesRegex(ValueError, "does not contain"):
            self.models.import_model(QWEN_FAST, target)

    def test_launch_uses_original_yaml_local_target_and_offline_draft_cache(self):
        target = self.materialize(models.QWEN)
        self.models.set_root(self.temp / "selected volume")
        self.materialize(self.draft, self.models.root)
        path, config, env = self.models.launch(QWEN_DEFAULT)
        self.assertEqual((path, Path(config)), (str(target), self.configs / QWEN_DEFAULT))
        self.assertEqual(env["HF_HUB_CACHE"], str(self.models.root))
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(Path(env["MBX_PLE_NVME_DIR"]), self.models.ple_dir)
        with patch.object(models, "_run_download") as worker:
            self.models.download(QWEN_PERF, threading.Event(), self.fail)
            worker.assert_not_called()

    def test_missing_default_storage_is_created_for_download(self):
        self.assertFalse(self.models.root.exists())
        def finish(plan, cancel, progress):
            self.assertTrue(self.models.root.is_dir())
            self.assertEqual(Path(plan[0]["cache"]), self.models.root)
            self.assertEqual(Path(plan[0]["directory"]),
                             self.materialize(models.GEMMA, self.models.root))
        with patch.object(models, "_run_download", side_effect=finish):
            self.assertTrue(self.models.download(GEMMA, threading.Event(), self.fail)["ready"])

    def test_reuses_both_previous_storage_layouts(self):
        previous_default = self.models.data_dir / "models" / "hub"
        target = self.materialize(models.QWEN, previous_default)
        self.models.set_root(self.temp / "selected volume")
        previous_custom = self.models.root / "hub"
        self.materialize(self.draft, previous_custom)
        path, _, env = self.models.launch(QWEN_DEFAULT)
        self.assertEqual(path, str(target))
        self.assertEqual(Path(env["HF_HUB_CACHE"]), previous_custom)
        self.assertEqual(Path(env["MBX_PLE_NVME_DIR"]), self.models.root / "ple-nvme")

    def test_partial_download_retries_only_missing_files(self):
        self.materialize(models.QWEN)
        draft = self.materialize(self.draft, self.models.root)
        (draft / "tensors/one.safetensors").write_bytes(b"x")
        self.assertEqual(self.models.status(QWEN_DEFAULT)["download_bytes"], 12)
        def finish(plan, cancel, progress):
            self.assertEqual(len(plan), 1)
            self.assertEqual(plan[0]["files"], {"tensors/one.safetensors": 12})
            self.materialize(self.draft, self.models.root)
        with patch.object(models, "_run_download", side_effect=finish):
            self.assertTrue(self.models.download(QWEN_DEFAULT, threading.Event(), self.fail)["ready"])

    def test_insufficient_space_includes_qwen_ple_only(self):
        with patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=100)):
            with patch.object(models, "_run_download") as worker:
                with self.assertRaisesRegex(OSError, "free"):
                    self.models.download(QWEN_DEFAULT, threading.Event(), self.fail)
                worker.assert_not_called()
            self.materialize(models.GEMMA)
            self.assertEqual(self.models.launch(GEMMA)[2], {"HF_HUB_OFFLINE": "1"})

    def test_ple_reuse_requires_matching_tag_and_complete_extent(self):
        target = self.temp / "target"
        target.mkdir()
        cache = self.models.data_dir / "ple-nvme"
        cache.mkdir(parents=True)
        names = ["test.ngram_embedding.shard_0.weight", "test.ngram_embedding.shard_0.weight_scale"]
        file = target / "shard.safetensors"
        (target / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {key: file.name for key in names}}), encoding="utf-8")
        header = json.dumps({names[0]: {"shape": [2, 4], "data_offsets": [0, 8]},
                             names[1]: {"shape": [2, 1], "data_offsets": [8, 10]}}).encode()
        file.write_bytes(struct.pack("<Q", len(header)) + header + bytes(10))
        stat = file.stat()
        tag = hashlib.sha1(json.dumps([os.path.realpath(target),
            [file.name, 8 + len(header), 2, 4, stat.st_size, stat.st_mtime_ns],
            [file.name, 16 + len(header), 2, 1, stat.st_size, stat.st_mtime_ns]]).encode()).hexdigest()[:12]
        (cache / "map-000000000000").write_bytes(bytes(4096))
        self.assertIsNone(models._existing_ple_map(target, cache))
        key = cache / ("map-" + tag)
        key.write_bytes(bytes(10))
        self.assertIsNone(models._existing_ple_map(target, cache))
        self.models._reuse_legacy_ple_map(target)
        self.assertFalse(self.models.ple_dir.exists())
        key.write_bytes(bytes(4096))
        self.assertEqual(models._existing_ple_map(target, cache), key)
        self.models._reuse_legacy_ple_map(target)
        self.assertTrue((self.models.ple_dir / key.name).samefile(key))
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
        self.assertIsNone(models._existing_ple_map(target, cache))

    def test_status_available_when_storage_missing(self):
        with patch.object(shutil, "disk_usage", side_effect=FileNotFoundError):
            status = self.models.status(QWEN_DEFAULT)
            self.assertIn("Storage unavailable", status["status"])
            self.assertIsNone(status["free_bytes"])

    def test_incompatible_transport_yamls_can_be_displayed_but_cannot_start(self):
        import yaml
        original = yaml.safe_load((self.configs / QWEN_FAST).read_text(encoding="utf-8"))
        for key, value in (("host", "example.com"), ("port", "bad"), ("port", 65536),
                           ("ssl_certfile", "cert.pem"), ("api-server-count", 2), ("headless", True)):
            with self.subTest(key=key, value=value):
                path = self.configs / "transport.yml"
                path.write_text(yaml.safe_dump({**original, key: value}), encoding="utf-8")
                profile = next(p for p in self.models.profiles() if p["id"] == "transport.yml")
                self.assertTrue(profile["problem"])
                self.assertFalse(self.models.status("transport.yml")["ready"])
                with self.assertRaises(ValueError):
                    self.models.launch("transport.yml")

    def test_compatible_new_yaml_discovered_and_unsafe_selection_rejected(self):
        extra = self.configs / "custom.yml"
        shutil.copyfile(self.configs / QWEN_FAST, extra)
        (self.configs / "broken.yaml").write_text("invalid: [", encoding="utf-8")
        self.assertIn("custom.yml", [p["id"] for p in self.models.profiles()])
        self.assertEqual(self.models.status("custom.yml")["missing"], [models.QWEN])
        with self.assertRaisesRegex(ValueError, "Select"):
            self.models.status("../outside.yaml")

    def test_cancel_before_start_never_creates_downloader(self):
        cancel = threading.Event()
        cancel.set()
        with patch.object(models.subprocess, "Popen") as process:
            with self.assertRaises(InterruptedError):
                models._run_download([], cancel, self.fail)
            process.assert_not_called()

    def test_blocked_http_transfer_cancels_and_cleans_staging(self):
        cancel, received, release = threading.Event(), threading.Event(), threading.Event()
        class Handler(BaseHTTPRequestHandler):
            def do_HEAD(self):
                received.set()
                cancel.set()
                release.wait(8)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            asset = self.models._asset(self.draft, True)
            plan = [{"repo": self.draft, "revision": asset["revision"], "cache": str(self.temp),
                     "directory": str(asset["path"]), "files": {"config.json": 1236}}]
            try:
                env = {"HF_ENDPOINT": f"http://127.0.0.1:{http.server_port}", "HF_HUB_OFFLINE": "0",
                       "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}
                with patch.dict(os.environ, env), self.assertRaises(InterruptedError):
                    models._run_download(plan, cancel, lambda *args: None)
                self.assertTrue(received.is_set())
                self.assertFalse(list(self.temp.glob(".download-*")))
            finally:
                release.set()
                http.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
