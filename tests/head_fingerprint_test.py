"""Cross-check ordered SHA-256 leaves independently of the CUDA implementation."""
import hashlib
import os
from pathlib import Path
import random
import runpy
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark.recipes.qwen3_8_flash_next import dflash_nvfp4_head as adapter, head_fingerprint as fingerprint


def reference(data):
    leaves = b"".join(hashlib.sha256(data[pos:pos+4096]).digest() for pos in range(0, len(data), 4096))
    return hashlib.sha256(b"RTX-QWEN-HEAD-SHA256-4096-V1\x00" + struct.pack("<Q", len(data)) + leaves).hexdigest()


class HeadFingerprintTests(unittest.TestCase):
    def test_length_order_and_algorithm_identity(self):
        x, y = hashlib.sha256(b"a"*4096).digest(), hashlib.sha256(b"b"*4096).digest()
        root = fingerprint.reduce_leaves(8192, x+y)
        self.assertEqual(root, reference(b"a"*4096 + b"b"*4096))
        self.assertNotEqual(root, fingerprint.reduce_leaves(8192, y+x))
        self.assertNotEqual(root, fingerprint.reduce_leaves(8191, x+y))
        for size, leaves in [(0, b""), (4097, x)]:
            with self.assertRaises(ValueError):
                fingerprint.reduce_leaves(size, leaves)

    def test_linear_fallback_and_native_failure(self):
        weight = SimpleNamespace(numel=lambda: 10, element_size=lambda: 2)
        with patch.object(adapter, "hash_weight", return_value={"sha256":"linear checksum"}) as standard:
            self.assertEqual(adapter._content_identity(weight, False), {
                "sha256":"linear checksum", "algorithm":"sha256", "digest":"linear checksum", "bytes":20})
            with patch.object(fingerprint, "supported", return_value=False):
                self.assertEqual(adapter._content_identity(weight, True)["algorithm"], "sha256")
            with patch.object(fingerprint, "supported", return_value=True), \
                    patch.object(fingerprint, "digest_weight", side_effect=RuntimeError("CUDA failure")):
                with self.assertRaisesRegex(RuntimeError, "CUDA failure"):
                    adapter._content_identity(weight, True)
            self.assertEqual(standard.call_count, 2)

    @unittest.skipUnless(os.environ.get("RTX_SPARK_TEST_CUDA") == "1", "opt-in CUDA leaf parity")
    def test_native_padding_and_in_place_mutation(self):
        import torch

        rng = random.Random(137)
        for size in [1, 3, 55, 56, 57, 63, 64, 65, 4095, 4096, 4097, 8192+56]:
            with self.subTest(size=size):
                original = bytearray(rng.randbytes(size))
                gpu = torch.frombuffer(original, dtype=torch.uint8).cuda()
                before = fingerprint.digest_weight(gpu)
                self.assertEqual(before["algorithm"], "sha256-tree-4096-v1")
                self.assertEqual(before["digest"], reference(original))
                self.assertNotIn("sha256", before)
                gpu[-1] = original[-1] ^ 1
                self.assertNotEqual(fingerprint.digest_weight(gpu)["digest"], before["digest"])
                gpu[-1] = original[-1]
                self.assertEqual(fingerprint.digest_weight(gpu), before)
