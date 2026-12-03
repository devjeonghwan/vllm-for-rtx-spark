"""Bounded Windows loader decodes the original codec-0 bytes on CPU."""
import random
import runpy
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(ROOT / "scripts/load_source_package.py")["load"]()
from _rtx_spark.recipes.qwen3_8_flash_next.helpers.csf_codec import (
    _native_cpu_decoder,
    decode_csf_byte_window,
    decode_csf_cpu,
)


class CsfCpuDecoderTests(unittest.TestCase):
    def test_packaged_arm64_decoder_matches_original_and_rejects_invalid_positions(self):
        import ctypes

        native = _native_cpu_decoder()
        if native is None:
            self.skipTest("ARM64 Windows decoder")
        rng = random.Random(501)
        for rows, columns in ((16, 2), (32, 30), (48, 32), (16, 34), (640, 160), (2560, 40)):
            with self.subTest(rows=rows, columns=columns):
                fixed = b''.join(bytes(rng.choices(range(241), k=16)) + rng.randbytes(16 * columns // 2)
                                 for _ in range(rows // 16))
                exceptions = struct.pack('<II', 0xff000000, (rows * columns - 1) | (0xbf << 24))
                output = (ctypes.c_ubyte * (rows * columns))()
                self.assertEqual(native(fixed, len(fixed), exceptions, len(exceptions),
                                        rows, columns, output, len(output)), 0)
                self.assertEqual(bytes(output), decode_csf_byte_window(fixed, exceptions, rows, columns))
                for exc in (struct.pack('<II', 1, 1), struct.pack('<I', len(output))):
                    self.assertEqual(native(fixed, len(fixed), exc, len(exc), rows, columns, output,
                                            len(output)), 3)
                self.assertEqual(native(b'\xff' + fixed[1:], len(fixed), None, 0,
                                        rows, columns, output, len(output)), 2)
                self.assertEqual(native(fixed, len(fixed), None, 0,
                                        rows, columns, output, len(output) - 1), 1)

    def test_multiple_slabs_and_exception_bytes(self):
        rng = random.Random(973)
        for rows, columns in ((16, 2), (48, 40), (640, 160), (2560, 40)):
            fixed = bytearray()
            for _ in range(rows // 16):
                fixed.extend(rng.choices(range(241), k=16))
                fixed.extend(rng.randbytes(16 * columns // 2))
            for indices in ([], [0, rows * columns - 1], sorted(rng.sample(range(rows * columns), 12))):
                exceptions = b''.join(struct.pack('<I', index | rng.randrange(256) << 24)
                                      for index in indices)
                with self.subTest(rows=rows, columns=columns, indices=indices):
                    expected = decode_csf_byte_window(fixed, exceptions, rows, columns)
                    result = decode_csf_cpu(memoryview(fixed), memoryview(exceptions), rows, columns)
                    self.assertEqual(expected, result.tobytes())
                    self.assertTrue(result.flags.owndata)
                    self.assertTrue(result.flags.c_contiguous)

    def test_malformed_extents_bases_and_exception_order(self):
        malformed = (
            (b'', b'', 0, 2), (b'', b'', 17, 2), (b'', b'', 16, 3),
            (b'', b'', 1 << 24, 2), (bytes(31), b'', 16, 2),
            (bytes(32), b'x', 16, 2), (bytes([241]) + bytes(31), b'', 16, 2),
            (bytes(32), struct.pack('<I', 32), 16, 2),
            (bytes(32), struct.pack('<II', 3, 3), 16, 2),
            (bytes(32), struct.pack('<II', 32, 1), 16, 2),
        )
        for args in malformed:
            with self.subTest(args=args):
                for decoder in (decode_csf_byte_window, decode_csf_cpu):
                    with self.assertRaises(ValueError):
                        decoder(*args)
