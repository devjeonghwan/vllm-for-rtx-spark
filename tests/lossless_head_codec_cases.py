"""Exercise BF16 plane encoding independently of GPU runtime and kernel arithmetic."""

import importlib.util
from pathlib import Path
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("requires PyTorch")
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("codec", ROOT / "src/recipes/qwen3_8_flash_next/head_codec.py")
codec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codec)


def decode(planes, shape):
    mant, nib, tags, raw = planes
    sm = mant.view(-1, 64).int()
    low = nib.view(-1, 32).int()
    tags = tags.flatten()
    normal = torch.stack((low & 15, low >> 4), dim=-1).reshape(-1, 64) + tags[:, None]
    unusual = tags >= 256
    normal[unusual] = raw[(tags[unusual] - 256).long()].int()
    return (((sm & 128) << 8) | (normal << 7) | (sm & 127)).to(torch.int16).reshape(shape)


class HeadCodecTests(unittest.TestCase):
    def test_every_bf16_pattern(self):
        all_bits = torch.arange(65536, dtype=torch.int32).short()
        # Include compact and exception vectors, with exceptions on both sides
        # of each chunk boundary and across multiple rows in the packed table.
        g = torch.Generator().manual_seed(41)
        both = torch.cat([all_bits, all_bits[torch.randperm(65536, generator=g)]]).view(256, 512)
        planes, unusual = codec.pack(both.view(torch.bfloat16), torch, chunk_rows=7)
        self.assertTrue(unusual)
        self.assertTrue((planes[2] < 256).any())
        self.assertTrue((planes[2] >= 256).any())
        self.assertTrue(torch.equal(decode(planes, both.shape), both))

    def test_positive_negative_zero_and_ordinary_values(self):
        bits = (
            torch.tensor([0x0080, 0x3F80, -0x4080, 0, -32768, 0x7F7F, -129, 0x3F00], dtype=torch.int16)
            .repeat(8)
            .view(1, 64)
        )
        planes, unusual = codec.pack(bits.view(torch.bfloat16), torch, chunk_rows=1)
        self.assertFalse(unusual)
        self.assertTrue(torch.equal(decode(planes, bits.shape), bits))

    def test_no_exceptions_and_partial_last_chunk(self):
        data = torch.ones(3, 128, dtype=torch.bfloat16)
        planes, unusual = codec.pack(data, torch, chunk_rows=2)
        self.assertFalse(unusual)
        self.assertTrue((planes[2] == 127).all())
        self.assertEqual(tuple(planes[3].shape), (1, 64))
        self.assertTrue(torch.equal(decode(planes, data.shape), data.view(torch.int16)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
