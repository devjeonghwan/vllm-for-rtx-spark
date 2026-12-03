import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class GrammarMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("masked_head", root / "src/recipes/qwen3_8_flash_next/masked_head.py")
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            spec.loader.exec_module(cls.module)

    def test_uses_union_across_verification_rows(self):
        masks = np.zeros((4, 248320 // 32), dtype=np.int32)
        masks[0, :256] = -1
        masks[1, 256:512] = -(2**31)
        masks[2] = masks[0]
        self.assertTrue(self.module.sparse_mask(masks, 4))
        masks[3, 512] = 1
        self.assertFalse(self.module.sparse_mask(masks, 4))

    def test_requires_original_layout_and_supported_query_geometry(self):
        width = 248320 // 32
        for rows in (2, 4, 8):
            masks = np.zeros((rows, width), np.int32)
            self.assertTrue(self.module.sparse_mask(masks, rows))
            self.assertFalse(self.module.sparse_mask(masks, rows * 2))
            self.assertFalse(self.module.sparse_mask(masks[:, ::-1], rows))
            self.assertFalse(self.module.sparse_mask(masks.astype(np.int64), rows))
        self.assertFalse(self.module.sparse_mask(np.zeros((3, width), np.int32), 3))
        self.assertFalse(self.module.sparse_mask(None, 4))
