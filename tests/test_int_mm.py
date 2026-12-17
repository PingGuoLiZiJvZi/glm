"""CPU SDOT compared element-wise to signed integer reference products."""
from pathlib import Path
import unittest

import torch

from glm_mega.int_mm import int_mm


@unittest.skipUnless((Path(__file__).resolve().parents[1] / "build/libglm_int_mm.so").is_file(),
                     "build CPU SDOT with ./cpu.sh bash cpu/build.sh")
class IntMMTest(unittest.TestCase):
    def test_tiles(self):
        gen = torch.Generator().manual_seed(5300)
        for m in (0, 1, 2, 3, 4, 5, 8, 9, 129):
            with self.subTest(m=m):
                x = torch.randint(-128, 128, (m, 545), generator=gen, dtype=torch.int8)[:, 1:]
                w = torch.randint(-128, 128, (40, 544), generator=gen, dtype=torch.int8)
                actual = int_mm(x, w.T if m % 2 else w.T.contiguous())
                self.assertEqual(actual.dtype, torch.int32)
                self.assertTrue(torch.equal(actual, x.int() @ w.int().T))

    def test_limits(self):
        a = torch.full((5, 4096), -128, dtype=torch.int8)
        b = torch.full((8, 4096), -128, dtype=torch.int8)
        self.assertTrue((int_mm(a, b.T) == 2**26).all())
        with self.assertRaises(ValueError):
            int_mm(a[:, :-1], b[:, :-1].T)
