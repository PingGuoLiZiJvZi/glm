"""Exercise the CPU replay without loading a model or an accelerator."""
from pathlib import Path
import unittest

import torch

from glm_mega.attention import _chunk, attention
from glm_mega.check_dsa import _attention, _sparse_tile


def inputs(lengths):
    rng = torch.Generator().manual_seed(5300)
    q = torch.randn(len(lengths), 16, 512, generator=rng).bfloat16()
    q[:, 0].zero_()  # ties at all positions
    kv = torch.randn(max(lengths)+77, 512, generator=rng).bfloat16()
    selected = torch.full((len(lengths), 2056), -1, dtype=torch.int32)
    for row, length in zip(selected, lengths):
        row[:length] = torch.randperm(len(kv), generator=rng)[:length].sort().values
    return q, kv, selected


@unittest.skipUnless((Path(__file__).resolve().parents[1] / "build/libglm_attention.so").is_file(),
                     "build with ./cpu.sh bash cpu/build_attention.sh")
class AttentionTest(unittest.TestCase):
    def compare(self, q, kv, selected):
        calls = []

        def exp(x):
            calls.append(x.flatten().clone())
            return x.exp()

        expected = _attention(q, kv, selected, exp)
        args = torch.cat(calls)
        calls.clear()
        actual = attention(q, kv, selected, exp)
        self.assertEqual(len(calls), (len(q)+127)//128)
        self.assertTrue(torch.equal(args.view(torch.int32), torch.cat(calls).view(torch.int32)))
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))

    def test_all_tails_and_callback_order(self):
        q, kv, selected = inputs([1, *range(33, 65), 31, 32, 65])
        self.compare(*(t.transpose(0, 1).contiguous().transpose(0, 1)
                       for t in (q, kv, selected)))

    def test_long_rows(self):
        self.compare(*inputs([2048, 2049, 2050, 2051]))

    def test_chunk_boundary(self):
        self.compare(*inputs([1, 3, 7, 9] * 32 + [2]))

    def test_float32_accumulators(self):
        q, kv, selected = inputs([131]*3)
        prev = None
        for start in range(0, 131, 32):
            ids = selected[:, start:min(start+32, 131)]
            prev = _sparse_tile(q.float(), kv[ids.long()].float(), prev, torch.exp)
        denom, acc = _chunk(q, kv, selected, torch.exp)
        for expected, actual in zip(prev[1:], (denom, acc)):
            self.assertTrue(torch.equal(expected.view(torch.int32), actual.view(torch.int32)))

    def test_invalid_selection(self):
        q, kv, selected = inputs([3])
        for index in (-1, len(kv)):
            selected[0, 1] = index
            with self.assertRaises(ValueError):
                attention(q, kv, selected, torch.exp)


if __name__ == "__main__":
    unittest.main()
