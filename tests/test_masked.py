"""Small CPU checks for the independent long-prompt attention reference."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from glm_mega import masked


def selections(first, count):
    result = torch.full((count, 2056), -1, dtype=torch.int32)
    for i, end in enumerate(range(first+1, first+count+1)):
        pools = torch.arange(end//4)
        if len(pools) > 512:
            pools = torch.linspace(0, len(pools)-1, 512).round().long()
        tail = torch.arange(4*(end//4), end)
        live = torch.cat(((4*pools[:, None]+torch.arange(4)).flatten(), tail))
        result[i, :len(live)] = live
    return result


class TestMasked(unittest.TestCase):
    def test_first_pruned_pool_and_tails(self):
        for first in (0, 2044, 4079, 8176):
            rows = selections(first, 16)
            mask = masked._mask(first, rows)
            for bits, ids in zip(mask, rows):
                self.assertTrue(torch.equal(bits.nonzero().flatten(), ids[ids >= 0]))

    def test_invalid_selections(self):
        ids = selections(2054, 1)  # 512 complete pools plus three tail keys.
        for index, value in ((0, -4), (0, 1), (1, 2), (4, 0), (2044, 2052),
                             (2048, 2051), (2049, -1), (2050, 2055), (2055, 0)):
            bad = ids.clone()
            bad[0, index] = value
            with self.assertRaisesRegex(ValueError, "query 2054"):
                masked._mask(2054, bad)
        bad = ids.clone()
        bad[0, 4:8] = ids[0, :4]
        with self.assertRaises(ValueError):
            masked._mask(2054, bad)

    def test_holes_preserved_through_both_halves(self):
        mask = masked._mask(8159, selections(8159, 1))
        raw = torch.randn(16, 8160, generator=torch.Generator().manual_seed(32))*32
        raw[:, ~mask[0]] = 1e9
        prob = masked._probabilities(raw.clone(), mask, torch.exp, torch.div)
        x = raw.masked_fill(~mask, -torch.inf)/16
        e = torch.exp(x-x.amax(1, keepdim=True))

        def tree(values):
            values = F.pad(values, (0, 8192-values.size(1)))
            while values.size(1) > 1:
                values = values[:, ::2]+values[:, 1::2]
            return values

        total = tree(e)
        self.assertTrue(torch.equal(prob, e/total))
        self.assertFalse(torch.equal(total, tree(e[:, mask[0]])))

    def test_pv_global_group_and_panel_shapes(self):
        sizes = []
        def mm(a, b):
            self.assertEqual((a.size(0), b.size(1)), (640, 512))
            self.assertEqual(a.size(1), b.size(0))
            sizes.append(a.size(1))
            return b[:1].expand(640, -1)
        vt = torch.arange(512).float()[:, None].expand(-1, 2080)
        prob = torch.empty(32*16, 2080)
        with (patch.object(torch.Tensor, "npu", lambda t: t, create=True),
              patch.object(torch, "mm", mm)):
            actual = masked._pv(prob, vt, 2048)
        self.assertEqual(sizes, [2064]*2+[2080]*2)
        expected = torch.arange(512).bfloat16().expand(32, 16, -1)
        self.assertTrue(torch.equal(expected, actual))

    def test_short_final_chunk(self):
        n = 2176
        q = torch.zeros(1, dtype=torch.bfloat16).expand(n, 16, 512)
        calls = []
        def qk(x, keys):
            return torch.zeros(1).expand(len(x), len(keys))
        def pv(prob, vt, first):
            calls.append((first, len(prob)//16, prob.size(1)))
            return q[:len(prob)//16]
        with (patch.object(torch, "npu", object(), create=True),
              patch("glm_mega.ordered.router_linear", qk),
              patch.object(masked, "_probabilities", lambda raw, *_: raw),
              patch.object(masked, "_pv", pv)):
            out = masked.native(q, q[:, 0], selections(0, n), torch.exp)
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(calls, [(i*512, 512, (i+1)*512) for i in range(4)]
                         + [(2048, 128, n)])
