"""Compare the long CPU backend with the original full stable sort."""
import unittest

import torch

from glm_mega import pool_cache, reference


class TestPoolCache(unittest.TestCase):
    def test_selection(self):
        gen = torch.Generator().manual_seed(5300)
        original = reference.select
        self.assertEqual(pool_cache.metadata(), {})
        for end in (2059, 40960, 131072):
            query = torch.randn(17,32,128,generator=gen).bfloat16()
            weights = torch.randn(17,32,generator=gen).bfloat16()
            pools = torch.randn(end//4,128,generator=gen).bfloat16()
            pools[1::5] = pools[0].clone()
            query[8].zero_()
            args = query, weights, pools, end-len(query)
            expected = original(*args)
            with pool_cache.cached_selection():
                self.assertIn("pool_selection", pool_cache.metadata())
                actual = reference.select(*args)
            self.assertIs(original, reference.select)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(torch.equal(actual, expected))

    def test_partial_tie(self):
        scores = torch.arange(768, dtype=torch.float32)
        scores[128:400] = 200
        expected = scores.argsort(descending=True, stable=True)[:512].sort().values
        self.assertTrue(torch.equal(pool_cache._indices(scores), expected))
        scores[0] = torch.nan
        with self.assertRaises(ValueError):
            pool_cache._indices(scores)
