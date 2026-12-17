import unittest

from glm_mega.route_fusion import fuse_route
from glm_mega.router_prefetch import bind_router_prefetch


def command(*words):
    return [*words, *([0] * (32-len(words)))]


def fused_group(weight):
    router = command(2, 100, 101, 102, 4096, 288, 288, 4096)
    quant = command(14, 100, 103, 104, 4096)
    gate = command(3, 103, weight, 105, 4096, 1024, 1024, 4096)
    router[29], gate[29] = 1, 3
    route = command(22, 102, 106, 107, 108)
    group = command(23, 107, 109, 110, 1, 111)
    gather = command(24, 109, 103, 104, 112, 113)
    ops = [router, quant, gate, route, group, gather]
    return fuse_route(ops, ["r", "q", "g", "3.top8.gate_up_overlap", "group", "gather"])[0]


class TestRouterPrefetch(unittest.TestCase):
    def test_layer_local_binding_with_shared_descriptors(self):
        tp, mhc = command(40), command(11)
        tp[13], mhc[13] = 4096, 8192
        ops = [tp, mhc, *fused_group(700), command(3), *fused_group(800)]
        original = [op.copy() for op in ops]
        bound = bind_router_prefetch(ops)
        self.assertEqual(ops, original)
        for j, weight in ((2, 700), (4, 700), (7, 800), (9, 800)):
            original[j][13] = weight
        self.assertEqual(bound, original)
        self.assertEqual(bind_router_prefetch([tp, mhc]), [tp, mhc])

    def test_short_decode_capacity(self):
        for capacity in (1,2,4,8,12):
            ops = fused_group(700)
            for op in ops:
                op[31] = capacity
            if capacity <= 8:
                self.assertEqual([op[13] for op in bind_router_prefetch(ops)], [700,0,700,0])
            else:
                with self.assertRaises(ValueError):
                    bind_router_prefetch(ops)

    def test_reject_independent_or_incompatible_projections(self):
        for i, word, wrong in ((0, 13, 1), (2, 13, 1), (2, 2, 0), (2, 5, 2048),
                               (2, 8, 111), (0, 29, 0), (0, 30, 128), (2, 31, 2),
                               (1, 1, 801), (3, 8, 802), (3, 9, 803)):
            with self.subTest(index=i, word=word):
                ops = fused_group(900)
                ops[i][word] = wrong
                with self.assertRaises(ValueError):
                    bind_router_prefetch(ops)
        ops = fused_group(900)
        ops.insert(2, command(1))
        with self.assertRaises(ValueError):
            bind_router_prefetch(ops)


if __name__ == "__main__":
    unittest.main()
