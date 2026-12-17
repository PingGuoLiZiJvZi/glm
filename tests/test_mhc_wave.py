from copy import deepcopy
import unittest

from glm_mega.cube import emit_hc
from glm_mega.mhc_wave import defer_sinkhorn
from glm_mega.resident import specialize
from glm_mega.routed import overlap_moe
from glm_mega.runtime import Program


class MhcWave(unittest.TestCase):
    def setUp(self):
        p = Program(None)
        # The output comb may alias the previous sublayer's comb.
        outputs = (9, 10, 11, 4)
        p.add("0.attn.mhc", 11, *range(1, 9), *outputs, 13)
        emit_hc(p, 0, outputs, 20, 21, 128)
        p.add("0.qkvbfg", 1, outputs[0], 22, 23, 4096, 6416, 6416, 4096)
        self.ops, self.labels = p.ops, p.labels

    def moe(self, pipeline=True):
        p = Program(None)
        p.add("3.router", 2, 9, 100, 101, 4096, 288, 288, 4096)
        p.add("3.top8", 22, 101, 102, 103, 104)
        p.add("3.group", 23, 103, 105, 106, 0, 107)
        p.add("3.quant", 14, 9, 108, 109, 4096)
        p.add("3.gate_up", 3, 108, 110, 111, 4096, 1024, 1024, 4096)
        p.add("3.swiglu", 15, 111, 112, 109, 113, 114, 512)
        p.add("3.down", 3, 113, 115, 116, 512, 4096, 4096, 512)
        p.add("3.dequant", 16, 116, 117, 114, 118, 4096)
        p.add("3.gather", 24, 105, 108, 109, 119, 120)
        p.add("3.expert_up", 3, 119, 121, 122, 4096, 4096, 4096, 4096, 106)
        p.add("3.expert_act", 25, 103, 105, 0, 122, 123, 120, 124, 125, 106)
        p.add("3.expert_down", 3, 124, 126, 122, 2048, 4096, 4096, 2048, 106)
        p.add("3.combine", 26, 103, 105, 0, 104, 122, 127, 125, 118, 128)
        p.ops, p.labels = overlap_moe(p.ops, p.labels, pipeline=pipeline)
        p.ops[:0] = deepcopy(self.ops[:3])
        p.labels[:0] = ["3.ffn.mhc."+suffix for suffix in ("post", "partial", "pre")]
        p.add("3.ffn.tp", 17, 0, 129, 130)
        return p

    def test_moe_waits_after_shared_activation(self):
        p = self.moe()
        before = deepcopy(p.ops)
        ops, labels = specialize(p, 128)
        self.assertEqual(p.ops, before)
        self.assertEqual(ops[2][15], 1)
        self.assertEqual(ops[3:9], before[3:9])
        self.assertEqual([x[0] for x in ops[9:12]], [3, 15, 41])
        self.assertEqual(ops[9][29], 2)
        self.assertEqual(ops[11][1], ops[2][12])
        self.assertEqual(ops[11][30], 65)
        self.assertEqual(ops[12:], before[11:])
        self.assertEqual(len(set(labels)), len(ops))
        self.assertTrue(all(s.endswith(".expert_up_overlap") for s in labels[9:12]))
        # The active row count can be below 128 in this graph. op41 must
        # still consume the wait before the shared down projection launches.
        for rows in (1, 64, 65, 127, 128):
            live = [x for x in ops if not (x[0] in (2, 29, 38) and rows < x[30])]
            j = next(j for j, x in enumerate(live) if x[0] == 41)
            self.assertEqual(live[j-2][29], 2)
            self.assertEqual(live[j+1], before[11])
            self.assertEqual(rows >= live[j][30], any(x[0] == 29 for x in live))

    def test_expert_prefix_joins_after_sinkhorn(self):
        p = self.moe()
        # The actual resident plan reuses the incoming compact row scales.
        p.ops[12][8] = p.ops[12][6]
        p.ops[15][7] = p.ops[12][8]
        before = deepcopy(p.ops)
        for capacity in (1024, 2048, 8192, 512):
            ops, labels = specialize(p, capacity)
            self.assertEqual(p.ops, before)
            self.assertEqual(len(labels), len(set(labels)))
            if capacity == 512:
                self.assertEqual([x[10] for x in ops if x[0] == 25], [0])
                self.assertEqual(ops[9][14], 0)
                continue
            # Each additional stripe adds one Cube and one Vector command.
            start = 9+2*((capacity-1)//640)
            self.assertEqual([x[0] for x in ops[start:start+7]], [3, 15, 41, 25, 3, 25, 3])
            self.assertEqual([x[29] for x in ops[start:start+7]], [3, 0, 0, 0, 1, 0, 1])
            self.assertEqual([x[14] for x in ops if x[0] == 3], [0, 1, 0, 0])
            self.assertEqual([x[10] for x in ops if x[0] == 25], [1, 2])
            self.assertEqual(ops[start+3][1:10], ops[start+5][1:10])
            self.assertEqual([x[15] for x in ops if x[0] == 3], [0, 1, 0, 1])
            self.assertEqual(ops[start+6][:15]+ops[start+6][16:], before[13][:15]+before[13][16:])
            self.assertEqual(ops[start+7:], before[14:])
            self.assertTrue(all(label.endswith(".expert_up_overlap") for label in labels[start:start+4]))

    def test_expert_prefix_rejects_bad_alias_or_table(self):
        for i, j, value in ((12, 7, 119), (12, 9, 107), (12, 10, 1), (13, 1, 127), (13, 15, 1)):
            p = self.moe()
            p.ops[i][j] = value
            with self.assertRaises(ValueError):
                specialize(p, 1024)

    def test_moe_specialization_preserves_decode_and_other_schedules(self):
        p = self.moe()
        for cap in (1, 64, 128, 2048, 8192, 1):
            ops, _ = specialize(p, cap)
            self.assertEqual(sum(x[0] == 41 for x in ops), int(cap >= 128))
            if cap == 1:
                self.assertEqual([x[0] for x in ops[:5]], [11, 2, 14, 3, 39])
                self.assertEqual(ops[1][13], ops[3][2])
                self.assertEqual(ops[3][13], ops[3][2])
        other = self.moe(pipeline=False)
        self.assertEqual(defer_sinkhorn(other.ops, other.labels), (other.ops, other.labels))

    def test_pair_kda_and_moe_across_streamed_tp(self):
        p = self.moe()
        tp = [40, *range(1, 32)]
        ops = self.ops+[tp]+p.ops
        names = self.labels+["0.o_proj_tp"]+p.labels
        result, _ = defer_sinkhorn(ops, names)
        self.assertEqual([i for i, x in enumerate(result) if x[0] == 41], [4, 17])
        self.assertEqual(result[5], tp)
        self.assertEqual(result[8][15], 1)
        self.assertEqual(result[-1], p.ops[-1])

    def test_moe_rejects_pending_join_alias_and_prefetch(self):
        for i, field, value in ((3, 13, 7), (5, 29, 2), (8, 4, 110), (9, 8, 107),
                                (9, 3, 4), (9, 29, 0), (10, 3, 112), (10, 6, 2048)):
            with self.subTest(i=i, field=field):
                p = self.moe()
                p.ops[i][field] = value
                with self.assertRaises(ValueError):
                    defer_sinkhorn(p.ops, p.labels)

    def test_defer_only_comb_and_join_once(self):
        before = deepcopy(self.ops)
        result, labels = defer_sinkhorn(self.ops, self.labels)
        self.assertEqual(self.ops, before)
        self.assertEqual([x[0] for x in result], [28, 2, 29, 1, 41])
        self.assertEqual(result[2][15], 1)
        self.assertEqual([x[29] for x in result], [0, 0, 0, 1, 0])
        self.assertEqual(result[-1][1], result[2][12])
        self.assertEqual(result[-1][30], 128)
        self.assertEqual(len(set(labels)), len(result))
        self.assertEqual([s.split(".")[-1] for s in labels[-2:]], ["qkvbfg_overlap"]*2)

    def test_graph_with_short_effective_rows(self):
        ops, _ = defer_sinkhorn(self.ops, self.labels)
        for rows in (1, 65, 127, 128, 2048, 8192):
            live = [x for x in ops if not (x[0] in (2, 29, 38) and rows < x[30])]
            self.assertEqual([x[0] for x in live],
                             [28, 1, 41] if rows < 128 else [28, 2, 29, 1, 41])
            self.assertEqual(live[-2][29], 1)
            self.assertEqual(rows >= live[-1][30], any(x[0] == 29 for x in live))

    def test_keep_other_consumers(self):
        small = [self.ops[0].copy(), self.ops[3]]
        small[0][0] = 11
        self.assertEqual(defer_sinkhorn(small, ["mhc", "0.qkvbfg"])[0], small)
        for consumer in ("3.latent", "3.router", "0.gate_up"):
            labels = self.labels[:-1]+[consumer]
            self.assertEqual(defer_sinkhorn(self.ops, labels), (self.ops, labels))

    def test_reject_broken_dependencies(self):
        for i, field in ((0, 30), (1, 1), (1, 3), (2, 9), (2, 15), (3, 5), (3, 29)):
            altered = deepcopy(self.ops)
            altered[i][field] += 1
            with self.assertRaises(ValueError):
                defer_sinkhorn(altered, self.labels)
        self.ops[-1][3] = self.ops[-2][12]
        with self.assertRaises(ValueError):
            defer_sinkhorn(self.ops, self.labels)
