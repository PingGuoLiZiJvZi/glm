import unittest

from glm_mega.cube import emit_hc
from glm_mega.mhc_stripes import stripes
from glm_mega.runtime import Program


class TestMhcStripes(unittest.TestCase):
    def test_short_tail_pending_join(self):
        p = Program(None)
        p.add("0.attn.mhc",11,*range(1,14))
        emit_hc(p,0,list(range(9,13)),14,15,128)
        for cap in (1024,2048,4096,8192):
            ops,_ = stripes(p.ops,p.labels,cap)
            for n in (cap//2+1,cap-1,cap):
                pending = None
                available = set()
                cursor = 0
                for i,x in enumerate(ops):
                    if x[0] == 28 or x[30] > n:
                        continue
                    if x[0] == 2:
                        self.assertIsNone(pending)
                        self.assertEqual(x[1],10+32768*x[27])
                        self.assertEqual(x[3],15+2048*x[27])
                        pending = i+x[29], x[27]
                    elif x[0] == 29:
                        self.assertEqual(cursor,x[27])
                        available.remove(cursor)
                        self.assertEqual(x[14],15+2048*cursor)
                        self.assertEqual(x[9:13],[9+8192*cursor,10+32768*cursor,
                                                  11+16*cursor,12+64*cursor])
                        cursor += min(n-cursor,x[26])
                    if pending and pending[0] == i:
                        available.add(pending[1])
                        pending = None
                self.assertEqual(n,cursor)
                self.assertIsNone(pending)
                self.assertFalse(available)
