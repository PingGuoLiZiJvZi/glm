import unittest

from glm_mega.kda_pair import pair_projections


def descriptor(*words):
    return list(words) + [0]*(32-len(words))


class TestPair(unittest.TestCase):
    def setUp(self):
        self.labels = ["0.qkvbfg", "0.forget_gate", "0.kda"]
        self.ops = [descriptor(1,1,2,3,4096,6416,6416,4096),
                    descriptor(1,3+6160*2,4,5,128,2048,2048,6416,0,2,6),
                    descriptor(12,3,5,6)]

    def test_pair(self):
        expected = self.ops[0].copy()
        expected[13:16] = [4,5,6]
        self.assertEqual(pair_projections(self.ops, self.labels),
                         ([expected,self.ops[2]],["0.qkvbfg","0.kda"]))
        self.assertEqual(self.ops[0][13:16], [0]*3)

    def test_incompatible(self):
        for i,j in ((0,6),(0,13),(0,29),(1,1),(1,4),(1,7),(1,29)):
            ops = [x.copy() for x in self.ops]
            ops[i][j] += 1
            with self.assertRaises(ValueError):
                pair_projections(ops,self.labels)
        with self.assertRaises(ValueError):
            pair_projections(self.ops[:1],self.labels[:1])
