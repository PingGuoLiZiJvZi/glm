import unittest

from glm_mega.runtime import Program
from glm_mega.resident import specialize
from glm_mega.tp_post import gather_post


class TestTPPost(unittest.TestCase):
    def test_split_rows_receiver_and_joint_front(self):
        p = Program(None)
        p.add("23.restore",42)
        p.add("24.tp",17,0,*range(1,14))
        p.add("24.post",28,13,22,23,24)
        p.ops[-1][10], p.ops[-1][30] = 22,128
        ops, _ = gather_post(p.ops,p.labels,8192)
        self.assertEqual((ops[1][19],ops[2][16]),(1,2))
        front, _ = gather_post(p.ops[1:],p.labels[1:],8192)
        self.assertEqual((front[0][19],front[1][16]),(0,1))
        joint, _ = gather_post(p.ops[1:],p.labels[1:],8192,joint_front=True)
        self.assertEqual((joint[0][19],joint[1][16]),(1,2))
        small, _ = gather_post(p.ops,p.labels,4096)
        self.assertEqual(([op[0] for op in small],small[1][19]),([42,17],0))
        self.assertEqual((p.ops[1][19],p.ops[2][16]),(0,0))

    def test_short_post_only_for_direct_split(self):
        p = Program(None)
        p.add("tp",17,2,*range(1,14))
        p.add("attn.mhc.post",28,13,*range(20,32))
        p.ops[-1][17],p.ops[-1][30] = 16,128
        p.add("final.tp",17,2,*range(1,14))
        p.add("publish",27,13)
        for cap in (1,2,4,8,12,16,24,32,48,64):
            ops, names = specialize(p,cap)
            if cap<=8:
                self.assertEqual(names[0],"tp_mhc")
                self.assertEqual(ops[0][0],11)
                self.assertEqual(ops[0][17],16)
                self.assertEqual(ops[0][18:27],p.ops[0][1:10])
                self.assertEqual(len(ops),3)
            else:
                self.assertEqual([op[0] for op in ops],[17,11,17,27])
            self.assertEqual(ops[-2:],p.ops[-2:])
        self.assertEqual(p.ops[1][19],0)
        p.ops[1][1] = 999
        with self.assertRaisesRegex(ValueError,"dependency"):
            specialize(p,4)

    def test_supported_layouts(self):
        p = Program(None)
        p.add("attn.tp",17,0,*range(1,14))
        p.add("ffn.post",28,13,22,23,24)
        p.ops[-1][10], p.ops[-1][30] = 22,128
        p.add("ffn.tp",17,0,*range(1,14))
        p.add("publish",27,13)
        for cap in (128,256,1024,4096,8192):
            ops,labels = gather_post(p.ops,p.labels,cap)
            self.assertEqual(labels[0],"attn.tp_post")
            self.assertEqual(ops[0][15:19],[22,23,24,22])
            self.assertEqual(ops[-2:],p.ops[-2:])
            if cap in (128,8192):
                self.assertEqual((ops[1][0],ops[1][16]),(28,1))
            else:
                self.assertEqual(len(ops),3)
        self.assertEqual((p.ops[0][15],p.ops[1][16]),(0,0))
        p.ops[1][1] = 99
        with self.assertRaisesRegex(ValueError,"dependencies"):
            gather_post(p.ops,p.labels,1024)
