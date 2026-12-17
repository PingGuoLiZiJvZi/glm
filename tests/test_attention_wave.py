import unittest

from glm_mega.attention_wave import group_decode, stream_attention
from glm_mega.causal import emit
from glm_mega.decoded import emit as decode
from glm_mega.resident import specialize
from glm_mega.runtime import Program


class AttentionWave(unittest.TestCase):
    def test_decode_panels(self):
        p = Program(None)
        p.add("restore",42)
        decode(p,27,100,200,300,400,8192,500,600,700)
        for op in p.ops[1:]:
            op[28] = 1
        for n in (24,64,128,8192):
            ops, names = specialize(p,n)
            self.assertEqual(names,["restore","27.decode_panels"])
            self.assertEqual(ops[1][:11],[48,100,200,300,400,8192,0,0,500,600,700])
        self.assertEqual(specialize(p,16)[0],p.ops)
        p.ops[0][0] = 10
        self.assertEqual(specialize(p,64)[0],p.ops)
        p.joint_front=True
        self.assertEqual([v[0] for v in specialize(p,64)[0]],[10,48])
        p.ops[-1][2] += 4
        with self.assertRaises(ValueError):
            group_decode(p.ops,p.labels)

    def graph(self, n):
        p = Program(None)
        emit(p,"3",100,200,300,8192,400,500,600,selected=700,limit=n)
        for op in p.ops:
            op[28] = 1
        return p

    def test_two_banks(self):
        for n,receiver in ((4096,False),(8192,False),(4096,True),(8192,True)):
            p = self.graph(n)
            source = [x.copy() for x in p.ops]
            ops, names = stream_attention(p.ops,p.labels,n,receiver=receiver)
            self.assertEqual(len(names),len(set(names)))
            self.assertEqual(source,p.ops)
            state = {}
            covered = []
            for i, op in enumerate(ops):
                if op[0] == 32:
                    continue
                width, start = op[26:28]
                if receiver:
                    self.assertEqual(width,160 if n==4096 else 80)
                ptr = op[5 if op[0]==31 else 1]
                self.assertLessEqual(ptr+width*16*n*4,400+64*512*2064*4)
                if op[29]:
                    other = ops[i+1]
                    if other[0] != 32:
                        self.assertEqual(other[0],33)
                        self.assertNotEqual(ptr,other[1])
                if op[0] == 31:
                    self.assertNotIn(ptr,state)
                    state[ptr] = (start,31)
                elif op[0] == 33:
                    self.assertEqual(state[ptr],(start,31))
                    state[ptr] = (start,33)
                else:
                    self.assertEqual(op[0],30)
                    self.assertEqual(state.pop(ptr),(start,33))
                    covered.extend(range(start,min(start+width,n)))
            self.assertEqual(covered,list(range(n)))
            self.assertFalse(state)

    def test_no_alias_or_missing_chunk(self):
        p = self.graph(4096)
        p.ops[-1][1] += 4
        with self.assertRaises(ValueError):
            stream_attention(p.ops,p.labels,4096)
        with self.assertRaises(ValueError):
            stream_attention(p.ops[:-1],p.labels[:-1],4096)
