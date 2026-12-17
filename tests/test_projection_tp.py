from copy import deepcopy
import unittest

from glm_mega.projection_tp import stream_projection
from glm_mega.tp_post import gather_post


class ProjectionTP(unittest.TestCase):
    def setUp(self):
        self.ops=[[0]*32 for _ in range(3)]
        proj, stage, reduce=self.ops
        proj[:8]=[1, 100, 200, 300, 2048, 4096, 4096, 2048]
        proj[12],proj[30]=400,1024
        stage[:3]=[38,400,300]
        stage[30]=1024
        reduce[:15]=[17,2,10,11,12,13,1000,1001,300,1003,101,102,103,104,501]
        self.names=["3.o_proj","3.stage_copy","3.attn.tp"]

    def test_one_projection_one_early_notification(self):
        before=deepcopy(self.ops)
        (fused,),names=stream_projection(self.ops,self.names)
        self.assertEqual(self.ops,before)
        self.assertEqual(names,["3.o_proj_tp"])
        self.assertEqual(fused[0],40)
        self.assertEqual(fused[1:13],self.ops[0][1:13])
        self.assertEqual(fused[13:27],self.ops[-1][1:15])
        self.assertEqual(fused[27:],[0,0,0,1024,0])

    def test_leave_unpaired_ops_intact(self):
        for idx in ([0,1],[0,2],[1,2]):
            ops,names=[self.ops[i] for i in idx],[self.names[i] for i in idx]
            self.assertEqual(stream_projection(ops,names),(ops,names))

    def test_projection_post_binds_both_ranges(self):
        (tp,),names = stream_projection(self.ops,self.names)
        post = [28,501,620,621,622]+[0]*27
        post[10],post[17],post[30] = 620,16,128
        for cap in (1024,2048,4096,8192):
            ops,labels = gather_post([tp,post],names+["post"],cap)
            self.assertEqual(ops[0][8:12], [620,621,622,620])
            self.assertEqual(ops[0][12:], tp[12:])
            self.assertEqual(labels[0],"3.o_proj_tp_post")
            self.assertEqual(len(ops), 1+(cap==8192))
            if cap==8192:
                self.assertEqual(ops[1][16],1)
        self.assertEqual((tp[8],post[16]),(0,0))
        for word in (8,9,10,11,20,26,29,30):
            bad = tp.copy()
            bad[word] += 1
            with self.assertRaises(ValueError):
                gather_post([bad,post],names+["post"],2048)

    def test_reject_wrong_bank_stride_and_pending_join(self):
        for i,j in ((1,1),(2,8),(0,6),(0,29),(0,30)):
            changed=deepcopy(self.ops)
            changed[i][j]+=1
            with self.assertRaises(ValueError):
                stream_projection(changed,self.names)
