"""Check the graph guard against actual requests, including bucket padding."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from glm_mega.causal import LONG, masked_eligible, SIZES, eligible, emit, mixed_eligible, mixed_native
from glm_mega import decoded
from glm_mega.protocol import Batch, Request
from glm_mega.resident import specialize
from glm_mega.runtime import Program


class TestCausal(unittest.TestCase):
    def test_eligibility(self):
        def prompt(n,h=0):
            return Request(0,1,h,n,False,True,h)
        for n in SIZES:
            self.assertTrue(eligible(Batch(0,(prompt(n),))))
            self.assertFalse(eligible(Batch(0,(prompt(n,1),))))
            self.assertFalse(eligible(Batch(0,(prompt(n-1),))))
            self.assertFalse(eligible(Batch(0,(Request(1,1,4096,1,True,False),prompt(n-1)))))
        self.assertFalse(eligible(Batch(0,(prompt(4096),))))

    def test_alternatives(self):
        p=Program(None)
        p.add("3.sparse",21,1,2,3,4,5,6)
        emit(p,3,1,2,4,5,7,8,6,selected=3,limit=8192)
        decoded.emit(p,3,1,2,3,4,5,9,10,6)
        for op in p.ops:
            op[28]=1
        for cap in (1,64,128,256,512,1024,2048,4096,8192):
            ops,_=specialize(p,cap)
            if cap<=64:
                self.assertEqual([op[0] for op in ops],[21,34,36,37,35])
                self.assertEqual([op[29] for op in ops],[0,1,0,0,0])
            elif cap in SIZES:
                self.assertEqual([op[0] for op in ops],[21,31,32,33,30,34,36,37,35])
                self.assertEqual([op[29] for op in ops],[0,1,0,0,0,1,0,0,0])
            else:
                stripe=512 if cap==4096 else 256
                chunks=cap//stripe
                self.assertEqual([op[0] for op in ops],
                                 [21,31,32,31,33,30,33]+[31,30,33]*(chunks-2)+[30,34,36,37,35])
                self.assertEqual([op[29] for op in ops if op[0]==31],[1,1]+[0]*(chunks-2))
                self.assertEqual([op[29] for op in ops if op[0]==30],[1]*(chunks-1)+[0])
                for code in (30,31,33):
                    self.assertEqual([op[27] for op in ops if op[0]==code],list(range(0,cap,stripe)))
                self.assertTrue(all(op[2]==3 for op in ops if op[0]==33))

    def test_mixed(self):
        prefix=tuple(Request(i,1,2047+i,1,True,False) for i in range(32))
        for n in SIZES:
            prompt=Request(32,1,0,n-32,False,False)
            req=prefix+(prompt,)
            self.assertTrue(mixed_eligible(Batch(0,req)))
            self.assertTrue(mixed_eligible(Batch(0,prefix+(replace(prompt,last=True),))))
            self.assertFalse(mixed_eligible(Batch(0,req,tuple(reversed(range(n))))))
            for negative in (
                (replace(req[0],history=2046),)+req[1:],
                (prompt,)+prefix,
                prefix[:-1]+(replace(prefix[-1],decode=False,last=True),prompt),
                prefix+(replace(prompt,history=1),),
                prefix+(replace(prompt,length=n-33),),
                prefix+(replace(prompt,length=n-33),Request(33,1,0,1,False,True)),
            ):
                self.assertFalse(mixed_eligible(Batch(0,negative)))
        for n in LONG:
            self.assertTrue(masked_eligible(Batch(0,prefix+(replace(prompt,length=n-32),))))
            self.assertTrue(masked_eligible(Batch(0,(replace(prompt,length=n),))))
            self.assertFalse(masked_eligible(Batch(0,(replace(prompt,length=n,history=1),))))
            self.assertFalse(masked_eligible(Batch(0,prefix+(replace(prompt,length=n-33),))))
            self.assertFalse(mixed_eligible(Batch(0,prefix+(replace(prompt,length=n-32),))))

    def test_partial_softmax(self):
        n=96
        q=torch.zeros(n,16,512,dtype=torch.bfloat16)
        kv=torch.zeros(n,512,dtype=q.dtype)
        pos=torch.arange(2056,dtype=torch.int32)
        valid=pos<=torch.arange(n)[:,None]
        selected=torch.where(valid,pos,-1)
        with (patch.object(torch,"npu",object(),create=True),
              patch("glm_mega.ordered.router_linear",return_value=torch.zeros(n*16,n)),
              patch("glm_mega.ordered.div",torch.div),
              patch("glm_mega.causal.pv_native",return_value=q) as pv,
              patch("glm_mega.decoded.native",return_value=q[:1]) as decode):
            mixed_native(q[:1],kv,selected[:1],torch.exp)
            decode.assert_called_once()
            mixed_native(q,kv,selected,torch.exp)
        prob=pv.call_args.args[0].view(n,16,n)
        expected=valid[:,:n].float()/torch.arange(1,n+1)[:,None]
        self.assertTrue(torch.equal(prob,expected[:,None].expand_as(prob)))

    def test_decode(self):
        long=Request(0,1,4096,1,True,False)
        self.assertTrue(decoded.eligible(Batch(0,(long,))))
        for length in (2046,2047,2048):
            b=Batch(0,(long,Request(1,1,length,1,True,False)))
            self.assertEqual(decoded.eligible(b),length>=2047)
        self.assertFalse(decoded.eligible(Batch(0,(long,Request(1,1,4096,1,False,True,4096)))))
        for n in (3,9,17,33,63,64):
            self.assertTrue(decoded.eligible(Batch(0,tuple(Request(i,1,4096,1,True,False)
                                                          for i in range(n)))))
