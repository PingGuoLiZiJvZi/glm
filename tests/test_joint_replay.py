"""New prompt boundaries, continued old-position counts and scratch lending."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from glm_mega.back_decode import DecodeBank
from glm_mega.budget import old_positions
from glm_mega.joint_capture import LongComparison
from glm_mega.prompt_merge import visible_history, _replace


class JointReplay(TestCase):
    def test_crossing_unfinished_pool(self):
        blocks=[(4096,1),(2049,5)]
        indices=torch.full((6,2056),-1,dtype=torch.int32)
        for r,end in enumerate((4097,2050,2051,2052,2053,2054)):
            indices[r,:2048]=torch.arange(end-end%4-2048,end-end%4)
            indices[r,2048:2048+end%4]=torch.arange(end-end%4,end)
        self.assertEqual(visible_history(blocks,indices),old_positions(blocks,indices))
        indices[2,0]=2052
        with self.assertRaises(ValueError):
            visible_history(blocks,indices)

    def test_replace_only_trailing_owner(self):
        old={"0.1.vk":torch.arange(3),"3.selected":torch.arange(6),"0.3.kv.0":torch.tensor(12)}
        new={"0.1.vk":torch.tensor([9]),"3.selected":torch.full((4,),10),"0.3.kv.0":torch.tensor(11)}
        result=_replace(2,old,new,3)
        self.assertEqual(result["0.1.vk"].tolist(),[0,1,9])
        self.assertEqual(result["3.selected"].tolist(),[0,1,10,10,10,10])
        self.assertEqual(int(result["0.3.kv.0"]),12)
        self.assertEqual(int(result["3.3.kv.2"]),11)

    def test_scratch_segments_and_refill(self):
        calls=[]
        bank=object.__new__(DecodeBank)
        bank.state={}
        bank.requests=(1,2)
        bank.copies=[(10000*i,20000*i,512) for i in range(1,4)]
        bank.sources={src:[torch.tensor([i]) for i in bank.requests] for _,src,_ in bank.copies}
        bank.loaned=set()
        bank.dev=SimpleNamespace(put=lambda data,addr:calls.append((addr,data.flatten().tolist())))
        bank.local=SimpleNamespace(transfer=lambda spans:calls.append(spans))
        s=LongComparison(SimpleNamespace(size=1024,base=4096),bank)
        s.take(8000,4)
        s.take(12000,2048)
        self.assertEqual(s.spans,[(4096,8000,4),(4608,12000,512),
                                  (20000,12512,1024),(40000,13536,512)])
        self.assertEqual(bank.loaned,{20000,40000})
        bank.restore(bank.state,(1,))
        self.assertEqual(sorted(calls[:-1]),[(20000,[1,2]),(40000,[1,2])])
        self.assertEqual(calls[-1],bank.copies)
        self.assertFalse(bank.loaned)
