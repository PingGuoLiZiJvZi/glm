import unittest
from dataclasses import replace

from glm_mega.decoded import leading
from glm_mega.protocol import Batch, Request
from glm_mega.resident import specialize
from glm_mega.runtime import Program
from glm_mega.cube import emit_hc


class TestMixedTail(unittest.TestCase):
    def test_prefix_only_for_contiguous_full_decode_sets(self):
        dec = [Request(i,1,2047,1,True,False) for i in range(63)]
        prompt = Request(90,1,0,1,False,True)
        def prefix(*req):
            return leading(Batch(0,req))
        self.assertEqual(prefix(*dec,prompt),63)
        self.assertEqual(prefix(*dec),0)
        self.assertEqual(prefix(*dec[:31],prompt),0)
        self.assertEqual(prefix(*dec[:32],prompt,dec[32]),0)
        self.assertEqual(prefix(*dec[:31],replace(dec[31],history=2046),prompt),0)
        prompt2 = Request(91,1,0,80,False,False)
        self.assertEqual(prefix(*dec[:32],replace(prompt,length=17),prompt2),32)
        self.assertEqual(prefix(*dec[:32],replace(prompt,history=4096,offset=4096)),32)

    def test_mhc_cutover_only_in_128_table(self):
        p=Program(None)
        p.add("0.attn.mhc",11,*range(1,14))
        emit_hc(p,0,list(range(9,13)),14,15,128)
        self.assertEqual([x[0] for x in specialize(p,64)[0]],[11])
        for cap,threshold in ((128,65),(256,128)):
            ops,_=specialize(p,cap)
            self.assertEqual([x[0] for x in ops],[28,2,29])
            self.assertEqual([x[30] for x in ops],[threshold]*3)
        self.assertEqual([x[30] for x in p.ops],[128]*3)

    def test_sender_keeps_the_frozen_handoff_order(self):
        from glm_mega.kda_order import sender_order
        p=Program(None)
        p.add("embedding",10,1,2,3,4)
        p.add("0.attn.mhc",11,*range(1,14))
        emit_hc(p,1,list(range(9,13)),14,15,128)
        ops,_=specialize(p,128)
        self.assertEqual([x[30] for x in ops[1:]],[128]*3)
        dec=[Request(i,1,4096,1,True,False) for i in range(63)]
        for d,n,h,order in ((32,65,0,"serial"),(32,8191,0,"serial"),
                            (63,8192,0,"serial"),(62,8192,8129,"serial"),
                            (32,8192,0,"chunk16")):
            b=Batch(0,(*dec[:d],Request(90,1,h,n-d,False,False,h)))
            self.assertEqual(sender_order(b),dict(kda_order=order,aligned_prompt=0,
                mhc_order="vector" if n==65 else "split",leading_decode=32 if order=="chunk16" else 0))

    def test_prompt_extent(self):
        from glm_mega.decoded import aligned_prompt
        from glm_mega.kda_order import order_name
        dec = [Request(i,1,4096,1,True,False) for i in range(63)]
        for d, p, h, bulk, order in ((32,8159,0,8128,'chunk16+tail'),
                                     (63,8129,0,8128,'chunk16+tail'),
                                     (62,8130,8129,0,'chunk16+tail'),
                                     (32,8160,0,0,'chunk16'),
                                     (32,4128,0,4128,'chunk16'),
                                     (32,4095,0,0,'serial')):
            prompt = Request(90,1,h,p,False,True,h)
            batch = Batch(0,(*dec[:d],prompt))
            self.assertEqual(aligned_prompt(batch),bulk)
            self.assertEqual(order_name(batch),order)
        pair = Batch(0,(*dec[:32],Request(88,1,0,4096,False,False),replace(prompt,length=17)))
        self.assertEqual(aligned_prompt(pair),0)
        self.assertEqual(order_name(pair),'serial')
