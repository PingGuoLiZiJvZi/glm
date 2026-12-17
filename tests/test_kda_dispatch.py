"""KDA's two-range mode uses live requests and row counts."""
from dataclasses import replace
import unittest

from glm_mega.kda_order import eligible, short_continuation
from glm_mega.protocol import Batch, Request


class TestKdaDispatch(unittest.TestCase):
    def test_short_continuation(self):
        for n in (95, 96, 126, 128, 129, 4095, 4096):
            req = Request(1, 1, 8192, n, False, False, 8192)
            self.assertEqual(short_continuation(Batch(0,(req,))), n in (96,126,129,4095))
            self.assertFalse(short_continuation(Batch(0,(replace(req,history=0,offset=0),))))

    def test_ordinary_chunks(self):
        for n in (112, 127, 128, 129, 144, 256, 511, 512, 513, 528, 8191, 8192):
            req = Request(1, 1, 8192, n, False, False, 8192)
            self.assertEqual(eligible(Batch(0,(req,))), n in (128,144,256,512,528,8191,8192))

    def test_mixed_blocks(self):
        prefix = tuple(Request(i,1,4096,1,True,False) for i in range(32))
        for n in (128,256,512,544,1024,1536,2048,4096,8191,8192):
            p = Request(32,1,0,n-32,False,False)
            self.assertEqual(eligible(Batch(0,(*prefix,p))), n in (256,512,1024,2048,4096,8191,8192))
            self.assertEqual(eligible(Batch(0,(*prefix,replace(p,history=32,offset=32)))), n >= 4128)
            self.assertFalse(eligible(Batch(0,(*prefix[:-1],replace(p,length=n-31)))))
            self.assertFalse(eligible(Batch(0,(*prefix,p),tuple(reversed(range(n))))))
