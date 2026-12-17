import unittest
from types import SimpleNamespace

import torch

from glm_mega.context_check import receipt
from glm_mega.protocol import Batch, CONTEXT, Feedback, Request


class TestLog(unittest.TestCase):
    def test_two_terminal_cases(self):
        ptr = 256
        def get(address,n,dtype):
            self.assertEqual(address,ptr+4*(CONTEXT-2))
            return torch.tensor([178,90][:n],dtype=dtype)
        sessions = [SimpleNamespace(dev=SimpleNamespace(get=get,rank=i),
                                    users=[(0,1)],allocations=[(ptr,CONTEXT)]) for i in range(4)]
        part = Batch(0,(Request(0,1,CONTEXT-8192,8190,False,False,CONTEXT-8192),))
        prompt = receipt(sessions,part,Feedback.from_samples(part,[]),178)
        self.assertEqual(prompt["positions_used"],CONTEXT-2)
        self.assertFalse(prompt["finished"])
        last = Batch(1,(Request(0,1,CONTEXT-2,1,True,False),))
        final = receipt(sessions,last,Feedback.from_samples(last,[90]),178)
        self.assertEqual(final["positions_used"],CONTEXT)
        self.assertTrue(final["finished"])
        with self.assertRaises(ValueError):
            receipt(sessions,last,Feedback.from_samples(last,[91]),178)
