"""Small CPU snapshots for ordered PP0 continuation. No weights or device."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from glm_mega.front_reference import _resume_ordered
from glm_mega.protocol import Batch, Feedback, Request
from glm_mega.reference import state_key
from glm_mega.snapshot import write


class TestOrderedResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)
        cls.config = {"seed":5300, "threads":12}
        a = Request(1, 7, 3, 1, True, False)
        b = Request(3, 2, 2, 1, True, False)
        cls.before = Batch(1, (a,b))
        cls.batch = Batch(2, (replace(b, history=b.end), replace(a, history=a.end)), (1,0))
        cls.ids = torch.tensor([13,14], dtype=torch.int32)
        control, samples = Feedback.from_samples(cls.before, cls.ids).pack()
        inputs = torch.tensor([11,12], dtype=torch.int32)
        canonical = dict(input=inputs, control=torch.tensor(list(control), dtype=torch.uint8),
                         samples=torch.tensor(list(samples), dtype=torch.uint8))
        ordered = dict(input=inputs)
        for i in range(24):
            for j, req in enumerate(cls.before.requests):
                key = "state."+state_key(req,i)
                canonical[key+"position"] = torch.tensor([req.end], dtype=torch.int32)
                if i%4 == 3:
                    for field, n in (("kv", req.end), ("pools", req.end//4), ("tail", req.end%4)):
                        ordered[f"0.{i}.{field}.{j}"] = torch.full((n,1), j+1.)
            if i%4 != 3:
                # One coordinate per rank suffices to detect swapped heads or owners.
                for rank in range(4):
                    v = torch.tensor([rank,10+rank], dtype=torch.float32)
                    ordered[f"{rank}.{i}.vk"] = v.view(2,1,1,1)
                    ordered[f"{rank}.{i}.conv"] = v.bfloat16().view(2,1,1,1,1)
        write(cls.path/"1.safetensors", cls.before, canonical, config=cls.config)
        write(cls.path/"ordered-1.safetensors", cls.before, ordered, source=cls.config)

    def test_reordered_owners_and_heads(self):
        state = _resume_ordered(self.path,2,self.batch,self.ids,self.config)
        for j, req in enumerate(self.before.requests):
            kda = state_key(req, 0)
            dsa = state_key(req, 3)
            self.assertEqual(state[kda+"position"].item(), req.end)
            self.assertEqual(state[kda+"vk"].shape, (4,1,1))
            self.assertEqual(state[kda+"conv"].shape, (1,1,4,1))
            for field in ("vk","conv"):
                self.assertEqual(state[kda+field].flatten().tolist(), [10*j+r for r in range(4)])
            self.assertEqual(state[dsa+"kv"][0].item(), j+1)
            self.assertEqual(len(state[dsa+"pools"]), req.end//4)
            self.assertEqual(len(state[dsa+"tail"]), req.end%4)

    def test_reject_invalid_continuation(self):
        a, b = self.batch.requests
        for field, value in (("history",a.history+1), ("generation",a.generation+1),
                             ("request_id",99)):
            changed = replace(self.batch, requests=(replace(a, **{field:value}), b))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "predecessor request"):
                _resume_ordered(self.path,2,changed,self.ids,self.config)
        with self.assertRaisesRegex(ValueError, "configuration"):
            _resume_ordered(self.path,2,self.batch,self.ids,{"seed":0})
        with self.assertRaisesRegex(ValueError, "sampled token"):
            _resume_ordered(self.path,2,self.batch,self.ids.flip(0),self.config)
        with self.assertRaisesRegex(ValueError, "continuation step"):
            _resume_ordered(self.path,1,self.batch,self.ids,self.config)


if __name__ == "__main__":
    unittest.main()
