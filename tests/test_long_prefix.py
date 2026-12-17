"""Simulate interrupted CPU runs using only temporary files and tiny state."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from glm_mega import long_prefix as lp
from glm_mega.inputs import Prompt, schedule
from glm_mega.protocol import Batch, Feedback
from glm_mega.reference import state_key
from glm_mega.snapshot import read, write


class LongPrefixTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        prompts = [Prompt("fixture", i, "", (i, i+10, i+20)) for i in range(4)]
        shapes = {"L1":[(16386, 1)], "L4":[(3, 1), (4, 1), (6, 1), (8195, 1)]}
        rows = {name:schedule(name, shape, prompts) for name, shape in shapes.items()}
        self.calls = []
        self.config = {"fixture": 1}
        for mock in (patch.object(lp, "SHAPES", shapes), patch.object(lp, "Weights"),
                     patch.object(lp, "load", return_value=(prompts, rows)),
                     patch.object(lp.oracle, "version", return_value=self.config),
                     patch.object(lp.oracle, "step", side_effect=self.step),
                     patch.object(lp, "_fields", return_value={"tiny": ((2,), torch.int32)}),
                     patch.object(lp, "_report")):
            mock.start()
            self.addCleanup(mock.stop)
        reqs, ids = next(lp.oracle.prefill_chunks(prompts, rows["L1"]))
        self.c = self.root/"C8192/0.safetensors"
        self.step(None, Batch(0, reqs), torch.tensor(ids, dtype=torch.int32), {}, self.c, self.config)
        self.calls.clear()

    def step(self, weights, batch, ids, state, path, config):
        self.calls.append(batch.batch_id)
        n = sum(bool(r.history) for r in batch.requests)
        self.assertEqual(len(state), n*45*2)
        for req in batch.requests:
            for i in range(45):
                base = state_key(req, i)
                if req.history:
                    self.assertEqual(state[base+"position"].item(), req.history)
                    self.assertEqual(state[base+"tiny"].tolist(), [req.request_id, req.history])
                state[base+"position"] = torch.tensor([req.end], dtype=torch.int32)
                state[base+"tiny"] = torch.tensor([req.request_id, req.end], dtype=torch.int32)
        feedback = Feedback.from_samples(batch, [1]*batch.y)
        ctrl, sample = feedback.pack()
        logits = torch.zeros(batch.y, 2)
        logits[:, 1] = 1
        data = dict(input=ids, logits=logits, control=torch.tensor(list(ctrl), dtype=torch.uint8),
                    samples=torch.tensor(list(sample), dtype=torch.uint8))
        data.update({"state."+k:v for k, v in state.items()})
        write(path, batch, data, config=config, feedback=asdict(feedback))

    def test_link_resume_and_finish(self):
        lp.generate(self.root, "L1", blocks=1)
        self.assertTrue((self.root/"L1/0.safetensors").samefile(self.c))
        self.assertEqual(self.calls, [1])
        with patch.object(lp, "read", wraps=read) as full:
            lp.generate(self.root, "L1")
            full.assert_called_once_with(self.root/"L1/1.safetensors")
        lp.generate(self.root, "L1")
        self.assertEqual(self.calls, [1, 2, 3])
        last, _, _ = read(self.root/"L1/3.safetensors")
        self.assertEqual((last.mode, last.requests[0].history), ("decode", 16386))

    def test_independent_owners_then_joint_decode(self):
        lp.generate(self.root, "L4", owner=3, blocks=1)
        lp.generate(self.root, "L4", owner=3)
        lp.generate(self.root, "L4", owner=1)
        self.assertEqual(self.calls, [3, 4, 1])
        lp.generate(self.root, "L4")
        self.assertEqual(self.calls, [3, 4, 1, 0, 2, 5])
        last, _, _ = read(self.root/"L4/5.safetensors")
        self.assertEqual([r.history for r in last.requests], [3, 4, 6, 8195])
        self.assertEqual(last.y, 4)

    def test_reject_wrong_source(self):
        batch, original, info = read(self.c)
        for field in ("config", "input", "position", "batch"):
            data, meta = dict(original), dict(info)
            if field == "config":
                meta[field] = {}
            elif field == "input":
                data["input"] = original["input"]+1
            elif field == "position":
                key = "state.0.1.44.position"
                data[key] = original[key]-1
            write(self.c, Batch(1, batch.requests) if field == "batch" else batch, data, **meta)
            with self.assertRaises(ValueError):
                lp.generate(self.root, "L1")
            self.assertFalse((self.root/"L1/0.safetensors").exists())
        self.assertFalse(self.calls)

    def test_hole_in_owner(self):
        lp.generate(self.root, "L4", owner=3)
        (self.root/"L4/3.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "missing an earlier prefix"):
            lp.generate(self.root, "L4")
        self.assertEqual(self.calls, [3, 4])
