from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from glm_mega import oracle
from glm_mega.protocol import Batch, Feedback, Request
from glm_mega.snapshot import write


class ExtendTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)/"natural-0"
        self.r = Request(0, 1, 0, 2, False, True)
        self.chunks = [((self.r,), [7, 8])]
        self.config = {"seed": 5300}

    def save(self, batch, ids, path, *, offset=0, token=4):
        r = batch.requests[0]
        fb = Feedback.from_samples(batch, [token])
        control, samples = fb.pack()
        data = dict(input=ids, control=torch.tensor(list(control), dtype=torch.uint8),
                    samples=torch.tensor(list(samples), dtype=torch.uint8),
                    logits=torch.arange(5.).view(1, 5))
        for layer in range(45):
            data["state."+oracle.state_key(r, layer)+"position"] = torch.tensor([r.end+offset])
        write(path, batch, data, config=self.config, feedback=asdict(fb))
        return fb, data, {}

    def test_invalid_source(self):
        path = self.directory/"0.safetensors"
        for change, message in ((dict(offset=1), "prefix"), (dict(token=2), "feedback"),
                                (dict(generation=2), "batch"), (dict(ids=[7, 9]), "input"),
                                (dict(config={}), "configuration")):
            with self.subTest(message):
                r = replace(self.r, generation=change.pop("generation", 1))
                ids = torch.tensor(change.pop("ids", [7, 8]), dtype=torch.int32)
                config = change.pop("config", self.config)
                self.save(Batch(0, (r,)), ids, path, **change)
                with self.assertRaisesRegex(ValueError, message):
                    oracle.resume(self.directory, 0, self.chunks, config)

    def test_extend_only_and_no_overwrite(self):
        self.save(Batch(0, (self.r,)), torch.tensor([7, 8], dtype=torch.int32),
                  self.directory/"0.safetensors")
        args = SimpleNamespace(case="natural-0", root=self.directory.parent, sdot=False,
                               replay=None, extend=0, decode=2, keep=[])
        def step(w, batch, ids, state, path, config, keep):
            self.assertEqual(batch.requests[0].history, 1 + batch.batch_id)
            self.assertEqual(ids.tolist(), [4])
            return self.save(batch, ids, path)
        with patch.object(oracle, "load", return_value=([SimpleNamespace(tokens=lambda: [7, 8])], {})), \
                patch.object(oracle, "Weights"), patch.object(oracle, "version", return_value=self.config), \
                patch.object(oracle, "step", side_effect=step) as calls:
            oracle.generate(args)
            self.assertEqual([c.args[1].batch_id for c in calls.call_args_list], [1, 2])
            _, fb = oracle.resume(self.directory, 2, self.chunks, self.config)
            self.assertEqual(fb.commits[0].position, 4)
            with self.assertRaises(FileExistsError):
                oracle.generate(args)
            self.assertEqual(calls.call_count, 2)
