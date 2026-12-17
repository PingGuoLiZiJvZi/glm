"""G2 schedule, causal inputs and restart checks with tiny CPU state."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from glm_mega import g2_inputs as g2
from glm_mega.inputs import Prompt, schedule
from glm_mega.protocol import Feedback
from glm_mega.reference import state_key
from glm_mega.snapshot import read, write


class G2Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root/"G2"
        self.prompts = [Prompt("fixture", i, "", (i, i+10, i+20)) for i in range(64)]
        frozen = {"D64":schedule("D64", [(4096,1)]*64, self.prompts)}
        self.done = set()
        self.calls = []
        (self.root/"prefix-4096").mkdir()
        for i in range(63):
            (self.root/"prefix-4096"/f"{i}.safetensors").touch()
        for mock in (patch.object(g2, "Weights"), patch.object(g2, "EOS", (3,)),
                     patch.object(g2, "load", return_value=(self.prompts, frozen)),
                     patch.object(g2, "_fields", return_value={"tiny":((2,),torch.int32)}),
                     patch.object(g2.g1_inputs, "prefixes", side_effect=self.prefixes),
                     patch.object(g2.oracle, "version", return_value={"seed":5300}),
                     patch.object(g2.oracle, "step", side_effect=self.step)):
            mock.start()
            self.addCleanup(mock.stop)

    @staticmethod
    def state(owner, end):
        data = {}
        for i in range(45):
            base = f"{owner}.1.{i}."
            data[base+"position"] = torch.tensor([end], dtype=torch.int32)
            data[base+"tiny"] = torch.tensor([owner, end], dtype=torch.int32)
        return data

    def prefixes(self, root, prompts, frozen, count, config):
        for i in range(count):
            yield g2.g1_inputs.prefix_path(root, i), self.state(i, 4096)

    def step(self, weights, batch, ids, state, path, config):
        self.calls.append(batch)
        data = {"input":ids}
        self.assertEqual(len(state), sum(bool(r.history) for r in batch.requests)*45*2)
        for r in batch.requests:
            if r.history:
                self.assertEqual(state[state_key(r,44)+"tiny"].tolist(), [r.request_id, r.history])
            data.update({"state."+k:v for k,v in self.state(r.request_id,r.end).items()})
        sampled = [r.request_id for r in batch.requests if r.sample]
        tokens = [3 if i in self.done else 1+i%2 for i in sampled]
        fb = Feedback.from_samples(batch, tokens, self.done.intersection(sampled))
        ctrl, samples = fb.pack()
        logits = torch.zeros(batch.y, 4)
        logits[range(batch.y), tokens] = 1
        data.update(logits=logits, control=torch.tensor(list(ctrl), dtype=torch.uint8),
                    samples=torch.tensor(list(samples), dtype=torch.uint8))
        write(path, batch, data, config=config, feedback=asdict(fb))
        return fb, data, {}

    def test_resume_and_single_prompt_sample(self):
        g2.generate(self.root, through=63)
        first = self.directory/"63.safetensors"
        inode = first.stat().st_ino
        g2.generate(self.root)
        self.assertEqual(first.stat().st_ino, inode)
        self.assertEqual(g2.g1_inputs.prefixes.call_count, 1)
        self.assertTrue((self.directory/"62.safetensors").samefile(g2.g1_inputs.prefix_path(self.root,62)))
        self.assertEqual([(b.n,b.graph,b.y) for b in self.calls],
                         [(8192,8192,63),(8192,8192,62),(126,128,1)])
        stream,records = [],[]
        for i, offset in zip(g2.STEPS, (0,8129,16259)):
            batch, data, _ = read(self.directory/f"{i}.safetensors")
            records.append((batch,data["input"].clone()))
            p = batch.requests[-1]
            self.assertEqual((p.history,p.offset,p.last), (offset,offset,i==65))
            self.assertEqual(len(data["samples"]), 4*batch.y)
            stream.extend(data["input"][-p.length:].tolist())
            if i == 63:
                self.assertEqual(data["input"][:63].tolist(),
                                 [p.tokens(4097)[-1] for p in self.prompts[:63]])
            if i == 64:
                self.assertEqual(data["input"][:62].tolist(), [1+j%2 for j in range(1,63)])
        self.assertEqual(tuple(stream), g2.prefill_tokens(self.root, "G2")[(63,1)])
        self.assertEqual(tuple(stream),g2.replay_prompt(self.directory,records)[g2.PROMPT])
        for i in (1,2):
            token=records[i][1]
            token[-1]+=1
            with self.assertRaisesRegex(ValueError, "G2 prompt"):
                g2.replay_prompt(self.directory,records)
            token[-1]-=1
        self.assertEqual(g2.max_tokens()[(0,1)], 1)
        self.assertEqual(g2.max_tokens()[(63,1)], 1)
        self.assertEqual(g2.max_tokens()[(1,1)], 2)

    def test_eos_adjusts_next_cut(self):
        self.done = {17}
        g2.generate(self.root)
        second, last = self.calls[1:]
        self.assertNotIn(17, [r.request_id for r in second.requests])
        self.assertEqual([r.request_id for r in second.requests[:-1]], [i for i in range(1,63) if i!=17])
        self.assertEqual((second.y, second.requests[-1].length, last.n, last.y), (61,8131,125,1))

    def test_bad_feedback_stops_before_continuation(self):
        g2.generate(self.root, through=63)
        path = self.directory/"63.safetensors"
        batch, data, meta = read(path)
        data["logits"][1,0] = 2
        write(path, batch, data, **meta)
        with self.assertRaisesRegex(ValueError, "greedy sampling"):
            g2.generate(self.root)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((self.directory/"64.safetensors").exists())
