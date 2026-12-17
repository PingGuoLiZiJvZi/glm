"""Small host fixtures for the two C8192 chunks; no model or NPU."""
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import torch

from glm_mega import prompt_reuse as reuse, stage
from glm_mega.inputs import Prompt, schedule
from glm_mega.protocol import Batch, Feedback, Request
from glm_mega.reference import state_key
from glm_mega.snapshot import describe, read, write


@unittest.skipUnless(Path("build/libglm_int_mm.so").is_file(), "build CPU SDOT first")
class PromptReuseTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root/"C8192"
        prompt = Prompt("test", 0, "", (4,9,27))
        self.tokens = prompt.tokens(8193)
        frozen = schedule("C8192", [(0,8192)], [prompt])
        (self.root/"inputs.json").write_text(json.dumps(
            dict(prompts=[asdict(prompt)], cases={"C8192":frozen})))
        self.old = Batch(0, (Request(0,1,0,8192,False,True),))
        self.config = dict(integer_backend="sdot",
                           integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
        self.source = self.root/"P8192"
        self.manifest = {"pp0":{"limit_ms":1.}, "old":{"3":0}}
        for mock in (patch.object(reuse,"version",return_value={}),
                     patch.object(reuse,"reference_budget",return_value=self.manifest)):
            mock.start()
            self.addCleanup(mock.stop)

    def save_source(self, ordered=False, bad_input=False):
        ids = torch.tensor(self.tokens[:8192],dtype=torch.int32)
        if bad_input:
            ids[-1] += 1
        data = dict(input=ids)
        events = {}
        for i in range(3,24 if ordered else 45):
            routes = torch.arange(8).view(1,8).clone()
            if ordered:
                data[f"{i}.ids"] = routes
                for r in range(4):
                    events[f"{r}.{i}.ids"] = describe(routes)
            else:
                data[f"trace.{i}.gate.ids"] = routes
                events[f"{i}.gate.ids"] = describe(routes)
        if ordered:
            write(self.source/"ordered-0.safetensors", self.old, data, events=events,
                  source=self.config, budget=self.manifest, prefix={}, code={"ordered.py":"test"})
            return
        for i in range(45):
            data["state."+state_key(self.old.requests[0],i)+"position"] = torch.tensor([8192])
        data["hidden"] = torch.ones(1,1)
        events["44.hidden"] = describe(data["hidden"])
        write(self.source/"0.safetensors", self.old, data, events=events, config=self.config,
              budget=self.manifest)

    def fake_step(self, weights, batch, ids, state, path, config):
        self.assertEqual(config, self.config)
        self.assertEqual(batch, Batch(1,(Request(0,1,8192,1,False,True,8192),)))
        self.assertEqual(ids.tolist(), [self.tokens[-1]])
        self.assertEqual(len(state), 45)
        a = torch.ones(8,16,dtype=torch.int8)
        self.assertTrue(torch.all(torch._int_mm(a,a.T)==16))
        ctrl, samples = Feedback.from_samples(batch,[444]).pack()
        values = dict(input=ids, control=torch.tensor(list(ctrl),dtype=torch.uint8),
                      samples=torch.tensor(list(samples),dtype=torch.uint8))
        write(path,batch,values,config=config)

    def test_two_real_chunks_one_sample(self):
        self.save_source()
        with patch.object(reuse,"step",side_effect=self.fake_step) as step, \
                patch.object(reuse,"read",wraps=read) as calls:
            reuse.derive(self.root,"C8192",None)
            step.assert_called_once()
            calls.assert_called_once_with(self.source/"0.safetensors")
        batch, data, info = read(self.directory/"0.safetensors")
        self.assertEqual(batch.requests[0], replace(self.old.requests[0],last=False))
        self.assertEqual(data["samples"].numel(),0)
        self.assertEqual(data["logits"].shape,(0,154880))
        self.assertEqual(info["events"]["44.logits"],describe(data["logits"]))
        self.assertEqual(Feedback.unpack(batch,bytes(data["control"]),b""),
                         Feedback.from_samples(batch,[]))
        with self.assertRaises(FileExistsError):
            reuse.derive(self.root,"C8192",None)
        self.check_stage()

    def check_stage(self):
        obj = stage.Stage.__new__(stage.Stage)
        obj.depth, obj.steps = 5, 0
        obj.programs, obj.reports = [], []
        owner = [0]*32
        def offer(rid, tokens, generation, limit):
            self.assertEqual((rid,generation,limit),(0,1,1))
            self.assertEqual(tokens,self.tokens)
        obj.sessions = [SimpleNamespace(offer=offer,users=[(0,1)],state=lambda:[owner])]
        def command(*, feedback, batch_id=None, row_limit=None, kind=1, times=None):
            self.assertIsNone(times)
            if kind == 2:
                self.assertEqual(feedback.commits[0].token,444)
                owner[0],owner[2],owner[6],owner[15] = 3,8193,0,1
                return [SimpleNamespace(action="drained")]
            if batch_id == 0:
                req = Request(0,1,0,8192,False,False)
                self.assertIsNone(feedback)
            else:
                self.assertIsNone(feedback.commits[0].token)
                req = Request(0,1,8192,1,False,True,8192)
            self.assertEqual(row_limit,req.length)
            obj.steps += 1
            owner[0],owner[2],owner[6] = 2,req.history,req.end
            return [SimpleNamespace(batch=Batch(batch_id,(req,)),owners=(0,),status=[0]*12)]
        obj.command = command
        obj.clear_replay = lambda paused, reserved=0:self.assertEqual((paused,reserved),((),0))
        with patch.object(stage,"compare_front"), patch("glm_mega.replay_inputs.read",wraps=read) as reads:
            obj.replay = stage.ReplayInputs(self.root,["C8192"],compact=True)
            obj.run_case(self.directory,[0,1])
            self.assertEqual(reads.call_count,2)
        self.assertEqual(obj.steps,2)

    def test_ordered_origin_and_wrong_input(self):
        self.save_source(ordered=True)
        reuse.derive(self.root,"C8192",None,ordered_only=True)
        b, _, info = read(self.directory/"ordered-0.safetensors")
        self.assertEqual(b.y,0)
        self.assertEqual(info["code"],{"ordered.py":"test"})
        self.assertEqual(info["reused_from"],"P8192/ordered-0.safetensors")
        self.save_source(bad_input=True)
        with self.assertRaisesRegex(ValueError,"ids"):
            reuse.derive(self.root,"C8192",None)
        self.assertFalse((self.directory/"0.safetensors").exists())
