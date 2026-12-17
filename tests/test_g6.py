"""G6 fixture, release plan and preflight checks. No model or accelerator."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from glm_mega import g6_inputs as fixture, g6_replay as replay
from glm_mega.inputs import Prompt
from glm_mega.protocol import Feedback
from glm_mega.reference import state_key
from glm_mega.snapshot import read, write


class G6Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        prompts = [Prompt("test",i,"",(10+i,20+i)) for i in range(3)]
        path = self.root/"inputs.json"
        path.write_text(json.dumps(dict(prompts=[asdict(p) for p in prompts],cases={})))
        self.logs = fixture.streams(self.root)
        self.config = {"inputs.json":sha256(path.read_bytes()).hexdigest()}
        self.calls = []
        for stub in [patch.object(fixture,"EOS",(0,)),patch.object(fixture,"Weights"),
                     patch.object(fixture.oracle,"version",return_value=self.config),
                     patch.object(fixture.oracle,"step",side_effect=self.step)]:
            stub.start()
            self.addCleanup(stub.stop)

    def step(self,weights,batch,ids,state,path,config):
        self.calls.append((batch.n,batch.y))
        owners = [fixture.IDS.index(r.request_id) for r in batch.requests]
        if batch.mode == "decode":
            self.assertEqual(ids.tolist(),[i+1 for i in owners])
            self.assertEqual(len(state),45*len(owners))
            self.assertEqual({v.item() for v in state.values()},{fixture.LENGTHS[i] for i in owners})
        else:
            self.assertEqual(state,{})
            self.assertEqual(ids.tolist(),[t for i in owners for t in self.logs[i]])
        samples = [([4,0,6][i] if batch.mode=="decode" else i+1)
                   for i in owners] if batch.y else []
        fb = Feedback.from_samples(batch,samples,[fixture.IDS[1]] if 0 in samples else [])
        ctrl,payload = fb.pack()
        logits = torch.zeros(batch.y,7)
        logits[range(batch.y),samples] = 1
        data = dict(input=ids,logits=logits,control=torch.tensor(list(ctrl),dtype=torch.uint8),
                    samples=torch.tensor(list(payload),dtype=torch.uint8))
        for r in batch.requests:
            for layer in range(45):
                data["state."+state_key(r,layer)+"position"] = torch.tensor([r.end])
        write(path,batch,data,config=config,feedback=asdict(fb),budget={"pp0":{"ms":2}})
        return fb,data,{}

    def test_rebuild_and_resume(self):
        fixture.generate(self.root)
        fixture.generate(self.root)
        self.assertEqual(self.calls,[(1408,3),(3,3),(1,1),(384,0),(2,2)])
        self.assertTrue((self.root/"G6-11/0.safetensors").samefile(self.root/"G6-14/0.safetensors"))
        for pages,steps in fixture.STEPS.items():
            records = {}
            for step in steps:
                b,data,meta = read(self.root/f"G6-{pages}"/f"{step}.safetensors")
                records[step] = fixture.feedback(b,data,meta),meta["budget"],(b,data,{})
            actions,counts = [],[]
            for cpu,action,step,ack,args in replay._schedule(self.logs,pages,records):
                actions.append(action)
                counts.append(sum(len(p.pages) for p in cpu.active.values()))
                if action == "release":
                    self.assertEqual(cpu.release.owners,tuple((i,1) for i in fixture.IDS[:2]))
                    self.assertEqual([len(cpu.active[i].pages) for i in fixture.IDS],[1,2,8])
                if args["confirmed"] == 2:
                    self.assertEqual([cpu.waiting[i].rebuild_to for i in fixture.IDS[:2]],[128,256])
                if step == 2:
                    self.assertEqual(len(cpu.delivered),4)
                    self.assertEqual(records[step][2][0].y,0)
            if pages == 14:
                self.assertEqual(actions,["run","blocked","run","drained"])
                self.assertEqual(counts,[11,11,14,0])
            else:
                self.assertEqual(actions,["run","blocked","release","release","run","run","run","drained"])
                self.assertEqual(counts,[11,11,11,11,9,3,5,0])
            self.assertEqual(sorted(cpu.delivered),sorted((i,1,t) for i,pair in
                zip(fixture.IDS,((1,4),(2,0),(3,6))) for t in pair))

    def test_early_eos_cannot_create_gap(self):
        batch,_ = fixture.plan(self.logs,11,0)
        first = Feedback.from_samples(batch,[1,0,3],[fixture.IDS[1]])
        with self.assertRaisesRegex(ValueError,"EOS"):
            fixture.plan(self.logs,11,1,first)

    def sessions(self):
        class Dev:
            epoch = 0

            def get(self,ptr,n,dtype):
                t = torch.arange(n,dtype=dtype) if ptr else torch.zeros(n,dtype=dtype)
                if not ptr and self.epoch:
                    t[3],t[5] = self.epoch,1
                return t
        return [SimpleNamespace(dev=Dev(),users=[],allocations=[],submissions={},active=True,
                       seq=4,acknowledged=4,counter=0,free=1,slots=128,limit=8192,page_limit=23)
                    for _ in range(4)]

    def test_refuse_nonempty_session_before_reservation(self):
        sessions = self.sessions()
        stage = SimpleNamespace(depth=24,sessions=sessions)
        self.assertEqual(replay._Trial(stage,None,11,self.logs,{}).base,12)
        sessions[3].seq += 1
        with self.assertRaisesRegex(ValueError,"acknowledged"):
            replay._Trial(stage,None,11,self.logs,{})

    def test_failed_release_drains_only_an_agreed_epoch(self):
        sessions = self.sessions()
        calls = []
        stage = SimpleNamespace(depth=24,sessions=sessions,command=lambda **args:calls.append(args))
        trial = replay._Trial(stage,None,11,self.logs,{})
        for s in sessions[:3]:
            s.dev.epoch = 2
        trial.drain()
        self.assertEqual(calls,[])
        sessions[3].dev.epoch = 2
        trial.drain()
        self.assertEqual(calls,[dict(kind=2,release_epoch=2,confirmed=2)])

    def test_owner_index_and_first_difference(self):
        batch,_ = fixture.plan(self.logs,11,0)
        first = Feedback.from_samples(batch,[1,2,3])
        base,x = fixture.plan(self.logs,14,1,first)
        after,y = fixture.plan(self.logs,11,1,first)
        def tensors(ids):
            result = dict(input=ids)
            result.update({f"shard.{i}":ids for i in range(4)})
            for layer in range(24):
                for field in ("attn.output","ffn.pre","ffn.output","router","ids","prob","selected"):
                    result[f"{layer}.{field}"] = ids
                for rank in range(4):
                    for field in ("conv","vk"):
                        result[f"{rank}.{layer}.{field}"] = ids
                    for j,v in enumerate(ids):
                        for field in ("kv","pools","tail"):
                            result[f"{rank}.{layer}.{field}.{j}"] = v
            return result
        left,right = (base,tensors(x),{}),(after,tensors(y),{})
        def boundary(parts):
            return SimpleNamespace(hidden=parts[0],residual=parts[1],post=parts[2],comb=parts[3])
        with patch.object(replay.Boundary,"unpack",side_effect=boundary):
            replay._same_owner(left,right)
            right[1]["3.7.pools.0"] = y[0]+1
            with self.assertRaisesRegex(ValueError,"owner 600002 3.7.pools"):
                replay._same_owner(left,right)
