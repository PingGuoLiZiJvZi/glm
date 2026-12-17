"""Exercise G3 generation and replay with small CPU records and no accelerator."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from glm_mega import g3_inputs as fixture, g3_replay as replay
from glm_mega.admission import Card
from glm_mega.inputs import Prompt
from glm_mega.protocol import Feedback
from glm_mega.reference import state_key
from glm_mega.scheduling import Scheduler
from glm_mega.snapshot import compare, read, write


def sample(batch):
    tokens = [1+i%5 for i in range(batch.y)]
    if batch.batch_id == 0:
        tokens[5] = 0
    done = [r.request_id for r,t in zip(batch.requests,tokens) if t==0]
    fb = Feedback.from_samples(batch,tokens,done)
    ctrl, payload = fb.pack()
    logits = torch.zeros(batch.y,6)
    logits[range(batch.y),tokens] = 1
    return fb, dict(logits=logits,control=torch.tensor(list(ctrl),dtype=torch.uint8),
                    samples=torch.tensor(list(payload),dtype=torch.uint8))


class Session:
    def __init__(self, stage, rank):
        self.stage, self.r, self.dev = stage, rank, self
        self.capacity, self.slots, self.page_limit = 258,128,129
        self.active, self.seq, self.acknowledged = True,0,0
        self.users, self.allocations, self.shards = [],[],[1,2]
        self.pages = 0
        self.memory = {0:torch.zeros((128,8192),dtype=torch.int32)}
        self.rows = torch.zeros((258,32),dtype=torch.int32)

    def offer(self, rid, tokens, generation, limit):
        i = len(self.users)
        if not self.r:
            self.stage.cpu.enqueue(rid,tokens,generation=generation,max_new_tokens=limit)
        self.users.append((rid,generation))
        self.allocations.append((rid,len(tokens)+limit))
        self.memory[rid] = list(tokens)
        self.rows[i,[1,3,5,8,10]] = torch.tensor([-1,len(tokens),limit,rid,generation],dtype=torch.int32)
        return i

    def state(self):
        return self.rows[:len(self.users)]

    def get(self, ptr, shape, dtype):
        x = self.memory[ptr]
        return x if isinstance(x,torch.Tensor) else torch.tensor(x,dtype=dtype)


class Stage:
    def __init__(self, records):
        self.replay = SimpleNamespace(records=records,check_files=lambda d:None)
        self.cpu = Scheduler([[Card(1<<36,129)]*4 for _ in range(2)],eos=(0,))
        self.sessions = self.programs = [Session(self,r) for r in range(4)]
        self.depth, self.steps, self.reports = 24, 7, []
        self.banks, self.slots, self.corrupt = {},{},False

    def command(self, *, feedback=None, kind=1, batch_id=None):
        if feedback:
            self.cpu.commit(replace(feedback,batch_id=self.banks.pop(feedback.batch_id)[0]))
            for c in feedback.commits:
                for s in self.sessions:
                    row = s.rows[s.users.index((c.request_id,c.generation))]
                    row[2],row[6] = c.position,0
                    row[15] += 1
                    s.memory[c.request_id].append(c.token)
                    if c.request_id not in self.cpu.active:
                        row[0],row[1] = 3,-1
                if c.request_id not in self.cpu.active:
                    del self.slots[c.request_id]
        out = SimpleNamespace(status=[0]*16)
        work = self.cpu.next_batch() if kind == 1 else None
        if work:
            step = work.batch.batch_id
            bank = int(any(i==0 for _,i in self.banks.values()))
            self.banks[batch_id] = (step,bank)
            out.action, out.status[11] = "run",bank
            req = tuple(replace(r,pages=()) for r in work.batch.requests)
            out.batch = replace(work.batch,batch_id=batch_id,requests=req)
            out.owners = tuple(self.sessions[0].users.index((r.request_id,r.generation)) for r in req)
            for i,r in zip(out.owners,work.batch.requests):
                if r.request_id not in self.slots:
                    self.slots[r.request_id] = min(set(range(128))-set(self.slots.values()))
                slot = self.slots[r.request_id]
                for s in self.sessions:
                    row = s.rows[i]
                    row[0],row[1],row[6],row[7] = 2,slot,r.end,batch_id
                    s.memory[0][slot,:len(r.pages)] = torch.tensor(r.pages)
            out.slots = tuple(self.slots[r.request_id] for r in req)
            for s in self.sessions:
                s.memory[s.shards[bank]] = torch.tensor([step,s.r],dtype=torch.uint8)
                if self.corrupt and step == 2:
                    s.memory[s.shards[1-bank]][0] = 99
            self.steps += 1
        else:
            out.action = "blocked" if self.banks else "drained"
        out.status[6:9] = [sum(len(p.pages) for p in self.cpu.active.values()),
                           len(self.cpu.active),len(self.cpu.flights)]
        return [out]*4

    def record(self, outcomes, plan, scenario, phase, ref, failure=None):
        self.reports.append(dict(graph=outcomes[0].batch.graph,failure=failure))

    def clear_replay(self):
        if self.cpu.active or self.cpu.waiting or self.cpu.flights:
            raise AssertionError("premature replay reset")


class G3Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root/"G3"
        prompts = [Prompt("fixture",i,"",(i+10,i+20,i+30)) for i in range(200)]
        self.queue = fixture.offers(prompts)
        f = self.root/"inputs.json"
        f.write_text(json.dumps(dict(prompts=[asdict(p) for p in prompts],cases={})))
        self.config = {"inputs.json":sha256(f.read_bytes()).hexdigest()}
        stub = patch.object(fixture,"EOS",(0,))
        stub.start()
        self.addCleanup(stub.stop)

    def test_resume_for_mixed_batch(self):
        calls = []
        def step(weights,batch,ids,state,path,config):
            calls.append(batch.batch_id)
            fb, data = sample(batch)
            data["input"] = ids
            for r in batch.requests:
                for layer in range(45):
                    key = state_key(r,layer)+"position"
                    if r.history:
                        self.assertEqual(state[key].item(),r.history)
                    data["state."+key] = torch.tensor([r.end],dtype=torch.int32)
            write(path,batch,data,config=config,feedback=asdict(fb))
            return fb,data,{}

        with patch.object(fixture,"Weights"), patch.object(fixture.oracle,"step",side_effect=step), \
                patch.object(fixture.oracle,"version",return_value=self.config):
            fixture.generate(self.root,[0])
            fixture.generate(self.root,[2])
        self.assertEqual(calls,[0,2])
        batch, data, _ = read(self.directory/"2.safetensors")
        remaining = [i for i in range(2,64) if i!=5]
        self.assertEqual([r.request_id for r in batch.requests[:-2]], [self.queue[i].rid for i in remaining])
        self.assertEqual([r.length for r in batch.requests[-2:]],[12,129])
        self.assertEqual(data["input"][:61].tolist(), [1+i%5 for i in remaining])

    def stage(self):
        records = {}
        first = None
        for i in fixture.STEPS:
            batch, ids = fixture.plan(self.queue,i,first)
            fb, data = sample(batch)
            if i == 0:
                first = fb
            data["input"] = ids
            budget = {"pp0":{"ms":1.}}
            meta = dict(config=self.config,budget=budget,
                        feedback=dict(batch_id=i,commits=[asdict(c) for c in fb.commits]))
            ref = {f"shard.{r}":torch.tensor([i,r],dtype=torch.uint8) for r in range(4)}
            ref["input"] = ids.clone()
            records[self.directory,i] = (batch,data,meta),(batch,ref,dict(source=self.config,budget=budget))
        return Stage(records)

    @staticmethod
    def verify(programs, batch, directory, step, *, frozen, slots, bank):
        for p in programs:
            compare(step,23,"new",frozen[1][f"shard.{p.r}"],p.memory[p.shards[bank]])
        return frozen[2]["budget"]

    def test_two_flights_and_refill(self):
        stage = self.stage()
        with patch.object(replay,"verify",side_effect=self.verify):
            replay.run(stage,self.directory)
        self.assertEqual([r["bank"] for r in stage.reports],[0,1,0,0,1])
        final = stage.reports[-1]
        self.assertEqual(final["g3_eos"],[self.queue[5].rid])
        self.assertEqual(len(final["g3_at_limit"]),257)
        self.assertEqual([e["active"] for e in final["g3_control"]],
                         [64,128,128,127,64,0,64,128,64,0])
        self.assertEqual(len(set(stage.sessions[0].users)),258)

    def test_held_bank_overwrite(self):
        stage = self.stage()
        stage.corrupt = True
        with patch.object(replay,"verify",side_effect=self.verify), self.assertRaisesRegex(ValueError,"held bank"):
            replay.run(stage,self.directory)
        self.assertFalse(stage.cpu.flights)
        self.assertIn("held bank",stage.reports[-1]["failure"])

    def test_bad_offer_capacity_and_prompt_rejected_before_submission(self):
        stage = self.stage()
        stage.sessions[0].capacity = 256
        with self.assertRaisesRegex(ValueError,"258"):
            replay.run(stage,self.directory)
        stage.sessions[0].capacity = 258
        stage.replay.records[self.directory,2][0][1]["input"][-1] += 1
        with self.assertRaisesRegex(ValueError,"CPU input"):
            replay.run(stage,self.directory)
        self.assertFalse(stage.sessions[0].users)
