"""G6 single-card resident state comparison, without model weights.

./dev.sh --probe9 python3 -m glm_mega.g36_rebuild_test

Run the same three token logs with 14 pages, then 11. Only the latter
must evict, rebuild and resume. Inputs to op12 and op20 are deterministic
projections indexed by token ID. Check device token placement separately.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from .admission import Card
from .protocol import Feedback
from .resident import Session, freeze
from .runtime import Program, devices
from .scheduling import Scheduler
from .snapshot import compare
from .verify_front import _gather


BF, FP, I = torch.bfloat16, torch.float32, torch.int32
PROMPTS = (tuple(range(128)), tuple(range(128,384)), tuple(range(384,1408)))
SAMPLES = ((1408,1411,1414), (1409,1412,1415), (1410,1413))
LIMIT = 2048


class Probe(Program):
    def __init__(self, dev, pages):
        super().__init__(dev)
        rng = torch.Generator().manual_seed(5306)
        def random(*shape):
            return torch.randn(*shape, generator=rng)
        self.ids = dev.alloc(LIMIT*4)
        self.inputs = []
        def feature(width):
            ptr = dev.alloc(LIMIT*width*2)
            self.inputs.append((ptr, random(1416,width).bfloat16()))
            return ptr

        self.conv = dev.alloc(3*18432*2, zero=True)
        self.vk = dev.alloc(3*262144*4, zero=True)
        self.y = dev.alloc(LIMIT*2048*2)
        self.add("kda", 12, feature(6416), feature(2048), feature(2048),
                 dev.put(random(4,3,16,128).bfloat16()), dev.put(random(16)),
                 dev.put(random(16,128)), dev.put(torch.ones(128,dtype=BF)),
                 self.conv, self.vk, self.y)
        self.kv = dev.alloc(pages*128*1024, zero=True)
        self.pool = dev.alloc(pages*32*256, zero=True)
        self.tail = dev.alloc(3*3072, zero=True)
        self.selected = dev.alloc(LIMIT*2056*4)
        table = dev.put(torch.full((3,8192), -1, dtype=I))
        self.add("indexer", 20, feature(128), feature(128), feature(4096), feature(32),
                 feature(512), dev.put(random(128)), dev.put(random(128)), dev.put(random(4,128)),
                 self.kv, self.pool, self.tail, table, 8192, self.selected, dev.alloc(40*1024*4))
        freeze(self, LIMIT)
        self.s = Session(self, 3, pages, limit=LIMIT, page_table=table)

    def prepare(self, tokens):
        ids = torch.tensor(tokens)
        for dst, table in self.inputs:
            self.dev.put(table[ids], dst)

    def observe(self, out, ref, baseline):
        d, b = self.dev, out.batch
        tables = d.get(self.s.pages, (3,8192), I)
        y = d.get(self.y, (b.n,2048))
        sel = d.get(self.selected, (b.n,2056), I)
        start = 0
        used = set()
        for slot, req in zip(out.slots,b.requests,strict=True):
            rid, end = req.request_id, req.end
            rows = slice(start,start+req.length)
            start += req.length
            pages = tables[slot,:(end+127)//128].tolist()
            if (min(pages) < 0 or max(pages) >= self.s.page_limit or used.intersection(pages)
                    or len(set(pages)) != len(pages)):
                raise ValueError("invalid live page mapping")
            used.update(pages)
            values = dict(conv=d.get(self.conv+slot*36864,(3,3,16,128)),
                          vk=d.get(self.vk+slot*1048576,(16,128,128),FP),
                          kv=_gather(d,self.kv,pages,128,end,(512,),BF),
                          pools=_gather(d,self.pool,pages,32,end//4,(128,),BF),
                          tail=d.get(self.tail+slot*3072,(3,2,128),FP),
                          output=y[rows], selected=sel[rows])
            if baseline:
                ref[rid,end] = values
                continue
            # The 256-token owner's reconstruction is deliberately split
            # 127+129. The first partial tail feeds the next completed pool.
            expect = ref[rid,max(end,len(PROMPTS[rid]))]
            for k, actual in values.items():
                if k in ("conv","vk","tail") and (rid,end) not in ref:
                    continue
                want = expect[k]
                if k in ("kv","pools"):
                    want = want[:len(actual)]
                if k in ("output","selected") and end <= len(PROMPTS[rid]):
                    want = want[req.history:end]
                compare(b.batch_id,"rebuild",f"{rid}.{end}.{k}",want,actual)


def replay(dev, pages, ref):
    program = Probe(dev, pages)
    s = program.s
    limits = [[Card(1 << 36) for _ in range(4)] for _ in range(2)]
    limits[1][3] = Card(1 << 36, pages=pages)
    cpu = Scheduler(limits)
    for i, tokens in enumerate(PROMPTS):
        s.offer(i,tokens,max_tokens=len(SAMPLES[i]))
        cpu.enqueue(i,tokens,max_new_tokens=len(SAMPLES[i]))

    pending = None
    def command(**kwargs):
        nonlocal pending
        out = s.command(**kwargs)
        pending = out.batch
        return out

    ack, row_limit = None, LIMIT
    cuts = []
    s.start()
    try:
        while True:
            prediction = cpu.next_batch([ack] if ack else (), row_limit=row_limit)
            if prediction is None and cpu.release:
                o = command(feedback=ack)
                epoch = cpu.release.epoch
                assert o.action == "release" and o.status[6:10] == [11,3,0,epoch]
                assert cpu.release.owners == ((0,1),(1,1)) and s.state()[:,0].tolist() == [4,4,1]
                before = dev.get(s.pages,(3,8192),I)
                cpu.confirm_release(epoch,0)
                o = command(release_epoch=epoch,confirmed=1)
                assert o.action == "release" and o.status[6:10] == [11,3,0,epoch]
                compare(epoch,"release","reserved",before,dev.get(s.pages,before.shape,I))
                cpu.confirm_release(epoch,1)
                o = command(kind=2,release_epoch=epoch,confirmed=2)
                assert o.action == "drained" and o.status[6:10] == [8,1,0,0]
                # Only the two released slots may be overwritten. Require a
                # real rebuild even when a request gets its former slot back.
                dev.put(torch.full((2,18432),-61.,dtype=BF),program.conv)
                dev.put(torch.full((2,262144),-37.,dtype=FP),program.vk)
                dev.put(torch.full((2,768),-19.,dtype=FP),program.tail)
                ack, row_limit = None, 256
                continue
            if prediction is None:
                assert not cpu.active and not cpu.waiting
                done = command(kind=2,feedback=ack)
                assert done.action == "drained" and done.status[6:9] == [0,0,0]
                break
            expected = prediction.batch
            program.prepare(prediction.tokens)
            o = command(feedback=ack,batch_id=expected.batch_id,row_limit=row_limit)
            assert o.batch == replace(expected, requests=tuple(replace(r,pages=()) for r in expected.requests))
            compare(expected.batch_id,"control","tokens",torch.tensor(prediction.tokens,dtype=I),
                    dev.get(program.ids,expected.n,I))
            program.observe(o, ref, pages == 14)
            cuts.append((expected.n, expected.y))
            tokens = [SAMPLES[r.request_id][r.end-len(PROMPTS[r.request_id])]
                      for r in expected.requests if r.sample]
            ack = Feedback.from_samples(o.batch,tokens)
            row_limit = LIMIT

        assert cuts == ([(1408,3),(3,3),(2,2)] if pages == 14 else
                        [(1408,3),(256,1),(130,1),(2,2),(1,1)])
        for i, (ptr, size) in enumerate(s.allocations):
            log = PROMPTS[i]+SAMPLES[i]
            assert size == len(log) and s.state()[i,[0,2,15]].tolist() == [3,len(log)-1,len(SAMPLES[i])]
            compare(i,"final","token log",torch.tensor(log,dtype=I),dev.get(ptr,size,I))
        print("G6 pages",pages,"(rows,Y)",cuts,"delivered",len(cpu.delivered),flush=True)
    finally:
        if s.active and s.seq == s.acknowledged:
            ack = Feedback.from_samples(pending,[0]*pending.y) if pending else None
            epoch, _, bits = dev.get(s.counter+3*4,3,I).tolist()
            if command(kind=3,feedback=ack,release_epoch=epoch,confirmed=3^bits if epoch else 0).action != "exit":
                raise RuntimeError("G6 probe did not exit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    args = parser.parse_args()
    with devices(args.library) as (d,):
        reference = {}
        replay(d,14,reference)
        replay(d,11,reference)
    print("KDA, KV, pools, tails, selected positions and token logs match the unpressured run")
