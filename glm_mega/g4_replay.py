"""Derive a G4 control input from real, common-prefix measurements.

The group passes all seven durations and the full 8193-token prompt. The
expected graph identifies a local reference only. The device chooses the
block before any arithmetic starts and reports the available row count.
"""
from statistics import median
from pathlib import Path

from .admission import Card, choose
from .budget import PREFILL
from .protocol import Progress
from .snapshot import compare

CASES = ("D32", *(f"M{n}" for n in PREFILL))
DECODE_PAGES = 32 * (4096//128)
GROWTH = 32


def measured(reports, version, scope):
    """Use the three full steady measurements. Retain all sample identities."""
    times, ids = {}, {}
    for n in PREFILL:
        rows = [r for r in reports if r["scenario"]==f"M{n}" and r["phase"]=="steady"]
        if len(rows)!=3 or len({r["batch_id"] for r in rows})!=3:
            raise ValueError(f"G4 requires three distinct steady M{n} batches")
        for r in rows:
            if (r["version"]!=version or r["scope"]!=scope or not r["correct"]
                    or not r["graph_ok"] or r["graph"]!=n or r["d"]!=32
                    or r["y"]!=32 or r["p"]!=n-32 or r["rebuilt"]
                    or [tuple(x) for x in r["req"]]!=[(4096,1)]*32+[(0,n-32)]
                    or not 0<r["ms"]<2**31/1e6):
                raise ValueError(f"G4 invalid M{n} curve source")
        times[n] = median(r["ms"] for r in rows)
        ids[n] = [r["batch_id"] for r in rows]
    return times, ids


def check_inputs(replay, root):
    """Prove the M points differ only in the last owner's prompt cut."""
    reference = None
    for name in reversed(CASES):
        directory = Path(root)/name
        (batch, data, meta), ref = replay.records[directory,32]
        if reference is None:
            reference = batch,data,meta,ref
        full,tensors,source,ordered = reference
        tail = batch.requests[32:]
        if (batch.requests[:32]!=full.requests[:32] or batch.graph!=int(name[1:])
                or batch.row_map!=tuple(range(batch.n)) or batch.n!=batch.graph
                or batch.y!=32 or meta["config"]!=source["config"]
                or ref[2]["prefix"]!=ordered[2]["prefix"]
                or (name=="D32" and tail) or (name!="D32" and
                    (len(tail)!=1 or tail[0].request_id!=full.requests[32].request_id
                     or tail[0].generation!=full.requests[32].generation
                     or tail[0].last or tail[0].history or tail[0].decode))):
            raise ValueError(f"G4 different owners, history or shape for {name}")
        compare(32,0,f"G4 {name} token prefix",tensors["input"][:batch.n],data["input"])


def saved_curve(root, path, version):
    """Use one earlier set of acknowledged M trials without resubmitting them."""
    import json
    from hashlib import sha256
    from types import SimpleNamespace
    from .snapshot import read
    payload = path.read_bytes()
    reports = json.loads(payload)["reports"]
    times, ids = measured(reports, version, "pp0")
    inputs = {}
    for name in CASES:
        directory = root/name
        cpu, ordered = (read(directory/f, include=lambda k:k=="input")
                        for f in ("32.safetensors","ordered-32.safetensors"))
        if cpu[0]!=ordered[0] or cpu[2]["config"]!=ordered[2]["source"]:
            raise ValueError(f"G4 source changed for {name}")
        compare(32,0,name,cpu[1]["input"],ordered[1]["input"])
        inputs[directory,32] = cpu,ordered
        for i in ids.get(int(name[1:]),()):
            r = reports[i]
            if (r["batch_id"]!=i or r["scenario"]!=name or r["plan"]!=ordered[2]["budget"]
                    or r["cpu_plan"]!=cpu[2]["budget"] or r["cards"]!={"pp0":[8,9,10,11]}
                    or Path(r["reference"]).parts[-2:]!=(name,"ordered-32.safetensors")
                    or r["requests"]!=[[x.request_id,x.generation] for x in cpu[0].requests]
                    or r["row_map"]!=list(cpu[0].row_map) or i+1>=len(reports)):
                raise ValueError(f"G4 trial {i} differs from its frozen input")
    check_inputs(SimpleNamespace(records=inputs),root)
    return times,ids,dict(report=path.name,sha256=sha256(payload).hexdigest())


def plans(times, page_limit):
    """Compare the unconstrained choice with row, KV and queue limits."""
    active = {i:Progress(1,4096,tuple(range(i*32,(i+1)*32))) for i in range(32)}
    if page_limit<DECODE_PAGES+GROWTH+64 or set(times)!=set(PREFILL):
        raise ValueError("G4 needs all M points and room for M8192")
    for name,rows,pages,backlog in (("full",8192,page_limit,True),
                                   ("rows",1024,page_limit,True),
                                   ("pages",8192,DECODE_PAGES+GROWTH+1,True),
                                   ("empty",8192,page_limit,False)):
        limits = [[Card(1<<36,pages)]*4 for _ in range(2)]
        choice = choose(active, list(active), {32:8193} if backlog else {},
                        limits,times,row_limit=rows)
        n = choice["n"]
        if choice["graph"]!=n or (n not in PREFILL if backlog else n!=32):
            raise ValueError("G4 unmeasured candidate")
        yield dict(condition=name,row_limit=rows,pages=pages,reserve=page_limit-pages,
                   queue_depth=int(backlog),remaining=8193 if backlog else 0,
                   feasible_rows=choice["max_rows"],expected=n,curve=choice["curve"],
                   prompt_rows=n-32,times_ms=times)


def run(stage, directory):
    root = directory.parent
    if stage.replay.curve:
        times, ids, source_report = stage.replay.curve
    else:
        check_inputs(stage.replay,root)
        times, ids = measured(stage.reports,stage.version,"pp0")
        source_report = None
    for trial in plans(times,stage.sessions[0].page_limit):
        source = "M"+str(trial["expected"]) if trial["queue_depth"] else "D32"
        stage.calibrate()
        stage.run_case(root/source,(32,),decision=trial)
        stage.reports[-1]["g4"] = dict(trial,scope="pp0",sample_ids=ids,
                                      source_report=source_report,
                                      actual=stage.reports[-1]["graph"])


def reserve_pages(sessions, count):
    """Hold an unused range between seeded history and the free stack."""
    if not count:
        return
    import torch
    for s in sessions:
        counters=s.dev.get(s.counter,256,torch.int32)
        if (counters[:4].tolist()!=[DECODE_PAGES,32,0,0]
                or s.page_limit-count<DECODE_PAGES+GROWTH
                or not torch.equal(s.dev.get(s.free,s.page_limit,torch.int32),
                                   torch.arange(s.page_limit,dtype=torch.int32))):
            raise ValueError("G4 cannot reserve pages on this snapshot")
        counters[0]+=count
        s.dev.put(counters,s.counter)
