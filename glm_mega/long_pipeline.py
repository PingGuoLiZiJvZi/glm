"""Pipeline a single frozen L1 CPU reference across disjoint layer ranges.

Each worker runs exactly the same reference.run and SDOT configuration.
A block can advance only once it has both the incoming activations and
that worker's committed state for its previous block. Keep at most one
pending result per edge and publish snapshots in order. Leave the last
decode to long_prefix. No PP0/PP1 device execution or synthetic state.

OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.long_pipeline --cores 0 12 24 36
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from . import oracle, pool_cache
from .inputs import load, schedule
from .int_mm import DotProduct
from .long_prefix import _jobs, _report, checkpoint, SHAPES
from .protocol import Batch, Boundary, Feedback
from .reference import run, Trace, state_key
from .snapshot import Recorder, compare, write
from .weights import Weights


# Always expose the actual stage boundary between 23 and 24.
CUTS = {2:(0,24,45), 3:(0,12,24,45), 4:(0,12,24,35,45),
        6:(0,8,16,24,31,38,45), 8:(0,7,12,18,24,30,35,40,45)}


class Block:
    def __init__(self, path, batch, ids):
        if batch.y or len(batch.requests) != 1 or batch.requests[0].decode:
            raise ValueError("pipeline expects a single uncommitted prompt chunk")
        self.path, self.batch, self.ids = path, batch, ids
        self.value = ids
        self.observer = Recorder(batch.batch_id)
        self.trace = Trace(self.observer)
        self.updates = {}
        self.start = monotonic()
        self.layer = 0

    @torch.inference_mode()
    def advance(self, weights, state, first, stop, config):
        if self.layer != first:
            raise ValueError("activation arrived out of order")
        before = self.batch.requests[0]
        for i in range(first,stop):
            key = state_key(before,i)+"position"
            if (state[key].item() if key in state else 0) != before.history:
                raise ValueError(f"stale recurrence in block {self.batch.batch_id}, layer {i}")
        with DotProduct() as backend:
            self.value, updated = run(weights,self.batch,self.value,state,self.trace,first,stop)
        if not backend.calls:
            raise RuntimeError("missing SDOT in reference partition")
        if self.updates.keys() & updated.keys():
            raise ValueError("overlapping reference state")
        for i in range(first,stop):
            if updated[state_key(before,i)+"position"].item() != before.end:
                raise ValueError("incomplete state update")
        self.updates.update(updated)
        if stop == 24:
            self.shards = self.value.pack()
            restored = Boundary.unpack(self.shards)
            for name in ("hidden","residual","post","comb"):
                compare(self.batch.batch_id,23,name,getattr(self.value,name),getattr(restored,name))
            self.value = restored
        self.layer = stop
        if stop == 45:
            self.publish(config)
        state.clear()
        state.update(updated)

    def publish(self,config):
        hidden, logits, fb = self.value
        ctrl, sample = fb.pack()
        if Feedback.unpack(self.batch,ctrl,sample) != fb or fb != Feedback.from_samples(self.batch,[]):
            raise ValueError("incorrect nonfinal prefix feedback")
        tensors = dict(input=self.ids,hidden=hidden,logits=logits,
                       control=torch.tensor(list(ctrl),dtype=torch.uint8),
                       samples=torch.tensor(list(sample),dtype=torch.uint8))
        tensors.update({f"shard.{i}":x for i,x in enumerate(self.shards)})
        tensors.update({"trace."+k:v for k,v in self.observer.values.items()})
        tensors.update({"state."+k:v for k,v in self.updates.items()})
        with TemporaryDirectory(dir=self.path.parent) as tmp:
            staged = Path(tmp)/self.path.name
            write(staged,self.batch,tensors,config=config,budget=self.trace.budget(self.batch),
                  events=self.observer.events,feedback=asdict(fb),**pool_cache.metadata())
            self.path.hardlink_to(staged)
        _report("saved",case="L1",batch=self.batch.batch_id,rows=self.batch.n,
                seconds=monotonic()-self.start,bytes=self.path.stat().st_size)


def pipeline(weights, jobs, initial, config, cores):
    """One diagonal per round, with no concurrent writers to the same state."""
    ranges = list(zip(CUTS[len(cores)],CUTS[len(cores)][1:]))
    states = [{k:v for k,v in initial.items() if a <= int(k.split(".")[2]) < b}
              for a,b in ranges]
    initial.clear()
    workers = [ThreadPoolExecutor(1,initializer=os.sched_setaffinity,
                                  initargs=(0,range(c,c+config["threads"]))) for c in cores]
    live = {}
    try:
        for wave in range(len(jobs)+len(workers)-1):
            if wave < len(jobs):
                live[wave] = Block(*jobs[wave])
            tasks = []
            for j, worker in enumerate(workers):
                record = live.get(wave-j)
                if record is not None:
                    tasks.append(worker.submit(record.advance,weights,states[j],*ranges[j],config))
            for task in tasks:
                task.result()
            live.pop(wave-len(workers)+1,None)
    finally:
        for worker in workers:
            worker.shutdown(wait=True)


def generate(root,cores,blocks):
    torch.manual_seed(5300)
    threads = torch.get_num_threads()
    cpus = {c+j for c in cores for j in range(threads)}
    if (len(cores) not in CUTS or len(cpus) != len(cores)*threads
            or not cpus.issubset(os.sched_getaffinity(0)) or (blocks is not None and blocks<1)):
        raise ValueError("need distinct CPU ranges of OMP_NUM_THREADS per worker")
    path = root/"inputs.json"
    prompts, frozen = load(path)
    rows = frozen["L1"]
    if rows != schedule("L1",SHAPES["L1"],prompts):
        raise ValueError("changed L1 input")
    directory = root/"L1"
    weights = Weights()
    config = oracle.version(weights,path)
    config.update(integer_backend="sdot",
                  integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    previous = None
    todo = []
    for dest,i,req,ids,exists in _jobs(directory,oracle.prefill_chunks(prompts,rows),None):
        batch = Batch(i,req)
        if batch.mode == "decode":
            continue
        job = dest,batch,torch.tensor(ids,dtype=torch.int32)
        if exists:
            if previous is not None:
                checkpoint(*previous,config,full=False)
            previous = job
        elif blocks is None or len(todo)<blocks:
            todo.append(job)
    if not todo:
        _report("prefill_complete",case="L1")
        return
    if previous is None:
        raise ValueError("seed the first verified L1 prefix with long_prefix")
    state = checkpoint(*previous,config,full=True)
    _report("pipeline",case="L1",start=todo[0][1].batch_id,count=len(todo),
            cuts=CUTS[len(cores)],cores=cores,threads=threads)
    pipeline(weights,todo,state,config,cores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/runs"))
    parser.add_argument("--cores",nargs="+",type=int,required=True)
    parser.add_argument("--blocks",type=int)
    parser.add_argument("--cache-pools",action="store_true",
                        help="cache CPU FP32 pool rows and resolve a tied cutoff in pool order")
    args = parser.parse_args()
    if args.cache_pools:
        with pool_cache.cached_selection():
            generate(args.root,args.cores,args.blocks)
    else:
        generate(args.root,args.cores,args.blocks)
