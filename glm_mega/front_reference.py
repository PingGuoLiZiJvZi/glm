"""Freeze PP0 arithmetic-order references before launching a PP0 instance."""
import argparse
import ctypes
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic

import torch

from .budget import old_positions
from .device import mapping
from .ordered import replay
from .protocol import Feedback
from .reference import Trace, state_key
from .snapshot import describe, finite, read, write, compare
from .weights import Weights


def _scatter(batch, results, state):
    """Convert the ordered per-rank outputs back to logical request state."""
    for i in range(24):
        for j,r in enumerate(batch.requests):
            base=state_key(r,i)
            state[base+"position"]=torch.tensor([r.end],dtype=torch.int32)
            if i%4==3:
                for field in ("kv","pools","tail"):
                    state[base+field]=results[f"0.{i}.{field}.{j}"]
            else:
                for field in ("vk","conv"):
                    state[base+field]=torch.cat([results[f"{rank}.{i}.{field}"][j]
                                                for rank in range(4)],0 if field=="vk" else 2)


def _resume_ordered(path, step, batch, ids, config):
    """Resume only a checked immediate predecessor, never a canonical state."""
    if step < 1 or batch.batch_id != step:
        raise ValueError("invalid ordered continuation step")
    before, cpu, info = read(path/f"{step-1}.safetensors")
    previous, saved, record = read(path/f"ordered-{step-1}.safetensors")
    if previous != before or previous.batch_id != step-1:
        raise ValueError("ordered predecessor batch mismatch")
    if record["source"] != config or info["config"] != config:
        raise ValueError("ordered predecessor configuration mismatch")
    compare(step-1, 0, "ordered input", cpu["input"], saved["input"])
    feedback = Feedback.unpack(before, bytes(cpu["control"].tolist()), bytes(cpu["samples"].tolist()))
    owners = {(c.request_id, c.generation):c for c in feedback.commits}
    logical = ids[torch.tensor(batch.row_map).argsort()]
    start = 0
    for req in batch.requests:
        if req.history:
            commit = owners.get((req.request_id, req.generation))
            if commit is None or commit.finished or commit.position != req.history:
                raise ValueError("ordered predecessor request, generation or position mismatch")
            if commit.token is not None and (not req.decode or logical[start].item() != commit.token):
                raise ValueError("ordered continuation differs from sampled token")
            for layer in range(24):
                if cpu["state."+state_key(req,layer)+"position"].item() != req.history:
                    raise ValueError("ordered predecessor state position mismatch")
        start += req.length
    state = {}
    _scatter(previous, saved, state)
    return state


def freeze(w, path, step, state, *, resume_ordered=False):
    physical=mapping(ctypes.CDLL("libascendcl.so"))
    if physical not in ([8],[9]):
        raise ValueError("ordered replay requires one available development NPU")
    batch, data, meta = read(path/f"{step}.safetensors")
    n=batch.n
    req=[(r.history,r.length) for r in batch.requests]
    results={"input":data["input"]}
    trace=Trace()
    events={}
    start=monotonic()
    prefix={}
    origin={}
    if resume_ordered:
        if state:
            raise ValueError("ordered resume requires an empty replay state")
        state.update(_resume_ordered(path,step,batch,data["input"],meta["config"]))
        origin["resumed_from"]=f"ordered-{step-1}.safetensors"
    elif not state and any(r.history for r in batch.requests):
        from .prefix import restore
        seed,_,prefix=restore(path,step,batch,meta["config"])
        state.update(seed)
    for r in batch.requests:
        if r.history:
            for i in range(24):
                if state[state_key(r,i)+"position"].item()!=r.history:
                    raise ValueError("incorrect ordered prefix")
    def check(i,field,rank,x):
        name=f"{rank}.{i}.{field}"
        finite(name,x)
        events[name]=describe(x)
        if field in ("conv","vk") or field.startswith(("kv.","pools.","tail.")):
            results[name]=x.clone()
        if field in ("ids","prob","selected","router"):
            shared=f"{i}.{field}"
            if rank:
                compare(step,i,field,results[shared],x)
            else:
                results[shared]=x.clone()
                if field=="ids":
                    trace.routes[i]=x
                if field=="selected":
                    trace.old[i]=old_positions(req,x)
        if not rank and field in ("ffn.pre","ffn.output","attn.output"):
            results[f"{i}.{field}"]=x.clone()

    from .int_mm import DotProduct
    from .attention import attention
    from .recurrent import recurrent
    from . import kda_order
    order=kda_order.sender_order(batch)
    chunked=order["kda_order"]=="chunk16"
    select_impl=None
    selection_code=[]
    if any(r.end >= 4096 for r in batch.requests):
        from . import ordered_pool, pool_cache
        select_impl=ordered_pool.select
        selection_code=[Path(ordered_pool.__file__),Path(pool_cache.__file__),ordered_pool.LIBRARY]
    with DotProduct() as backend:
        out=replay(w,batch,data["input"],state,24,check,
                   recur=kda_order.recurrent if chunked else recurrent,attention_impl=attention,
                   select_impl=select_impl)
    if not backend.calls:
        raise RuntimeError("no SDOT integer projections")
    _scatter(batch, results, state)
    results.update({f"shard.{rank}":v.clone() for rank,v in enumerate(out.pack())})
    budget=trace.budget(batch,stage=0)
    here=Path(__file__).parent
    code={p.name:sha256(p.read_bytes()).hexdigest() for p in [here/"ordered.py",
          here/"front_reference.py",here/"int_mm.py",here/"recurrent.py",here/"kda_order.py",*here.glob("check_*.py"),
          here/"mhc_cube_ref.py", here/"attention.py", here/"causal.py", here/"decoded.py", here/"masked.py",
          *selection_code,Path("build/libglm_attention.so"),
          Path("build/libglm_recurrent.so"), Path("build/libglm_int_mm.so")]}
    file=path/f"ordered-{step}.safetensors"
    write(file,batch,results,events=events,budget=budget,source=meta["config"],code=code,prefix=prefix,
          backend="torch_npu and CPU SDOT",device=physical[0],threads=torch.get_num_threads(),
          **order,**origin)
    os.chown(file,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
    print(file,n,len(events),"reference_s",round(monotonic()-start,3),
          "ms",budget["pp0"]["ms"],"canonical ms",meta["budget"]["pp0"]["ms"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("steps",type=int,nargs="+")
    parser.add_argument("--resume-ordered", action="store_true",
                        help="seed the first requested step from the preceding ordered snapshot")
    args=parser.parse_args()
    w=Weights()
    import torch_npu
    torch.npu.set_device(0)
    print("native rank",mapping(ctypes.CDLL("libascendcl.so")))
    state={}
    for j,i in enumerate(args.steps):
        freeze(w,args.directory,i,state,resume_ordered=args.resume_ordered and j==0)


if __name__=="__main__":
    main()
