"""Counterfactual CPU replay for decode tokens affected by an earlier difference."""
import os

import torch

from .budget import V
from .protocol import Batch, Boundary
from .reference import Trace, run, state_key
from .int_mm import DotProduct
from .snapshot import compare, read
from .weights import HEAD


class _ProjectionRows(DotProduct):
    """Keep the CPU GEMM geometry of a frozen batch for selected decode rows.

    Transformer projections use logical rows, the vocabulary uses sample
    ordinals. INT8 dot products remain exact at the reduced row count.
    """
    def __init__(self,batch,logical,samples):
        super().__init__()
        self.n,self.y=batch.n,batch.y
        self.rows=torch.tensor(logical,dtype=torch.long)
        self.samples=torch.tensor(samples,dtype=torch.long)
        self.count=len(logical)

    def __torch_function__(self,func,types,args=(),kwargs=None):
        if func is torch.nn.functional.linear and len(args[0])==self.count:
            x,w=args[:2]
            n,rows=(self.y,self.samples) if len(w)==V//4 else (self.n,self.rows)
            padded=x.new_zeros((n,x.size(1)))
            padded[rows]=x
            return func(padded,*args[1:],**(kwargs or {}))[rows]
        if func is torch.bmm and args[0].shape[:2]==(64,self.count):
            # DSA projects [heads, logical rows, channels]. KDA state
            # updates use [heads, 128, 128], independent of batch size.
            x,w=args
            padded=x.new_zeros((self.n,64,x.size(2)))
            padded[self.rows]=x.transpose(0,1)
            return func(padded.transpose(0,1),w)[:,self.rows]
        return super().__torch_function__(func,types,args,kwargs)


def require_cpu_threads(config):
    # Setting torch's thread count after startup failed to reproduce
    # D64 owner 6 at layer 24 QKV. Match the worker process from startup.
    expected=config["threads"]
    if torch.get_num_threads()!=expected or os.environ.get("OMP_NUM_THREADS")!=str(expected):
        raise ValueError(f"start the reference process with OMP_NUM_THREADS={expected}")


def original_shape(batch,logical,samples,config):
    require_cpu_threads(config)
    return _ProjectionRows(batch,logical,samples)


def explain(w,path,b,state,boundary,result,cpu,ack,*,observe=None,owners=None):
    from .back_reference import front_source
    if owners is None:
        owners=[i for i,(left,right) in enumerate(zip(cpu.commits,ack.commits,strict=True))
                if left!=right and b.requests[i].decode and b.requests[i].sample]
    if not owners:
        return
    source=front_source(path)/f"{b.batch_id}.safetensors"
    batch,raw,meta=read(source,include=lambda k:k.startswith("shard.") or
                        k in ("hidden","logits","trace.24.gate.ids"))
    if batch!=b:
        raise ValueError("boundary diagnosis requires the original batch")
    orig=Boundary.unpack([raw[f"shard.{r}"] for r in range(4)])
    subset=Batch(b.batch_id,tuple(b.requests[i] for i in owners))
    logical=[sum(r.length for r in b.requests[:i]) for i in owners]
    packed=[b.row_map.index(i) for i in logical]
    samples=[b.sample_rows.index(i) for i in packed]
    for i,r,p,s in zip(owners,logical,packed,samples,strict=True):
        ids=[cpu.commits[i].token,ack.commits[i].token]
        print("owner",b.requests[i].request_id,"candidate_ids",ids,"different boundary elements",
              {k:int((v[p]!=getattr(boundary,k)[p]).sum()) for k,v in vars(orig).items()})
        weight=w[HEAD][ids].double()
        for name,inputs,gate in (("cpu",raw,"trace.24.gate.ids"),("ordered",result,"24.ids")):
            logits=inputs["logits"][s].float()
            top=(logits==logits.max()).nonzero().flatten()
            print(name,"layer24",inputs[gate][r].tolist(),"ties",top.tolist(),
                  "scores",logits[ids].tolist(),"fp64",weight.mv(inputs["hidden"][p].double()).tolist())
    for label,inputs in (("cpu",orig),("ordered",boundary)):
        sliced=Boundary(**{k:v[packed] for k,v in vars(inputs).items()})
        with original_shape(b,logical,samples,meta["config"]):
            trace=Trace(observe=observe if label=="ordered" else None)
            (h,logits,out),_=run(w,subset,sliced,state,trace,24,45)
        if label=="cpu":
            compare(b.batch_id,24,"control.route",raw["trace.24.gate.ids"][logical],trace.routes[24])
            compare(b.batch_id,44,"control.hidden",raw["hidden"][packed],h)
            compare(b.batch_id,44,"control.logits",raw["logits"][samples],logits)
            if out.commits!=tuple(cpu.commits[i] for i in owners):
                raise ValueError("original boundary failed to reproduce frozen commits")
        print("boundary swap",label,owners,[c.token for c in out.commits],
              "layer24",trace.routes[24].tolist(),flush=True)
    return h,logits,out


def mixed(w,path,cache):
    """Recover only the differing decode owners of a frozen fresh mixed batch."""
    from .back_reference import LAYERS, check_binding, handoff
    from .protocol import Feedback
    b,parts,front,cpu=handoff(path,32)
    fields={"hidden","logits","control","samples","24.ids"}
    saved,values,info=read(path/"back-32.safetensors",include=fields.__contains__)
    check_binding(b,front,saved,info)
    require_cpu_threads(info["config"])
    ack=Feedback.unpack(b,bytes(values["control"]),bytes(values["samples"]))
    state={}
    for i,(r,a,d) in enumerate(zip(b.requests,cpu.commits,ack.commits,strict=True)):
        if a==d or not r.decode:
            continue
        file=path/f"{i}.safetensors"
        st=file.stat()
        key=st.st_dev,st.st_ino
        if key not in cache:
            cache[key]=read(file,include=lambda k:k.startswith("state.") and int(k.split(".")[3]) in LAYERS)
        prev,tensors,config=cache[key]
        old,=prev.requests
        if (prev.batch_id!=i or (old.request_id,old.generation,old.end)!=(r.request_id,r.generation,r.history)
                or config["config"]!=info["config"]):
            raise ValueError("wrong frozen decode prefix")
        state.update({k[6:]:v for k,v in tensors.items()})
    print("mixed",path.name,"rows",b.n,"sampled",b.y,flush=True)
    boundary=Boundary.unpack([parts[f"shard.{j}"] for j in range(4)])
    explain(w,path,b,state,boundary,values,cpu,ack)


def continuation(w,path):
    """Factor G3 step 2 into incoming PP0 data, prior PP1 state and PP1 arithmetic."""
    from .back_reference import handoff, commit_state, LAYERS
    from dataclasses import replace
    from .protocol import Feedback

    b,parts,meta,cpu=handoff(path,2)
    source=path/"cab1f8b5-finish"
    original,data,raw=read(source/"2.safetensors",
        include=lambda k:k.startswith("shard.") or k in ("input","hidden","logits","trace.24.gate.ids"))
    measured,saved,info=read(path/"back-2.safetensors",
        include=("control","samples","24.ids").__contains__)
    if (original!=b or measured!=b or raw["config"]!=info["config"] or
            info["config"]!=meta["config"] or info["follow"]!=meta["follow"]):
        raise ValueError("G3 requires the original batch and input chain")
    ack=Feedback.unpack(b,bytes(saved["control"]),bytes(saved["samples"]))
    rows=[i for i,r in enumerate(b.requests) if r.decode and
          cpu.commits[i].token!=ack.commits[i].token and
          data["input"][i]==parts["input"][i]]
    if not rows or b.row_map!=tuple(range(b.n)) or not all(r.decode for r in b.requests[:max(rows)+1]):
        raise ValueError("expected a leading decode with unchanged input and different feedback")
    small=Batch(2,tuple(b.requests[i] for i in rows))
    prefixes=tuple("state."+state_key(r,i) for r in small.requests for i in LAYERS)
    prev,old,prior=read(source/"0.safetensors",include=lambda k:k.startswith(prefixes))
    slots={(r.request_id,r.generation,r.end):j for j,r in enumerate(prev.requests)}
    owners=[slots[r.request_id,r.generation,r.history] for r in small.requests]
    def relevant(k):
        fields=k.split(".")
        return (k.endswith((".vk",".conv")) or
                len(fields)==4 and fields[0]=="0" and int(fields[-1]) in owners)
    other,result,origin=read(path/"back-0.safetensors",include=relevant)
    if other!=prev or prior["config"]!=origin["config"] or origin["config"]!=meta["config"]:
        raise ValueError("G3 step 0 has different source owners or configuration")
    before={k[6:]:v for k,v in old.items()}
    after={}
    commit_state(prev,result,after,owners=owners)
    del result
    def cut(src):
        x=Boundary.unpack([src[f"shard.{r}"] for r in range(4)])
        return Boundary(**{k:v[rows] for k,v in vars(x).items()})
    a,d=cut(data),cut(parts)
    print("owners",[r.request_id for r in small.requests],"CPU",[cpu.commits[i].token for i in rows],
          "device",[ack.commits[i].token for i in rows],"layer24 device",saved["24.ids"][rows].tolist())
    # Evaluate four independent alternatives together. Use distinct private
    # keys for copies. No extra owner is sent to the scheduler or measured.
    variants=((a,before,"original"),(d,before,"boundary"),
              (a,after,"state"),(d,after,"boundary+state"))
    requests=[]
    states={}
    for n,(_,prior,_) in enumerate(variants):
        for r in small.requests:
            copy=replace(r,request_id=r.request_id+(n<<32))
            requests.append(copy)
            prefix=f"{r.request_id}.{r.generation}."
            states.update({str(copy.request_id)+k[len(str(r.request_id)):]:v
                           for k,v in prior.items() if k.startswith(prefix)})
    subset=Batch(2,tuple(requests))
    inputs=Boundary(**{k:torch.cat([getattr(x,k) for x,_,_ in variants]) for k in vars(a)})
    # A three-row CPU replay changed owner 300062's token even with both
    # original inputs. Restore the original M and row position on FP32 GEMM.
    # The other rows never enter a route, a reduction across rows or a KV.
    extra=[i for i in range(b.y) if i not in rows][:subset.n-len(rows)]
    positions=rows+extra
    trace=Trace()
    with original_shape(b,positions,positions,meta["config"]):
        (h,logits,out),_=run(w,subset,inputs,states,trace,24,45)
    first=slice(0,len(rows))
    if (out.commits[first]!=tuple(cpu.commits[i] for i in rows)
            or not torch.equal(trace.routes[24][first],data["trace.24.gate.ids"][rows])
            or not torch.equal(h[first],data["hidden"][rows])
            or not torch.equal(logits[first],data["logits"][rows])):
        raise ValueError("control failed to reproduce frozen routing, hidden, logits or sample")
    for n,(_,_,label) in enumerate(variants):
        where=slice(n*len(rows),(n+1)*len(rows))
        print(label,[c.token for c in out.commits[where]],"layer24",trace.routes[24][where].tolist(),flush=True)


if __name__=="__main__":
    import argparse
    from pathlib import Path
    from .weights import Weights
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/runs/retained82"))
    parser.add_argument("--mixed",nargs="+")
    args=parser.parse_args()
    weights=Weights()
    with torch.inference_mode():
        if args.mixed:
            cache={}
            for case in args.mixed:
                mixed(weights,args.root/case,cache)
        else:
            continuation(weights,args.root/"G3")
