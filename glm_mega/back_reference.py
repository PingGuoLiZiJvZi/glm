"""Generate PP1 arithmetic-order references from immutable PP0 handoff shards."""
import argparse
import ctypes
from dataclasses import replace
import os
from pathlib import Path
from time import monotonic

import torch

from .back_prompts import visits
from .check_mhc import _energy
from .device import mapping
from .int_mm import DotProduct
from .long_prefix import _history
from .ordered import linear, sqrt, replay
from .prefix import restore
from .protocol import Batch, Boundary, Feedback, _FIELDS
from .reference import Trace, EOS, post_mix, state_key
from .snapshot import read, write, compare, finite
from .stage_record import _metadata
from .weights import Weights, NORM, HEAD

LAYERS = range(24,45)


def field_views(part,n):
    """View one quarter of each flattened field without assembling rows."""
    start=0
    for name,dtype,shape in _FIELDS:
        stop=start+n*torch.Size(shape).numel()*dtype.itemsize//4
        yield name,part[start:stop].view(dtype)
        start=stop


def front_source(path):
    path=Path(path)
    label=("long" if path.name in ("L1","L4") else
           "finish" if path.name in ("G2","G3","G6-11","G6-14") else "checked")
    return path/("cab1f8b5-"+label)


def handoff(path,step):
    """Consume actual PP0 payloads only when pinned to the ordered reference."""
    path=Path(path)
    source=front_source(path)
    name=f"ordered-{step}.safetensors"
    verified={}
    actual,parts,meta=read(source/f"pp0-{step}.safetensors",verified=verified,
                           include=lambda k:k=="input" or k.startswith("shard."))
    b,inputs,config=read(source/f"{step}.safetensors",include=lambda k:k in ("input","samples","control"))
    ref=_metadata(source/name)
    if (replace(actual,batch_id=step)!=b or b.batch_id!=step or
            meta["reference"]!=name or meta["reference_batch"]!=step or
            meta["config"]!=config["config"] or ref["source"]!=meta["config"] or
            meta["library_sha256"]!=("cab1f8b5c7a5b2c2f151afdd6d8b4ed4409d8c15171fda98321872f596da24e2")):
        raise ValueError("wrong PP0 handoff configuration or batch")
    compare(step,23,"input",inputs["input"],parts["input"])
    for k in parts:
        if verified[k]!=ref["tensors"][k]:
            raise ValueError(f"{path.name}/{step} PP0 {k} differs from frozen reference")
    shards=tuple(parts[f"shard.{r}"] for r in range(4))
    Boundary.check_parts(shards,b.n)
    # These are immutable views. Reuse the digests computed while reading,
    # including for the comparison to the independent PP1 reference.
    meta["verified_shards"]=[verified[f"shard.{r}"] for r in range(4)]
    fb=Feedback.unpack(b,bytes(inputs["control"].tolist()),bytes(inputs["samples"].tolist()))
    if source.name=="cab1f8b5-finish" and step:
        from .back_follow import restore as continuation
        parts,meta=continuation(path,b,parts,meta)
    return b,parts,meta,fb


def check_binding(batch,info,b,meta):
    if (b!=batch or info.get("follow")!=meta.get("follow") or info["config"]!=meta["config"]
            or info["library_sha256"]!=meta["front"] or info["verified_shards"]!=meta["shards"]):
        raise ValueError("PP1 reference is for another boundary")


def initial(path,step,b,config):
    def reader(file):
        return read(file,include=lambda k:k=="input" or
                    (k.startswith("state.") and int(k.split(".")[3]) in LAYERS))
    return restore(path,step,b,config,layers=LAYERS,reader=reader,history_reader=_history)


def finish(w,b,last,*,leading_hidden=None):
    a,c,d,e=post_mix(last).float().unbind(1)
    mean=((a+c+d+e)*0.25).bfloat16().float()
    inv=sqrt(_energy(mean)/4096+1e-5).reciprocal()
    hidden=(mean*inv*w[NORM].float()).bfloat16()
    if leading_hidden is not None:
        hidden=torch.cat((leading_hidden,hidden))
    if hidden.shape!=(b.n,4096):
        raise ValueError("missing final rows")
    logits=torch.empty((b.y,154880),dtype=torch.bfloat16)
    if b.y:
        rows=hidden[list(b.sample_rows)]
        for r,part in enumerate(logits.chunk(4,1)):
            part.copy_(linear(rows,w.get(HEAD,r)))
    ids=logits.float().argmax(1).tolist()
    sampled=(r for r in b.requests if r.sample)
    done=[r.request_id for r,token in zip(sampled,ids,strict=True) if token in EOS]
    return hidden,logits,Feedback.from_samples(b,ids,done)


def commit_state(b,result,state,*,owners=None):
    """Reassemble per-owner state from independent rank tensors."""
    for j in range(len(b.requests)) if owners is None else owners:
        r=b.requests[j]
        for i in LAYERS:
            key=state_key(r,i)
            state[key+"position"]=torch.tensor([r.end],dtype=torch.int32)
            if i%4==3:
                for field in ("kv","pools","tail"):
                    state[key+field]=result[f"0.{i}.{field}.{j}"]
            else:
                for field,axis in (("vk",0),("conv",2)):
                    state[key+field]=torch.cat([result[f"{rank}.{i}.{field}"][j]
                                                  for rank in range(4)],axis)


def reference(w,path,step,*,state=None,capture=False,diagnose=False,rank_map=map,family=False,
              publication=None):
    from . import kda_order, ordered_pool
    from .attention import attention
    from .recurrent import recurrent
    from .back_owners import packed
    start=monotonic()
    b,parts,meta,cpu=handoff(path,step) if publication is None else publication
    from .continued_attention import eligible
    cuts=None
    if family:
        from .back_prompts import PromptCuts
        if capture:
            raise ValueError("prompt cuts require a full reference")
        cuts=PromptCuts(path,b)
    deps={k:meta[k] for k in ("follow",) if k in meta}
    boundary=Boundary.unpack([parts[f"shard.{j}"] for j in range(4)])
    work=b
    leading_hidden=None
    prior=None
    result={}
    leading=32
    recur=kda_order.recurrent if kda_order.eligible(b) else recurrent
    if kda_order.short_continuation(b):
        recur=kda_order.continued
        deps["kda_continuation"]=b.n//16*16
    if eligible(b):
        from .continued_attention import continuation as attention
        deps["attention_order"]="selected-2064"
    if path.name=="G2" and step==64 and eligible(b):
        # Reuse only the unaffected decode owners from the original
        # independent PP1 replay, bound to exactly the same four shards.
        source=path.parent.parent/"G2"/"back-64.safetensors"
        if source.exists() and source!=path/"back-64.safetensors":
            from .back_record import reference_digest
            prev,prior,info=read(source)
            check_binding(b,meta,prev,info)
            leading=len(b.requests)-1
            if (not all(r.decode for r in b.requests[:-1]) or b.requests[-1].decode
                    or b.requests[-1].history<2047 or b.requests[-1].length<128):
                raise ValueError("unexpected continuation geometry")
            deps["decode_rows_from"]=reference_digest(source)
            leading_hidden=prior["hidden"][:leading]
            result.update((k,v) for k,v in prior.items()
                          if len(k.split("."))==4 and int(k.rsplit(".",1)[1])<leading)
            boundary=Boundary(**{k:v[leading:] for k,v in vars(boundary).items()})
            work=Batch(step,(b.requests[-1],))
    if (cuts and cuts.leading) or path.name in ("G1-M127","G1-M8191"):
        from .back_prompts import decode_reference
        from functools import partial
        from . import masked
        if state is not None or diagnose or step!=32:
            raise ValueError("mixed prompt cuts require a fresh independent replay")
        field={"G1-M127":"g1_65_source","G1-M8191":"g1_129_source"}.get(path.name,"mixed_decode_source")
        prior,deps[field]=decode_reference(path,b,parts,meta,boundary)
        leading_hidden=prior["hidden"][:32]
        result.update((k,v) for k,v in prior.items()
                      if len(k.split("."))==4 and int(k.rsplit(".",1)[1])<32)
        # Preserve the full mixed graph's prompt path, including irregular
        # tails. Only the independent decode owners have been removed.
        boundary=Boundary(**{k:v[32:] for k,v in vars(boundary).items()})
        work=Batch(step,(b.requests[-1],))
        state={}
        if cuts:
            attention=masked.native
        elif path.name=="G1-M8191":
            attention=partial(masked.ragged,tail=attention)
    if state is None:
        state,_,prefix=initial(path,step,b,meta["config"])
        if "preset" in prefix:
            deps["preset_prefix"]=prefix
    for r in work.requests:
        for i in LAYERS:
            if r.history and int(state[state_key(r,i)+"position"])!=r.history:
                raise ValueError("PP1 continuation position mismatch")
    trace=Trace()
    req=[(r.history,r.length) for r in b.requests]
    def check(i,field,rank,x):
        if field in ("conv","vk") or field.startswith(("kv.","pools.","tail.")):
            if not rank or field not in ("kv","pools") and not field.startswith(("kv.","pools.")):
                key=f"{rank}.{i}.{field}"
                if prior is not None:
                    if field in ("conv","vk"):
                        result[key]=torch.cat((prior[key][:leading],x))
                        return
                    if not field.endswith(".0"):
                        raise ValueError("expected one fresh mixed prompt")
                    key=key[:-1]+str(leading)
                result[key]=x.clone()
        elif not rank and field in ("ids","prob","selected"):
            if prior is not None:
                x=torch.cat((prior[f"{i}.{field}"][:leading],x))
            result[f"{i}.{field}"]=x.clone()
            if field=="ids": trace.routes[i]=x
            if field=="selected": trace.old[i]=visits(req,x)
    def save_tail(prefix,last):
        hidden,logits,ack=finish(w,b,last,leading_hidden=leading_hidden)
        result[prefix+"hidden"]=hidden
        result[prefix+"logits"]=logits
        for key,values in zip(("control","samples"),ack.pack(),strict=True):
            result[prefix+key]=torch.tensor(list(values),dtype=torch.uint8)
        return ack
    def save_partial(i,last):
        if i==27 and capture: save_tail("isolate.",last)
        if b.n>=4096 and (i%4==3 or i in (24,44)):
            print(path.name,"reference through",i,"seconds",round(monotonic()-start,2),flush=True)
    # G2's decode rows and the chunked prompt keep distinct initial states.
    # Pack only their pointwise gates and convolution. Each recurrence still
    # sees the real owner length, including the 1/2-row ends of long blocks.
    pack_owners=path.name in ("G3","G1-M65","G1-M129") or (
        path.name=="G2" and len(work.requests)>1)
    with DotProduct():
        out=replay(w,work,None,state,45,check,boundary=boundary,layer_output=save_partial,
                   rank_map=rank_map,checkpoint=cuts.checkpoint if cuts else None,
                   owner_kda=packed if pack_owners else None,
                   recur=recur,
                   attention_impl=attention,select_impl=ordered_pool.block_select if
                   any(r.end>=4096 for r in b.requests) else None)
    ack=save_tail("",out)
    before=state.copy() if diagnose and ack!=cpu else None
    commit_state(b,result,state)
    file=path/f"back-{step}.safetensors"
    if "preset_prefix" in deps:
        # DSA appends to an immutable history. Save the new range only, but
        # compare the entire reconstructed cache on each rank during replay.
        for layer in LAYERS:
            if layer%4!=3:
                continue
            for j,r in enumerate(b.requests):
                for field,offset in (("kv",r.history),("pools",r.history//4)):
                    key=f"0.{layer}.{field}.{j}"
                    result[key]=result[key][offset:].clone()
    write(file,b,result,config=meta["config"],front=meta["library_sha256"],**deps,
          shards=meta["verified_shards"],
          budget=trace.budget(b,stage=1),cpu_equal=ack==cpu)
    os.chown(file,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
    print(path.name,step,"rows",b.n,"samples",b.y,"cpu_tokens_equal",cpu==ack,
          "reference_s",round(monotonic()-start,2),flush=True)
    if ack!=cpu:
        print("token difference (owner, cpu, ordered)",[(x.request_id,x.token,y.token)
              for x,y in zip(cpu.commits,ack.commits,strict=True) if x!=y],flush=True)
    if before is not None:
        from .back_delta import explain
        explain(w,path,b,before,boundary,result,cpu,ack)
    if cuts:
        cuts.publish(w,parts,meta,result)
    return state


def main():
    import torch_npu
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("steps",nargs="+",type=int)
    parser.add_argument("--capture",action="store_true")
    parser.add_argument("--diagnose",action="store_true")
    parser.add_argument("--prompt-cuts",action="store_true")
    parser.add_argument("--parallel-ranks",action="store_true")
    args=parser.parse_args()
    if args.diagnose:
        from .back_delta import require_cpu_threads
        source=front_source(args.path)
        require_cpu_threads(_metadata(source/f"{args.steps[0]}.safetensors")["config"])
    expected=([8,9,10,11],[8],[9]) if args.parallel_ranks else ([8],[9])
    actual=mapping(ctypes.CDLL("libascendcl.so"))
    if actual not in expected:
        raise ValueError("wrong reference device assignment")
    if args.prompt_cuts and (len(args.steps)!=1 or args.path.name not in ("P8192","M8192")):
        raise ValueError("expected a single full-size fresh or mixed prompt")
    torch.npu.set_device(0)
    w=Weights()
    state=None
    mapper=map
    if args.parallel_ranks:
        from .back_prompts import NativeRanks
        mapper=NativeRanks(len(actual))
    try:
        for step in args.steps:
            state=reference(w,args.path,step,state=state,capture=args.capture,diagnose=args.diagnose,
                            rank_map=mapper,family=args.prompt_cuts)
        if args.prompt_cuts and args.path.name=="P8192":
            # C8192 has no token on the first chunk. Its ordered prefill state
            # was just captured from the identical 8192-row boundary.
            reference(w,args.path.parent/"C8192",1,state=state,rank_map=mapper)
    finally:
        if args.parallel_ranks:
            mapper.close()

if __name__=="__main__":
    main()
