"""Capture smaller causal reference states during a single long prompt replay."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path

import torch

from . import kda_order
from .budget import old_positions
from .int_mm import DotProduct
from .protocol import Boundary, Feedback
from .reference import Trace, EOS
from .snapshot import compare, write
from .weights import HEAD


class NativeRanks:
    """Map four reference computations in parallel, reduce in fixed rank order."""
    def __init__(self,devices):
        self.pool=ThreadPoolExecutor(max_workers=4)
        self.devices=devices
        self.streams=[]
        for rank in range(4):
            torch.npu.set_device(rank%devices)
            self.streams.append(torch.npu.Stream())
        torch.npu.set_device(0)

    def __call__(self,fn,ranks):
        def call(r):
            torch.npu.set_device(r%self.devices)
            with torch.npu.stream(self.streams[r]),torch.inference_mode(),DotProduct():
                return fn(r)
        return self.pool.map(call,ranks)

    def close(self):
        self.pool.shutdown()


def visits(req,selected):
    # Every DSA path checks the fresh prompt's causal selection. There can
    # be no old KV visits there, even when a prompt is pruned at 2048.
    if all(not history for history,_ in req):
        return 0
    if not req[-1][0]:
        return old_positions(req[:-1],selected[:-req[-1][1]])
    return old_positions(req,selected)


def compatible(source,full,name):
    if source==full:
        return True
    # This one canonical CPU snapshot predates the SDOT adapter. Its
    # int8-by-int8 dot products fit exactly in int32 in both backends.
    if name!="P128":
        return False
    lib=Path(__file__).resolve().parents[1]/"build/libglm_int_mm.so"
    return dict(source,integer_backend="sdot",
                integer_library=sha256(lib.read_bytes()).hexdigest())==full



# The retained PP0 used three different arithmetic paths on these mixed
# batches. Never reuse a decode prefix just because the token IDs agree.
DECODE_SOURCE={"M8192":"M128","G1-M127":"G1-M65","G1-M8191":"G1-M129"}


def decode_reference(path,batch,parts,meta,boundary):
    """Reuse 32 independent short continuations with the same PP1 arithmetic."""
    from .back_reference import handoff
    from .back_record import reference_digest
    from .snapshot import read
    from .decoded import leading
    base=path.parent/DECODE_SOURCE[path.name]
    file=base/"back-32.safetensors"
    prev,data,source,_=handoff(base,32)
    small,values,frozen=read(file)
    n=32
    shards=[data[f"shard.{r}"] for r in range(4)]
    if (prev!=small or min(batch.n,small.n)<65 or leading(small)!=n or leading(batch)!=n
            or small.requests[:n]!=batch.requests[:n] or len(batch.requests)!=n+1
            or batch.requests[-1].history or batch.requests[-1].last
            or small.sample_rows[:n]!=batch.sample_rows or batch.sample_rows!=tuple(range(n))
            or frozen["config"]!=source["config"] or frozen["config"]!=meta["config"]
            or source["library_sha256"]!=frozen["front"] or frozen["front"]!=meta["library_sha256"]
            or source["verified_shards"]!=frozen["shards"]
            or any(not (base/f"{i}.safetensors").samefile(path/f"{i}.safetensors")
                   for i in range(n))):
        raise ValueError(f"{base.name} decode source is incompatible with {path.name}")
    compare(32,23,"decode tokens",parts["input"][:n],data["input"][:n])
    for name,v in vars(Boundary.unpack(shards)).items():
        compare(32,23,name,getattr(boundary,name)[:n],v[:n])
    return values,reference_digest(file)


class PromptCuts:
    def __init__(self,path,batch):
        if path.name not in ("P8192","M8192") or batch.n!=8192:
            raise ValueError("only the full frozen P/M prompt can supply cuts")
        self.leading=len(batch.requests)-1
        self.prompt=batch.requests[-1]
        if (self.leading not in (0,32) or self.prompt.decode or self.prompt.history
                or any(not r.decode for r in batch.requests[:-1])):
            raise ValueError("unexpected full prompt descriptor")
        # M128 has a 96-row prompt and uses serial recurrence.
        self.cuts={n-self.leading:{} for n in (128,256,512,1024,2048,4096)
                   if n-self.leading>=128}
        self.path,self.batch=path,batch

    def checkpoint(self,layer,rank,request,raw,recur):
        if request.decode:
            return recur
        if request!=self.prompt or recur is not kda_order.recurrent:
            raise ValueError("ordered chunk recurrence required")
        def capture(name,start,value):
            n=start+kda_order.T
            if name=="state" and n in self.cuts:
                self.cuts[n][f"{rank}.{layer}.vk"]=value.cpu()
                self.cuts[n][f"{rank}.{layer}.conv"]=raw[n-3:n].clone()
        def update(*args):
            return kda_order._run(*args,capture=capture)
        return update

    def publish(self,w,parts,meta,result):
        from .back_reference import LAYERS, handoff, linear
        full=self.batch
        parent={}
        if self.leading:
            from .back_record import reference_digest
            parent["mixed_parent"]=reference_digest(self.path/"back-32.safetensors")
        before=Boundary.unpack([parts[f"shard.{i}"] for i in range(4)])
        names=[(self.path.name[0]+str(n+self.leading),n) for n in self.cuts]
        if not self.leading:
            names.append(("C8192",8192))
        for name,length in names:
            path=self.path.parent/name
            step=self.leading
            b,data,source,cpu=handoff(path,step)
            last=replace(self.prompt,length=length,last=name.startswith("P"))
            if (b.requests!=(*full.requests[:-1],last) or b.row_map!=tuple(range(b.n))
                    or not compatible(source["config"],meta["config"],name) or
                    source["library_sha256"]!=meta["library_sha256"]):
                raise ValueError(f"wrong prompt prefix for {name}")
            for i in range(self.leading):
                if not (path/f"{i}.safetensors").samefile(self.path/f"{i}.safetensors"):
                    raise ValueError("different initial history")
            compare(name,23,"input",parts["input"][:b.n],data["input"])
            shards=[data[f"shard.{i}"] for i in range(4)]
            for k,v in vars(Boundary.unpack(shards)).items():
                compare(name,23,k,getattr(before,k)[:b.n],v)
            saved={}
            for k,v in result.items():
                if k in ("samples","control","logits"):
                    continue
                if k=="hidden" or k.endswith((".ids",".prob",".selected")):
                    saved[k]=v[:b.n]
                elif k.endswith((".conv",".vk")):
                    if length in self.cuts:
                        saved[k]=self.cuts[length][k][None]
                    else:
                        saved[k]=v
                else:
                    _,_,field,slot=k.split(".")
                    if int(slot)!=self.leading:
                        # Decode state is in the immutable parent. All per-row
                        # routing, selection and hidden tensors stay local.
                        continue
                    if field=="tail":
                        saved[k]=v
                    else:
                        saved[k]=v[:length if field=="kv" else length//4]
            if self.leading:
                if b.sample_rows!=full.sample_rows:
                    raise ValueError("mixed sample rows changed")
                logits=result["logits"]
            elif b.y:
                row=saved["hidden"][list(b.sample_rows)]
                logits=torch.cat([linear(row,w.get(HEAD,r)) for r in range(4)],1)
            else:
                logits=result["logits"][:0]
            saved["logits"]=logits
            ids=logits.float().argmax(1).tolist()
            finished=[r.request_id for r,t in zip((r for r in b.requests if r.sample),
                                                  ids,strict=True) if t in EOS]
            ack=Feedback.from_samples(b,ids,finished)
            for k,v in zip(("control","samples"),ack.pack(),strict=True):
                saved[k]=torch.tensor(list(v),dtype=torch.uint8)
            trace=Trace()
            req=[(r.history,r.length) for r in b.requests]
            for i in LAYERS:
                trace.routes[i]=saved[f"{i}.ids"]
                if i%4==3:
                    trace.old[i]=visits(req,saved[f"{i}.selected"])
            file=path/f"back-{step}.safetensors"
            if file.exists():
                raise FileExistsError(file)
            write(file,b,saved,config=source["config"],front=meta["library_sha256"],
                  shards=source["verified_shards"],budget=trace.budget(b,stage=1),
                  prompt_source=self.path.name,ordered_config=meta["config"],cpu_equal=cpu==ack,**parent)
            os.chown(file,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
            print("frozen",name,b.n,"samples",b.y,"cpu_tokens_equal",cpu==ack,flush=True)
