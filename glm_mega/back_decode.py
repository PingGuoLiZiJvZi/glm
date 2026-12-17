"""Share the immutable PP1 inputs of the 4096-history decode sweep.

Only the reference uses leading rows. Every device invocation retains its own
descriptor, peer shards, live rows, page allocation, feedback and budget.
"""
import ctypes as c
import json
import os

import torch

from .back_reference import LAYERS, handoff, initial
from .back_record import reference_digest
from .budget import old_positions
from .device import check
from .protocol import Batch, Boundary, Feedback
from .reference import Trace, state_key
from .snapshot import compare, describe, write
from .stage_record import _metadata


class DecodeFamily:
    def __init__(self,root,load,*,prefix_rows=64):
        self.path=root/"D64"
        self.full=load(self.path,64,45)
        b,_,shards,_,_,meta,_=self.full
        if b.n!=64 or b.row_map!=tuple(range(64)) or any(
                not r.decode or r.history!=4096 for r in b.requests):
            raise ValueError("need 64 ordered single-row decode owners at 4096")
        # The 64 successive prefix files each contain one complete owner.
        # Leave unused histories on disk when only the short graphs run.
        if not 1<=prefix_rows<=64:
            raise ValueError("invalid decode prefix length")
        self.requests=b.requests[:prefix_rows]
        self.prefix=initial(self.path,prefix_rows,Batch(prefix_rows,self.requests),meta["config"])
        self.boundary=Boundary.unpack(shards)
        self.parent=reference_digest(self.path/"back-64.safetensors")

    def check_prefix(self,path,b,meta):
        n=sum(r.decode for r in b.requests)
        if (not n or meta["config"]!=self.full[5]["config"]
                or b.requests[:n]!=self.requests[:n]
                or any(r.history for r in b.requests[n:])
                or any(not (path/f"{i}.safetensors").samefile(self.path/f"{i}.safetensors")
                       for i in range(n))):
            raise ValueError(f"{path.name} does not share the D64 initial state")
        return self.prefix

    def project(self,path,n):
        if path==self.path and n==64:
            return self.full
        b,parts,front,cpu=handoff(path,n)
        _,ids,_,full,ack,meta,_=self.full
        if (b.n!=n or b.y!=n or b.row_map!=tuple(range(n))
                or b.requests!=self.full[0].requests[:n]
                or front["library_sha256"]!=meta["front"]):
            raise ValueError("not a leading decode block")
        compare(n,23,"tokens",ids[:n],parts["input"])
        shards=[parts[f"shard.{r}"] for r in range(4)]
        boundary=Boundary.unpack(shards)
        for k,x in vars(boundary).items():
            compare(n,23,k,getattr(self.boundary,k)[:n],x)
        # Per-owner KV, pool and tail tensors are indexed by key, not by row.
        ref={}
        for k,v in full.items():
            if k in ("hidden","logits") or k.endswith((".conv",".vk",".prob",".ids",".selected")):
                ref[k]=v[:n]
            elif len(k.split("."))==4 and int(k.split(".")[-1])<n:
                ref[k]=v
        feedback=Feedback(n,ack.commits[:n])
        feedback.validate(b)
        values={k:torch.tensor(list(raw),dtype=torch.uint8)
                for k,raw in zip(("control","samples"),feedback.pack(),strict=True)}
        ref.update(values)
        trace=Trace()
        req=[(r.history,r.length) for r in b.requests]
        for i in LAYERS:
            trace.routes[i]=ref[f"{i}.ids"]
            if i%4==3:
                trace.old[i]=old_positions(req,ref[f"{i}.selected"])
        info=dict(config=front["config"],front=meta["front"],decode_parent=self.parent,
                  budget=trace.budget(b,stage=1),shards=front["verified_shards"],
                  cpu_equal=cpu==feedback)
        self.check_prefix(path,b,info)
        # Store a small manifest, never another multi-GB copy of the same KV.
        file=path/f"back-{n}.safetensors"
        if file.exists():
            record=_metadata(file)
            if (any(record.get(k)!=json.loads(json.dumps(v)) for k,v in info.items())
                    or any(record["tensors"][k]!=describe(v) for k,v in values.items())):
                raise ValueError(f"stale decode reference {file}")
        else:
            write(file,b,values,**info)
            os.chown(file,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
        return b,parts["input"],shards,ref,feedback,info,cpu


class DecodeBank:
    """Device backup of immutable host rows, restored before each new offer."""
    def __init__(self,p,family):
        self.state=family.prefix[0]
        self.requests=family.requests
        self.copies=[]
        self.sources={}
        self.loaned=set()
        self.local=p.session if getattr(getattr(p,"session",None),"joint",False) else None
        self.dev=p.dev
        self.nbytes=0
        for layer in p.layers_range:
            keys=[state_key(r,layer) for r in self.requests]
            if any(int(self.state[k+"position"])!=4096 for k in keys):
                raise ValueError("unexpected initial decode position")
            if layer%4==3:
                kv,pools,_=p.pages_by_layer[layer]
                fields=(("kv",kv,(4096,512),torch.bfloat16,None),
                        ("pools",pools,(1024,128),torch.bfloat16,None))
                if any(self.state[k+"tail"].numel() for k in keys):
                    raise ValueError("unexpected nonempty index tail")
            else:
                fields=[]
                for field,axis in (("conv",2),("vk",0)):
                    dst,shape,dtype=p.state[f"{layer}.{field}"]
                    fields.append((field,dst,shape[1:],dtype,axis))
            for field,dst,shape,dtype,axis in fields:
                rows=[self.state[k+field] for k in keys]
                if axis is not None:
                    rows=[v.chunk(4,axis)[p.r] for v in rows]
                if any(v.shape!=shape or v.dtype!=dtype for v in rows):
                    raise ValueError(f"invalid decode bank for {layer}.{field}")
                src=p.dev.put(torch.stack(rows))
                self.copies.append((dst,src,rows[0].nbytes))
                if self.local is not None:
                    self.sources[src]=rows
                self.nbytes+=len(rows)*rows[0].nbytes

    def lend(self):
        """Between cases only. Refill any reused segments before the next seed."""
        for _,src,stride in self.copies:
            self.loaned.add(src)
            yield src,stride*len(self.requests)

    def restore(self,state,requests):
        n=len(requests)
        if state is not self.state or requests!=self.requests[:n]:
            raise ValueError("wrong snapshot for decode bank")
        if self.local is not None:
            for src in self.loaned:
                self.dev.put(torch.stack(self.sources[src]),src)
            self.loaned.clear()
            self.local.transfer([(dst,src,n*stride) for dst,src,stride in self.copies])
            return
        self.dev.select()
        for dst,src,stride in self.copies:
            size=c.c_size_t(n*stride)
            check(self.dev.acl.aclrtMemcpy(c.c_void_p(dst),size,c.c_void_p(src),size,3))
