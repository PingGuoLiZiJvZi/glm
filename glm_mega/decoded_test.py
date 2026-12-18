"""Check decode attention with real D1/D2 selections and a sparse long page table."""
import argparse
import ctypes
import os
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from .decoded import emit,native
from .device import mapping
from .protocol import Batch,Request
from .runtime import Program,devices,execute
from .snapshot import compare,finite


def fixture(label,ends):
    from .ordered import exp
    from .attention import attention
    g=torch.Generator().manual_seed(2064+sum(ends))
    n=len(ends)
    q=torch.randn(n,16,512,generator=g).bfloat16()
    q[:,0]=0
    selected=torch.full((n,2056),-1,dtype=torch.int32)
    table=torch.full((n+1,8192),-1,dtype=torch.int32)
    slots=[]
    refs=[]
    for i,end in enumerate(ends):
        pooled=min(end//4*4,2048)
        live=pooled+end%4
        if label in ("D1","D1next","D2","D4","D8"):
            folder=f"/runs/D{n}"
            step=2 if label=="D1next" else n
            with safe_open(f"{folder}/ordered-{step}.safetensors",framework="pt") as f:
                kv=f.get_tensor(f"0.3.kv.{i}")
                selected[i]=f.get_tensor("3.selected")[i]
            assert len(kv)==end
        else:
            group=torch.randperm(end//4,generator=g)[:512].sort().values
            selected[i,:pooled]=(4*group[:,None]+torch.arange(4)).flatten()
            selected[i,pooled:live]=torch.arange(end//4*4,end)
            kv=torch.empty(end,512,dtype=torch.bfloat16)
            kv[selected[i,:live].long()]=torch.randn(live,512,generator=g).bfloat16()
        pages=(selected[i,:live]//128).unique()
        for page in pages:
            table[n-i,page]=len(slots)
            chunk=kv[int(page)*128:(int(page)+1)*128]
            slots.append(torch.nn.functional.pad(chunk,(0,0,0,128-len(chunk)),value=-37))
        args=q[i:i+1],kv,selected[i:i+1],exp
        ref=native(*args,details=True)
        ref["old"]=attention(*args)
        refs.append(ref)
    perm=torch.randperm(len(slots),generator=g)
    table[table>=0]=perm[table[table>=0].long()].int()
    result={k:torch.cat([r[k] for r in refs]) for k in refs[0]}
    result.update(q=q,selected=selected,pages=table,kv=torch.stack(slots)[perm.argsort()])
    return result


def trial(d,label,ends,ref):
    n=len(ends)
    p=Program(d)
    batch=Batch(0,tuple(Request(i,1,end-1,1,True,False) for i,end in enumerate(ends)))
    q,kv,idx,pg=(d.put(ref[k]) for k in ("q","kv","selected","pages"))
    outputs={}
    def out(name,key):
        t=ref[key]
        buf=torch.full((t.numel()+32,),-71.,dtype=t.dtype)
        buf[16:-16]=torch.nan
        ptr=d.put(buf)
        outputs[name]=ptr,key
        return ptr+16*t.element_size()
    vt=out("vt","vt")
    logits=out("prob","prob")
    p.add("raw",34,q,kv,idx,pg,8192,out("raw","raw"))
    for i in range(7):
        p.add(f"old{i}",21,q,kv,idx,pg,8192,out(f"old{i}","old"))
        emit(p,i,q,kv,idx,pg,8192,logits,vt,out(f"new{i}","out"))
    p.freeze([batch.graph])
    p.bind([batch])
    addr=d.get(p.queue,1,torch.int64).item()
    desc=d.get(addr,(n,8),torch.int32)
    desc[:,3]=torch.arange(n,0,-1)
    d.put(desc,addr)
    ticks=execute([p])[0][0]["ticks"]
    old=[ticks[f"old{i}"]/50 for i in range(7)]
    parts=[[ticks[f"{i}.decoded_{s}"]/50 for s in ("qk","vt","softmax","pv")] for i in range(7)]
    new=[sum(x) for x in parts]
    print(label,"old",old,"new",new,"last components",parts[-1],
          "median us",median(old[1:]),median(new[1:]),flush=True)
    errors=[]
    for name,(addr,key) in outputs.items():
        t=ref[key]
        buf=d.get(addr,t.numel()+32,t.dtype)
        if not (buf[:16].eq(-71).all() and buf[-16:].eq(-71).all()):
            raise ValueError(f"{label}.{name} guard")
        actual=buf[16:-16].view_as(t)
        finite(name,actual)
        try:
            compare(0,3,f"{label}.{name}",t,actual)
        except ValueError as error:
            errors.append(str(error))
            print(error,int((t!=actual).sum()),flush=True)
    print(label,"failed checks",len(errors),flush=True)
    return errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    parser.add_argument("--mixed",action="store_true")
    parser.add_argument("--library",type=Path,default=Path("build/libglm_mega.so"))
    parser.add_argument("--sizes",nargs="+",type=int,choices=range(1,65))
    args=parser.parse_args()
    cases={"D1":[4097],"D1next":[4098],"D2":[4097,4097],
           "two_tails":[2048,4099],"long":[1048575]}
    if args.mixed:
        cases={"mixed64":[4096+i%4 for i in range(53)]+[2,7,16,36,127,128,129,1041,2045,2046,2047]}
    elif args.sizes:
        cases={f"D{k}":([4097]*k if k in (1,2,4,8)
                        else [4096+i%4 for i in range(k)]) for k in args.sizes}
    paths={k:Path(f"/runs/decoded-{k}.safetensors") for k in cases}
    if args.native:
        import torch_npu
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so"))!=[8]:
            raise RuntimeError("single development device required")
        for label,ends in cases.items():
            save_file(fixture(label,ends),paths[label])
            os.chown(paths[label],int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
            print("native",label,flush=True)
    else:
        errors=[]
        with devices(args.library) as (d,):
            for label,ends in cases.items():
                errors.extend(trial(d,label,ends,load_file(paths[label])))
        if errors:
            raise RuntimeError(errors[0])


if __name__=="__main__":
    main()
