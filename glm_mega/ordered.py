"""Independent PP0 replay in the measured Ascend arithmetic order.

No kernel output feeds the calculation. Compare every projection, integer,
mixed residual, routing input and state with the original capture. The
canonical CPU trace remains separate for auditing the change in order.
"""
import argparse
import ctypes
from pathlib import Path
from hashlib import sha256

import torch
from safetensors import safe_open

from .check_kda import _replay as kda
from .check_mhc import _replay as mhc
from .device import mapping
from .reference import dynamic, post_mix, state_key
from .protocol import Boundary
from .snapshot import read, compare
from .weights import Weights, PREFIX, EMBED

BF = torch.bfloat16


def exp(x):
    return x.contiguous().npu().exp().cpu()


def sqrt(x):
    return x.contiguous().npu().sqrt().cpu()


def div(x, y):
    return (x.contiguous().npu() / y.contiguous().npu()).cpu()


def linear(x, w):
    # The mixed kernel accumulates in FP32 before its single BF16 conversion.
    # A narrow native BF16 GEMM can take another path. See linear_probe.py.
    return router_linear(x, w).to(BF)


def router_linear(x,w):
    return torch.mm(x.contiguous().npu(),w.contiguous().npu().T,out_dtype=torch.float32).cpu()


def replay(weights, batch, ids, state, depth, check, *, recur=None, attention_impl=None, select_impl=None,
           boundary=None, layer_output=None, rank_map=map, checkpoint=None, owner_kda=None,
           retained_mixed=None,pp1_mixed=None):
    """All arguments except check are reference inputs. check is a sink."""
    if pp1_mixed is not None:
        from .decoded import leading
        # The ordered PP1 receiver uses split-K mHC but still sends its
        # leading decode requests to decoded.native, including in G1 holes.
        n=leading(pp1_mixed)
        if (boundary is None or pp1_mixed.n<65 or not n or batch.mode!="decode"
                or any(r not in pp1_mixed.requests[:n] for r in batch.requests)):
            raise ValueError("expected a subset of the PP1 mixed decode prefix")
    if retained_mixed is not None:
        # The retained cab1f8b5 sender used split-K mHC and vector sparse
        # attention for irregular mixed batches. Recomputing just the decode
        # owners must not select the pure-decode vector mHC and Cube PV.
        if (boundary is not None or depth!=24 or retained_mixed.n<128
                or retained_mixed.mode!="mixed" or batch.mode!="decode"
                or batch.requests!=retained_mixed.requests[:-1]
                or retained_mixed.requests[-1].decode or not retained_mixed.requests[-1].history):
            raise ValueError("expected the decode prefix of a retained mixed continuation")
    if boundary is None:
        hidden = weights[EMBED][ids.long()]
        x = hidden[:,None].expand(-1,4,-1)
        first=0
    else:
        if not 25 <= depth <= 45 or ids is not None or batch.row_map!=tuple(range(batch.n)):
            raise ValueError("invalid ordered PP1 replay")
        x=post_mix(boundary)
        first=24
    for i in range(first,depth):
        def w(name, r=None):
            return weights.get(f"{PREFIX}layers.{i}."+name,r,runtime=True)

        def verify(label, tensor, rank=None):
            for j in range(4) if rank is None else (rank,):
                check(i,label,j,tensor)

        if i==0:
            verify("embedding",hidden)

        def pre(x, kind):
            norm = "input_layernorm" if kind=="attn" else "post_attention_layernorm"
            from .mhc_cube_ref import split_dot, partials, reduce_partials
            projection=split_dot if len(x)>=(128 if boundary is None else 65) else None
            if retained_mixed is not None or pp1_mixed is not None:
                projection=lambda flat,fn:reduce_partials(partials(flat,fn))
            h,p,c = mhc(x, *(w(kind+"_hc."+s) for s in ("fn","scale","base")),
                        w(norm+".weight"),exp=exp,sqrt=sqrt,div=div,
                        projection=projection)
            for label,value in (("residual",x),("post",p),("comb",c),("pre",h)):
                verify(kind+"."+label,value.flatten(1))
            return h,p.unsqueeze(-1),c

        def attention(h, r):
            def att(name):
                return w("self_attn."+name,r)
            def mat(name):
                return att(name+"_proj.weight")

            f = linear(h,torch.cat([mat(n) for n in ("q","k","v","b","forget_gate.f_a","g_a")]))
            verify("qkvbfg",f,r)
            a = linear(f[:,6160:6288],mat("forget_gate.f_b"))
            g = linear(f[:,6288:],mat("g_b"))
            verify("forget",a,r)
            verify("gate",g,r)
            filters = torch.stack([att(c+"_conv1d.weight") for c in "qkv"]).view(3,16,128,4)
            start = 0
            outputs,windows,states = [],[],[]
            for req in batch.requests:
                key = state_key(req,i)
                if req.history:
                    window=state[key+"conv"].chunk(4,2)[r]
                    vk=state[key+"vk"].chunk(4,0)[r]
                else:
                    window=torch.zeros(3,3,16,128,dtype=BF)
                    vk=torch.zeros(16,128,128)
                if owner_kda is not None:
                    windows.append(window)
                    states.append(vk)
                    continue
                rows=slice(start,start+req.length)
                raw=f[rows,:6144].view(-1,3,16,128)
                update=recur if checkpoint is None else checkpoint(i,r,req,raw,recur)
                _,vk,y=kda(raw,f[rows,6144:6160],a[rows].view(-1,16,128),g[rows].view(-1,16,128),
                           filters,att("forget_gate.A_log").view(16,1),att("forget_gate.dt_bias").view(16,128),
                           att("o_norm.weight"),window,vk,exp=exp,sqrt=sqrt,div=div,recur=update)
                outputs.append(y.to(BF).flatten(1))
                windows.append(torch.cat((window,raw))[-3:])
                states.append(vk)
                start+=req.length
            if owner_kda is not None:
                if checkpoint is not None:
                    raise ValueError("cannot combine owner packing and prompt cuts")
                windows,states,y=owner_kda(
                    f[:,:6144].view(-1,3,16,128),f[:,6144:6160],a.view(-1,16,128),g.view(-1,16,128),
                    filters,att("forget_gate.A_log").view(16,1),att("forget_gate.dt_bias").view(16,128),
                    att("o_norm.weight"),windows,states,[req.length for req in batch.requests],
                    exp=exp,sqrt=sqrt,div=div,recur=recur)
            else:
                y=torch.cat(outputs)
            verify("conv",torch.stack(windows),r)
            verify("vk",torch.stack(states),r)
            verify("kda",y,r)
            z=linear(y,mat("o"))
            verify("o_proj",z,r)
            return z.float()

        def dense(h,r):
            def quant(x, name, scale):
                q,s=dynamic(x)
                verify(name,q,r)
                verify(scale,s,r)
                return q,s

            def project(q,s,keys,name):
                m=torch.cat([w("mlp."+k+"_proj.weight",r) for k in keys])
                channels=torch.cat([w("mlp."+k+"_proj.weight_scale",r) for k in keys])
                acc=torch._int_mm(q,m.T)
                verify(name,acc,r)
                return (acc.float()*channels.T*s).to(BF).float()
            q,s=quant(h,"quant","scale")
            gate,up=project(q,s,["gate","up"],"gate_up").chunk(2,1)
            gate=gate.clamp_max(10)
            u=div(torch.ones_like(gate),1+exp(-gate))
            activation=(gate*u*up.clamp(-10,10)).to(BF)
            q,s=quant(activation,"activation","down_scale")
            y=project(q,s,["down"],"down")
            verify("dense",y.to(BF),r)
            return y

        h,p,c=pre(x,"attn")
        if i%4==3:
            from .check_dsa import dsa,_attention
            from . import causal, decoded
            impl=attention_impl or _attention
            leading_impl=None
            if causal.eligible(batch):
                impl=causal.native
            elif decoded.eligible(batch) and retained_mixed is None:
                impl=decoded.native
            elif causal.mixed_eligible(batch):
                impl=causal.mixed_native
            elif causal.masked_eligible(batch):
                impl=causal.masked_native
            elif boundary is not None and decoded.leading(batch):
                leading_impl=decoded.native
                if decoded.aligned_prompt(batch):
                    from functools import partial
                    from .masked import ragged
                    impl=partial(ragged,tail=impl)
            def dsa_rank(r):
                return dsa(h,w,r,batch,state,i,verify,linear=linear,exp=exp,div=div,sqrt=sqrt,
                         attention_impl=impl,leading_impl=leading_impl,select_impl=select_impl).float()
            partial=list(rank_map(dsa_rank,range(4)))
        else:
            partial=list(rank_map(lambda r:attention(h,r),range(4)))
        y=sum(partial).to(BF)
        verify("attn.output",y)
        residual=post_mix(Boundary(y,x,p,c))
        h,p,c=pre(residual,"ffn")
        if i<3:
            y=sum(dense(h,r) for r in range(4)).to(BF)
        else:
            from .check_moe import moe
            def moe_rank(r):
                return moe(h,w,r,verify,linear=router_linear,exp=exp,div=div).float()
            y=sum(rank_map(moe_rank,range(4))).to(BF)
        verify("ffn.output",y)
        output=Boundary(y,residual,p,c)
        if layer_output is not None:
            layer_output(i,output)
        if i+1 < depth:
            x=post_mix(output)
    return output


def check_capture(weights, directory, step, depth):
    batch,data,_=read(directory / f"{step}.safetensors")
    prev=read(directory/f"{step-1}.safetensors")[1] if step else {}
    state={k[6:]:v for k,v in prev.items() if k.startswith("state.")}
    values=[]
    version=sha256(Path("build/libglm_mega.so").read_bytes()).hexdigest()
    for rank in range(4):
        with safe_open(directory/f"front{depth}-{step}-{rank}.safetensors",framework="pt") as capture:
            if version!=capture.metadata()["library_sha256"]:
                raise ValueError("capture version changed")
            values.append({k:capture.get_tensor(k) for k in capture.keys()})
    entries=sum(len(rank) for rank in values)

    def check(i, field, r, expected):
        name=f"{i}.{field}"
        actual=values[r].pop(name)
        if field in ("scale","down_scale","expert_scale","expert_down_scale"):
            actual=actual[:,:1]
        compare(batch.batch_id,i,f"rank{r}.{field}",expected,actual)
    result=replay(weights,batch,data["input"],state,depth,check)
    for r,part in enumerate(result.pack()):
        compare(step,depth-1,f"rank{r}.shard",part,values[r].pop("shard"))
    if any(values):
        raise ValueError(f"uncompared captures {list(values[0])}")
    print("ordered replay exact",batch.batch_id,depth,entries,"tensors",version)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("steps",nargs="+",type=int)
    parser.add_argument("--depth",required=True,type=int,choices=range(1,25))
    args=parser.parse_args()
    import torch_npu
    torch.npu.set_device(0)
    print("native rank",mapping(ctypes.CDLL("libascendcl.so")))
    w=Weights()
    for i in args.steps:
        check_capture(w,args.directory,i,args.depth)
