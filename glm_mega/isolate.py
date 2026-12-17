"""PP0 checks on frozen model inputs. No stage timing claims."""
import argparse
from hashlib import sha256
import os
from safetensors.torch import save_file
from pathlib import Path

import torch

from .front import Front, Exchange
from .routed import Routed
from .reference import project, run, Trace, state_key
from .runtime import devices, execute
from .snapshot import read, compare, finite
from .weights import Weights

BF = torch.bfloat16
FP = torch.float32


def capture(values, path):
    save_file(values, path, metadata=dict(library_sha256=sha256(
        Path("build/libglm_mega.so").read_bytes()).hexdigest()))
    os.chown(path, int(os.environ["GLM_UID"]), int(os.environ["GLM_GID"]))


def initial_for(batch, data, layer):
    result = []
    for r in batch.requests:
        if not r.history:
            result.append(None)
        else:
            p = "state."+state_key(r, layer)
            if data[p+"position"].item() != r.history:
                raise ValueError("prefix length changed")
            names=("kv","pools","tail") if layer%4==3 else ("conv","vk")
            result.append({key:data[p+key] for key in names})
    return result


def inspect(name, expected, actual):
    finite(name, actual)
    diff = actual != expected
    count = int(diff.sum())
    if count:
        where = tuple(diff.nonzero()[0].tolist())
        print(name, "first", where, "expected", expected[where].item(), "actual", actual[where].item(),
              "differing", count, "of", actual.numel(), "max", (actual.float()-expected.float()).abs().max().item())
    return count


def local(w, dev, batch, data, prev):
    # Feed the same FFN pre snapshot even if the attention result diverged.
    p = Front(dev, w, batch.graph, len(batch.requests), capture=True)
    emb = p.embed(data["input"])
    out = p.mhc(emb, "attn")
    p.kda(out[0], initial_for(batch, prev, 0))
    p.dense(dev.put(data["trace.0.ffn.pre"]))
    p.freeze([batch.graph])
    p.bind([batch])
    print("subgraph ticks", execute([p]))
    vals = {k[2:]:v for k,v in p.read(batch.n).items()}
    if dev.get(p.error, 1, torch.int32).item():
        raise ValueError("invalid token on device")
    compare(batch.batch_id,0,"embedding",data["trace.0.embedding"],vals["embedding"])
    for key, (ptr, shape, dtype) in p.state.items():
        vals[key.split(".")[1]] = dev.get(ptr, shape, dtype)
    capture(vals, f"/runs/local-{batch.batch_id}.safetensors")
    changes = 0
    for key in ("attn.residual","attn.post","attn.comb","attn.pre"):
        changes += inspect(key,data["trace.0."+key].flatten(1),vals[key])
    def weight(name):
        return p.w("self_attn."+name+".weight")
    qkvbfg = torch.cat([weight(k+"_proj") for k in ("q","k","v","b","forget_gate.f_a","g_a")])
    changes += inspect("qkvbfg",project(vals["attn.pre"],qkvbfg),vals["qkvbfg"])
    for key, off, mat in (("forget",6160,"forget_gate.f_b_proj"),("gate",6288,"g_b_proj")):
        changes += inspect(key,project(vals["qkvbfg"][:,off:off+128],weight(mat)),vals[key])
    changes += inspect("o_proj",project(vals["kda"],weight("o_proj")),vals["o_proj"])
    for key, (ptr, shape, dtype) in p.state.items():
        field = key.split(".")[1]
        expected = torch.stack([data["state."+state_key(r,0)+field].chunk(4,-2 if field == "conv" else -3)[dev.rank]
                                for r in batch.requests])
        changes += inspect(key, expected, vals[field])
    for key, tag in (("quant", "mlp.gate_proj.0"), ("activation","mlp.down_proj.0")):
        changes += inspect(key, data["trace.0."+tag+".int8"],vals[key])
    for key, activation, matrices in (("gate_up","quant",("gate","up")), ("down","activation",("down",))):
        m = torch.cat([p.w("mlp."+k+"_proj.weight") for k in matrices])
        compare(batch.batch_id,0,key,torch._int_mm(vals[activation],m.T),vals[key])
    z = (vals["down"].float()*p.w("mlp.down_proj.weight_scale").view(1,-1)*vals["down_scale"][:,:1]).to(BF)
    changes += inspect("dense", z, vals["dense"])
    return changes


def group(w, ranks, inputs, depth, directory):
    # Weights and work buffers are allocated only once across both probes.
    size=max(batch.graph for batch,_,_ in inputs)
    e = Exchange(ranks, size, buffers=depth*2)
    programs = []
    for trial,(batch,data,prev) in enumerate(inputs):
        initial=[initial_for(batch,prev,i) for i in range(depth)]
        if not programs:
            for d in ranks:
                p = Routed(d, w, size, len(batch.requests), e, capture=True)
                boundary=p.layers(data["input"],depth,initial,batch=batch)
                p.publish(boundary)
                p.freeze({b.graph for b,_,_ in inputs})
                programs.append(p)
        else:
            for p in programs:
                p.restore(batch,data["input"],initial)
        for p in programs:
            p.bind([batch])
        traces=execute(programs)
        print("subgraph",batch.batch_id,depth,"rank ticks", [v[0]["end"]-v[0]["start"] for v in traces])
        e.check(ranks,depth*2*(trial+1))
        for p in programs:
            if p.dev.get(p.error,1,torch.int32).item():
                raise ValueError("invalid embedding")
            v=p.read(batch.n)
            for key,state in p.state.items():
                v[key]=p.dev.get(*state)
            v["shard"]=p.dev.get(p.shard,10260*batch.n,torch.uint8)
            capture(v, f"{directory}/front{depth}-{batch.batch_id}-{p.r}.safetensors")


def audit(w,batch,data,prev,depth,directory):
    from safetensors.torch import load_file
    values=[load_file(f"{directory}/front{depth}-{batch.batch_id}-{r}.safetensors") for r in range(4)]
    exact = {}
    state = {k[6:]:v for k,v in prev.items() if k.startswith("state.")}
    _, expected = run(w,batch,data["input"],state,Trace(lambda i,k,v:exact.update({f"{i}.{k}":v})),0,depth)
    changes = 0
    for i in range(depth):
        for key in ("attn.pre","attn.output","ffn.pre","ffn.output"):
            name = f"{i}.{key}"
            out = values[0][name]
            for j, v in enumerate(values[1:],1):
                compare(batch.batch_id,i,f"{key}.rank{j}",out,v[name])
            changes += inspect(name, exact[name], out)
        if i>=3:
            ids=exact[f"{i}.gate.ids"].int()
            changes+=inspect(f"{i}.route", ids, values[0][f"{i}.ids"])
            for v in values[1:]:
                compare(batch.batch_id,i,"ids",values[0][f"{i}.ids"],v[f"{i}.ids"])
        if i%4==3:
            for slot,r in enumerate(batch.requests):
                for key in ("kv","pools","tail"):
                    name=state_key(r,i)+key
                    changes+=inspect(name,expected[name],values[0][f"{i}.{key}.{slot}"])
            continue
        for key in ("conv","vk"):
            result = torch.cat([v[f"{i}.{key}"] for v in values],-2 if key == "conv" else -3)
            for slot,r in enumerate(batch.requests):
                name = state_key(r,i)+key
                changes += inspect(name,expected[name],result[slot])
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("steps", type=int,nargs="+")
    parser.add_argument("--depth",type=int,choices=range(1,25))
    args = parser.parse_args()
    inputs=[]
    for step in args.steps:
        batch,data,_ = read(args.directory/f"{step}.safetensors")
        prev = read(args.directory/f"{step-1}.safetensors")[1] if step else {}
        inputs.append((batch,data,prev))
    w = Weights()
    with devices() as ranks:
        print("physical", [d.physical for d in ranks])
        if args.depth:
            group(w,ranks,inputs,args.depth,args.directory)
        else:
            differences=sum(local(w,ranks[0],*item) for item in inputs)
    if args.depth:
        differences=sum(audit(w,*item,args.depth,args.directory) for item in inputs)
    if differences:
        raise SystemExit(f"unresolved differences: {differences}")
    print("exact compared outputs")


if __name__ == "__main__":
    main()
