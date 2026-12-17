"""Compare early and full delivery of expert up at a three-quarter tile boundary, with op41 active."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from .check_moe import _group
from .cube import pack
from .expert_wave import stream_experts
from .front import Front
from .protocol import Batch, Request
from .routed import Routed
from .runtime import Program, devices, execute
from .snapshot import describe
from .weights import EMBED, Weights


def checked(label, t, ref):
    desc = describe(t)
    if desc != ref:
        raise ValueError(f"{label}: expected {ref}, got {desc}")


def inputs(dev, w, rank, batch):
    n = batch.n
    p = Front(dev, w, n, 1, capture=True)
    p.r = rank
    with safe_open(f"/runs/P{n}/325cd976/ordered-0.safetensors", framework="pt") as f:
        meta = json.loads(f.metadata()["record"])
        events = meta["events"]
        ids = f.get_tensor("input")
        checked("ids", ids, meta["tensors"]["input"])
        hidden = w[EMBED][ids.long()]
        checked("embedding", hidden, events[f"{rank}.0.embedding"])
        state = (dev.put(hidden), 0, 0, 0)
        for i in range(4):
            p.layer = i
            for kind in ("attn", "ffn"):
                _, *carry = p.mhc(state, kind)
                if i == 3 and kind == "ffn":
                    break
                key = f"{i}.{kind}.output"
                value = f.get_tensor(key)
                checked(key, value, events[f"{rank}.{key}"])
                state = (dev.put(value), *carry)
    pre = p.ops.pop()
    p.labels.pop()
    if pre[0] != 29 or pre[15] or pre[30] != 128:
        raise ValueError("unexpected mHC command")
    for op in p.ops:
        op[31] = batch.graph
    p.freeze([batch.graph])
    p.bind([batch])
    execute([p])
    flat = dev.get(pre[10], (n, 16384))
    checked("3.ffn.residual", flat, events[f"{rank}.3.ffn.residual"])
    return pre, {k.removeprefix(f"{rank}.3."):v for k, v in events.items()
                 if k.startswith(f"{rank}.3.")}


def plans(d, w, rank, batch, matrices, pre):
    # Use the production aliases. Only the final combined BF16 output is
    # redirected to a distinct address on every sample.
    p = Routed(d, w, batch.n, 1)
    p.layer, p.r = 3, rank
    p.expert_weights = lambda: matrices
    p.moe(pre[9])
    op = pre.copy()
    op[15] = 1
    sinkhorn = [41, pre[12]]+[0]*30
    sinkhorn[30] = 128
    cmds = [op] + p.ops[:8] + [sinkhorn] + p.ops[8:]
    if ([c[0] for c in cmds] != [29,2,14,3,22,23,24,3,15,41,3,25,3,16,26]
            or [c[29] for c in cmds] != [0,1,0,3,0,0,0,1,0,0,1,0,1,0,0]):
        raise ValueError("unexpected MoE or Sinkhorn overlap")
    up, act, down = cmds[7], cmds[11], cmds[12]
    if not (up[8] == act[9] == down[8] and up[3] == act[4] == down[3] and
            act[6] == act[8] and down[1] == act[7] != up[1] and
            up[4:8] == [4096]*4 and not up[14] and not act[10]):
        raise ValueError("unexpected grouped workspace")
    up[29] = 2
    for c in cmds:
        c[31] = batch.graph
    labels = ["3.ffn.pre"] + p.labels[:8] + ["3.sinkhorn"] + p.labels[8:]
    wave, _ = stream_experts(cmds, labels)
    return cmds, wave


def verify(d, ops, events, n):
    pre, route, group, act, combine = ops[0], ops[4], ops[5], ops[-4], ops[-1]
    h = events["expert_down"][0][0]
    for name, ptr, dt in (("ffn.pre", pre[9], torch.bfloat16),
                           ("ffn.comb", pre[12], torch.float32),
                           ("ids", route[3], torch.int32),
                           ("prob", route[4], torch.float32),
                           ("hits", group[2], torch.int32),
                           ("table", group[3], torch.int32),
                           ("expert_activation", act[7], torch.int8),
                           ("expert_down", combine[5], torch.int32),
                           ("shared", combine[8], torch.bfloat16)):
        checked(name, d.get(ptr, events[name][0], dt), events[name])
    scale = d.get(act[8], (h, 8), torch.float32)
    if not scale.eq(scale[:, :1]).all():
        raise ValueError("bad scale padding")
    checked("expert_down_scale", scale[:, :1], events["expert_down_scale"])
    for ptr, dt, width in ((act[7], torch.int8, 2048), (act[8], torch.float32, 8),
                           (combine[5], torch.int32, 4096)):
        if (d.get(ptr+h*width*dt.itemsize, (16, width), dt) != -17).any():
            raise ValueError("overwritten expert tail")


def trial(d, w, rank, matrices, n, samples):
    batch = Batch(0, (Request(0, 1, 0, n, False, True),))
    pre, events = inputs(d, w, rank, batch)
    base, wave = plans(d, w, rank, batch, matrices, pre)
    h = events["expert_down"][0][0]
    if h+16 > 8*n:
        raise ValueError("insufficient tail guard for this case")
    guard = torch.full((samples+1, n+2, 4096), -73., dtype=torch.bfloat16)
    dst = d.alloc(guard.nbytes)
    times = []
    for mode, ops in (("base",base), ("wave",wave)):
        act = ops[-4]
        for ptr, dt, width in ((act[7], torch.int8, 2048), (act[8], torch.float32, 8),
                               (act[4], torch.int32, 4096)):
            d.put(torch.full((h+16, width), -17, dtype=dt), ptr)
        d.put(guard, dst)
        p = Program(d)
        for i in range(samples+1):
            for j, op in enumerate(ops):
                cmd = op.copy()
                if cmd[0] == 26:
                    cmd[9] = dst+2*guard[i, 1].storage_offset()
                p.ops.append(cmd)
                p.labels.append(f"{i}.{j}")
        p.freeze([batch.graph])
        p.bind([batch])
        rec = execute([p])[0][0]
        ticks = rec["ticks"]
        if len(ticks) != len(p.ops) or sum(ticks.values()) != rec["end"]-rec["start"]:
            raise ValueError("incomplete MoE trace")
        y = d.get(dst, guard.shape)
        if (y[:, 0] != -73).any() or (y[:, -1] != -73).any():
            raise ValueError("combine guard")
        for i in range(samples+1):
            checked(f"merged {i}", y[i, 1:-1], events["merged"])
        verify(d, ops, events, n)
        table = d.get(act[9], (640,), torch.int32)
        tiles = int(table[0])
        prefix = (int(table[3*tiles//4+1]) & 65535) if tiles else 0
        timing = []
        for i in range(samples+1):
            t = [ticks[f"{i}.{j}"]/50 for j in range(len(ops))]
            timing.append([sum(t[7:-5]), sum(t[-5:-3]), sum(t[-3:-1]), t[-1], sum(t)])
        med = [round(median(values), 2) for values in zip(*timing[1:])]
        times.append(med)
        print(f"P{n} {mode} rank{rank} tiles={tiles} h={h} cut={prefix} exact and guards intact",
              "first_us", [round(v, 2) for v in timing[0]], "warm_chain_us",
              [round(row[-1], 2) for row in timing[1:]],
              "median_us (expert_up,shared_down,expert_down,combine,chain)", med, flush=True)
    print(f"P{n} saved_us", [round(a-b,2) for a,b in zip(*times)], flush=True)


I8, I32, F = torch.int8, torch.int32, torch.float32
H = 4096


def draw(shape):
    return torch.randint(-31, 32, shape, dtype=I8)


def edge(d, banks, table, n, counts, mixed=False):
    reqs = tuple(Request(i, 1, 4096, 1, True, False) for i in range(32)) if mixed else ()
    batch = Batch(0, reqs+(Request(len(reqs),1,0,n-len(reqs),False,True),))
    h = sum(counts)
    ids = torch.arange(72,80,dtype=I32).repeat(n,1)
    for e, count in enumerate(counts):
        ids[:count,e] = e
    _, expected_table, _, _ = _group(ids,0)
    x = d.put(draw((h+16,H)))
    channels = d.put(torch.rand(3,H)/64)
    scales = torch.rand(h+16,1).expand(-1,8).contiguous()/128
    s = d.alloc(scales.nbytes)
    gu, q = torch.full((h+16,H),-1729,dtype=I32), torch.full((h+16,2048),-99,dtype=I8)
    u, a = d.alloc(gu.nbytes), d.alloc(q.nbytes)
    comb = torch.randn(n,16)
    c = d.alloc(comb.nbytes)
    sx = d.put(torch.randint(-1024,1024,(n,1024),dtype=I32))
    sq, ss, sy = d.alloc(n*512), d.alloc(n*32), d.alloc(n*H*4)
    ip, hp = d.put(ids), d.alloc(ids.nbytes)
    p = Program(d)
    p.add("group",23,ip,hp,table,0,d.alloc(40*72*4))
    p.add("up",3,x,banks[0],u,H,H,H,H,table)
    p.ops[-1][29] = 2
    p.add("swiglu",15,sx,d.put(torch.rand(1024)/32),d.put(torch.rand(n,8)/16),sq,ss,512)
    p.add("sinkhorn",41,c)
    p.ops[-1][30] = 128
    p.add("shared",3,sq,banks[1],sy,512,H,H,512)
    p.ops[-1][29] = 1
    p.add("act",25,ip,hp,0,u,channels,s,a,s,table)
    # Only its inputs are observed. Keep the descriptor for dependency checks.
    p.add("expert_down",3,a,banks[0],u,2048,H,H,2048,table)
    p.ops[-1][29] = 1
    plans = [(p.ops,p.labels),stream_experts(p.ops,p.labels)]
    for mode,(ops,names) in enumerate(plans):
        d.put(gu,u)
        d.put(q,a)
        d.put(comb,c)
        d.put(scales,s)
        run = Program(d)
        run.ops, run.labels = ops[:-1], names[:-1]
        for op in run.ops:
            op[31] = batch.graph
        run.freeze([batch.graph])
        run.bind([batch])
        execute([run])
        if not torch.equal(d.get(table,(1,640),I32),expected_table):
            raise ValueError("table mismatch")
        result = {}
        for tag, ptr, original in (("up",u,gu), ("act",a,q), ("scale",s,scales)):
            t = d.get(ptr, original.shape, original.dtype)
            if not torch.equal(t[h:],original[h:]):
                raise ValueError(tag+" tail overwritten")
            result[tag] = describe(t)
        result["op41"] = describe(d.get(c,(n,16),F))
        result["shared"] = describe(d.get(sy,(n,H),I32))
        if not mode:
            expected = result
        elif result != expected:
            raise ValueError({k for k in result if result[k]!=expected[k]})
    print("rows",n,"capacity",batch.graph,"mixed",mixed,"h",h,
          "tiles",int(expected_table[0,0]),"exact including op41 and tails",flush=True)


def edges(d):
    torch.manual_seed(2503)
    banks = (d.put(torch.cat([pack(draw((H,H))) for _ in range(3)])),
             d.put(pack(draw((H,512)))))
    table = d.alloc(640*4)
    for case in ((1025,[129]), (513,[]), (1023,[1]), (1537,[7,13,19]),
                 (2048,[127,259],True), (8191,[129,1])):
        edge(d, banks, table, *case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--edges", action="store_true", help="only synthetic edges, without model weights")
    parser.add_argument("--sizes", type=int, nargs="+", choices=(1024,2048), default=[1024,2048])
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("positive --samples required")
    lib = args.library
    print(lib, sha256(lib.read_bytes()).hexdigest(), flush=True)
    weights = None if args.edges else Weights()
    with devices(lib) as (dev,):
        if args.edges:
            edges(dev)
            return
        temp = Routed(dev, weights, 1, 1)
        temp.layer, temp.r = 3, args.rank
        banks = temp.expert_weights()
        for size in args.sizes:
            trial(dev, weights, args.rank, banks, size, args.samples)


if __name__ == "__main__":
    main()
