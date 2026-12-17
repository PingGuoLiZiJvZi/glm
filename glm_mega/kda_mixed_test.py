"""Isolated layer 0 op12, 32 live decode slots and a fresh prompt.

./dev.sh --probe9 python3 -m glm_mega.kda_mixed_test

The prompt is the frozen P256, P512, P1024 or P2048 prefix. The last 32 input rows
feed distinct nonzero decode states. These are operator fixtures, not a
replay of the benchmark's 4096-token histories.
"""
import argparse
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file

from .front import BF, Front
from .kda_blocks import bind_chunks
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare
from .weights import Weights


D = 32
MODES = ("serial", "chunk")


def descriptors(dev, weights, n, data):
    # Bind only the convolution, decay and RMS parameters for op12. No
    # projection runs here, and both modes read the very same input bytes.
    f = Front(dev, weights, n, D+2)
    def w(name):
        return f.w("self_attn."+name)
    inputs = []
    for name, width in (("qkv",6416), ("forget",2048), ("gate",2048)):
        x = data[name]
        if x.shape != (n,width) or x.dtype != BF:
            raise ValueError(f"invalid P{n} projection {name}")
        inputs.append(dev.put(torch.cat((x[-D:], x[:-D]))))
    conv = torch.stack([w(c+"_conv1d.weight") for c in "qkv"]).view(3,16,128,4)
    params = [dev.put(w(k)) for k in ("forget_gate.A_log","forget_gate.dt_bias","o_norm.weight")]
    f.add("kda", 12, *inputs, dev.put(conv.permute(3,0,1,2)), *params)
    serial = f.ops[0].copy()
    bind_chunks(f)
    ops = {"serial":serial, "chunk":f.ops[0]}
    # The prompt and unused slot start dirty. Every launch resets *all*
    # states, so a warmup cannot change the next call's decode history.
    taps = torch.full((D+2,3,3,16,128), -67., dtype=BF)
    taps[:D] = data["qkv"][-4*D:-D,:6144].reshape(D,3,3,16,128)
    vk = torch.full((D+2,16,128,128), 13.25)
    vk[:D] = data["serial.state"]*(1+torch.arange(D)[:,None,None,None]/D)
    y = torch.full((n+1,2048), -57., dtype=BF)
    initial = taps, vk, y
    for op in ops.values():
        op[8:11] = [dev.alloc(x.nbytes) for x in initial]
    return ops, initial


def plan(dev, ops, batch, *, solo=False, reverse=False):
    p = Program(dev)
    for mode in MODES[::-1] if reverse else MODES:
        op = ops[mode].copy()
        op[31] = batch.graph
        if solo:
            # Present the exact prompt as a one-request batch in local slot 0,
            # with the same physical inputs and state as mixed slot 32.
            for i, stride in ((1,6416*2), (2,2048*2), (3,2048*2),
                              (8,18432*2), (9,262144*4), (10,2048*2)):
                op[i] += D*stride
        p.ops.append(op)
        p.labels.append(mode)
    p.freeze([batch.graph])
    p.bind([batch])
    return p


def check(dev, weights, n, data):
    ops, initial = descriptors(dev, weights, n, data)
    prompt = Request(D, 1, 0, n-D, False, False)
    decoded = [Request(i, 1, 4096, 1, True, False) for i in range(D)]
    mixed = Batch(0, (*decoded, prompt))
    alone = Batch(0, (prompt,))
    solo = plan(dev, ops, alone, solo=True)
    programs = [plan(dev, ops, mixed, reverse=r) for r in (False, True)]

    def run(p):
        for op in ops.values():
            for ptr, x in zip(op[8:11], initial, strict=True):
                dev.put(x, ptr)
        ticks = execute([p])[0][0]["ticks"]
        return {mode:ticks[mode]/50 for mode in MODES}

    def read(mode):
        return tuple(dev.get(ptr, x.shape, x.dtype)
                     for ptr, x in zip(ops[mode][8:11], initial, strict=True))

    def exact(label, expected, actual):
        compare(n, 0, label, expected, actual)

    # A standalone run supplies the state after *exactly* n-32 rows.
    # Its full output must also match the independently frozen causal prefix.
    run(solo)
    expected_taps = initial[0].clone()
    expected_taps[D] = data["qkv"][-D-3:-D,:6144].reshape(3,3,16,128)
    prompt_vk = {}
    for mode in MODES:
        taps, vk, y = read(mode)
        exact(mode+".solo.conv", expected_taps, taps)
        exact(mode+".solo.vk.before", initial[1][:D], vk[:D])
        exact(mode+".solo.vk.guard", initial[1][D+1:], vk[D+1:])
        exact(mode+".solo.output.before", initial[2][:D], y[:D])
        exact(mode+".solo.output", data[mode+".out"][:-D], y[D:n])
        exact(mode+".solo.output.guard", initial[2][n:], y[n:])
        prompt_vk[mode] = vk[D].clone()
    if torch.equal(data["serial.out"][:-D], data["chunk.out"][:-D]):
        raise ValueError("frozen prefix cannot distinguish the two KDA orders")

    expected_taps[:D,:2] = initial[0][:D,1:]
    expected_taps[:D,2] = data["qkv"][-D:,:6144].reshape(D,3,16,128)
    times = {mode:[] for mode in MODES}
    for trial in range(6):
        # Alternate descriptor order. The first launch is separate from five
        # warm samples. No host reads, clears or copies enter the op timings.
        elapsed = run(programs[trial%2])
        for mode in MODES:
            times[mode].append(elapsed[mode])
            taps, vk, y = read(mode)
            if trial == 0 and mode == "serial":
                decode_vk, decode_y = vk[:D].clone(), y[:D].clone()
            tag = f"{mode}.{trial}"
            exact(tag+".conv", expected_taps, taps)
            exact(tag+".decode.vk", decode_vk, vk[:D])
            exact(tag+".decode.output", decode_y, y[:D])
            exact(tag+".prompt.vk", prompt_vk[mode], vk[D])
            exact(tag+".prompt.output", data[mode+".out"][:-D], y[D:n])
            exact(tag+".vk.guard", initial[1][D+1:], vk[D+1:])
            exact(tag+".output.guard", initial[2][n:], y[n:])
    for mode, samples in times.items():
        print(n, mode, "first_us", samples[0], "steady_us", samples[1:],
              "median_us", median(samples[1:]), flush=True)
    print(n, "decode", D, "prompt", n-D, "all states, outputs and guards exact", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, choices=(256,512,1024,2048), default=[1024,2048])
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    args = parser.parse_args()
    weights = Weights()
    with devices(args.library) as (dev,):
        for n in args.rows:
            check(dev, weights, n, load_file(f"/runs/block-real-{n}.safetensors"))
