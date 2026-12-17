"""Replay mHC from the captured BF16 residual with the two FP32 orders and FP64.

The 910B4-1 WholeReduceSum lane order is checked with 30 cancellation probes.
The configurable vector operations accept and return CPU FP32 tensors. This
lets an independent device primitive be substituted for the CPU operation.
"""

from itertools import permutations

import torch

from .reference import pre_mix
from .snapshot import finite


def _whole64(x):
    # Observed cancellation order of lane bits: 0, 1, 2, 3, 4, 5.
    if x.shape[-1] != 64:
        raise ValueError("expected 64 lanes")
    for _ in range(6):
        x = x[..., ::2] + x[..., 1::2]
    return x[..., 0]


def check_lanes(lanes):
    """Check cancellation probes from one WholeReduceSum of each row.

    The unit survives exactly when the two large inputs meet before the unit
    reaches their partial sum. All ordered pairs of lane bits are exercised.
    """
    probes = torch.zeros(30, 64, dtype=torch.float32)
    for row, (i, j) in enumerate(permutations(range(6), 2)):
        probes[row, 0] = 2.0**80
        probes[row, 1 << i] = -(2.0**80)
        probes[row, 1 << j] = 1.
    if lanes.dtype != probes.dtype or not torch.equal(lanes.cpu(), _whole64(probes)):
        raise ValueError("observed lane sums disagree with adjacent pairs")


def _dot(x):
    # device/mhc.h hc_dot: add the two halves, 128 repeats, then 1 repeat.
    first = _whole64((x[..., :8192] + x[..., 8192:]).unflatten(-1, (128, 64)))
    return _whole64(first[..., :64] + first[..., 64:])


def _energy(x):
    # CANN 9.1 dav_c220/kernel_operator_vec_reduce_impl.h, count overload:
    # vcadd(...,1) and get_acc_val() accumulate one repeat at a time.
    blocks = _whole64(x.square().view(-1, 64, 64))
    total = blocks[:, 0]
    for v in blocks.unbind(1)[1:]:
        total = total + v
    return total[:, None]


def _four(x, axis):
    a, b, c, d = x.unbind(axis)
    return (a + b + c + d).unsqueeze(axis)


def _exp(x):
    # CPU model: exp rounded to working precision at the instruction boundary.
    return x.double().exp().to(x.dtype)


def _replay(x, fn, scale, base, norm, *, exp=None, sqrt=None, div=None,
            high_precision=False, capture=None, projection=None):
    exp, sqrt, div = exp or _exp, sqrt or torch.sqrt, div or torch.div
    dtype = torch.float64 if high_precision else torch.float32
    flat = x.flatten(1).to(dtype)
    fn, scale, base, norm = (a.to(dtype) for a in (fn, scale, base, norm))
    if high_precision:
        energy = flat.square().sum(-1, keepdim=True)
        dots = flat @ fn.T
    else:
        energy = _dot(flat.square()).unsqueeze(1)
        # Avoid materializing N x 24 x 16384 simultaneously on long chunks.
        dots = (projection(flat,fn) if projection is not None
                else torch.stack([_dot(flat * w) for w in fn], dim=1))

    def stage(name, value):
        return capture(name, value) if capture is not None else value

    energy = stage("energy", energy)
    inv = stage("inv", sqrt(energy / 16384 + 1e-5).reciprocal())
    dots = stage("dots", dots)
    # CCE contracts (dot * inv) * scale + base into one mul and one FMA.
    scales = scale.repeat_interleave(torch.tensor([4, 4, 16]))
    z = stage("logits", torch.addcmul(base, dots * inv, scales))
    gates = stage("gates", div(torch.ones_like(z[:, :8]), 1 + exp(-z[:, :8])))
    post = gates[:, 4:] * 2
    c = z[:, 8:].view(-1, 4, 4)
    c = exp(c - c.amax(-1, keepdim=True))
    for t in range(20):
        if t == 0:
            c = c / _four(c, -1) + 1e-6
        else:
            c = c / (_four(c, -1) + 1e-6)
        c = c / (_four(c, -2) + 1e-6)
    # The intervening BF16 round is part of both computations.
    y = _four(x.to(dtype) * (gates[:, :4] + 1e-6).unsqueeze(-1), 1)
    y = stage("rounded", y.squeeze(1).bfloat16().to(dtype))
    total = y.square().sum(-1, keepdim=True) if high_precision else _energy(y)
    total = stage("rms_energy", total)
    inv_rms = sqrt(total / 4096 + 1e-5).reciprocal()
    hidden = (y * inv_rms * norm).bfloat16()
    return hidden, post, c


def _mismatch(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("shape or dtype mismatch")
    bits = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
    return x.contiguous().view(bits) != y.contiguous().view(bits)


def _stats(ref, aiv, fp64, actual):
    ref, aiv, fp64, actual = (t.flatten(1) for t in (ref, aiv, fp64, actual))
    for name, t in zip(("reference", "aiv", "fp64", "actual"), (ref, aiv, fp64, actual)):
        finite(name, t)
    changed = _mismatch(ref, actual)
    residual = _mismatch(aiv, actual)

    def maxerr(a, b):
        return (a.double() - b.double()).abs().max().item()

    def first(mask):
        if not mask.any():
            return None
        row, col = mask.nonzero()[0].tolist()
        return dict(row=row, column=col, reference=ref[row, col].item(),
                    aiv=aiv[row, col].item(), fp64=fp64[row, col].item(),
                    actual=actual[row, col].item())

    return dict(elements=ref.numel(), changed=int(changed.sum()), first=first(changed),
                max_abs=maxerr(ref, actual), reproduced=int((changed & ~residual).sum()),
                unresolved=int((changed & residual).sum()), first_unresolved=first(changed & residual),
                aiv_mismatches=int(residual.sum()), max_aiv_abs=maxerr(aiv, actual),
                max_ref_fp64=maxerr(ref, fp64), max_aiv_fp64=maxerr(aiv, fp64),
                max_actual_fp64=maxerr(actual, fp64))


def _inputs(p, vals, kind):
    if kind not in ("attn", "ffn"):
        raise ValueError(kind)
    x = vals[kind + ".residual"].cpu()
    if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != 16384 or not x.shape[0]:
        raise ValueError("expected [N,16384] BF16 residual")
    finite("residual", x)
    prefix = kind + "_hc."
    name = "input_layernorm" if kind == "attn" else "post_attention_layernorm"
    args = [p.w(k).cpu() for k in (prefix + "fn", prefix + "scale", prefix + "base", name + ".weight")]
    return x.view(-1, 4, 4096), *args


@torch.no_grad()
def compare_mhc(p, vals, kind="attn", *, exp=None, sqrt=None, div=None):
    """Diagnose one layer and branch. Does not validate the incoming residual."""
    args = _inputs(p, vals, kind)
    ref = pre_mix(*args)
    aiv = _replay(*args, exp=exp, sqrt=sqrt, div=div)
    fp64 = _replay(*args, high_precision=True)
    return {kind + "." + name: _stats(ref[i], aiv[i], fp64[i], vals[kind + "." + name].cpu())
            for i, name in enumerate(("pre", "post", "comb"))}


@torch.no_grad()
def check_details(p, vals, details, kind="attn", *, exp=None, sqrt=None, div=None):
    """Isolate each operation by restoring its observed input after comparison."""
    args = _inputs(p, vals, kind)
    if details.shape != (len(args[0]), 4352) or details.dtype != torch.float32:
        raise ValueError("invalid mHC details layout")
    d = details.cpu()
    observed = dict(energy=d[:, :1], inv=d[:, 200:201], dots=d[:, 8:200:8],
                    logits=d[:, 208:232], gates=d[:, 232:240], rounded=d[:, 256:],
                    rms_energy=d[:, 240:241])
    observed.update({name: vals[kind + "." + name].cpu() for name in ("pre", "post", "comb")})
    report = {}

    def capture(name, expected):
        actual = observed[name]
        finite(name, expected)
        finite(name, actual)
        diff = _mismatch(expected, actual)
        item = dict(elements=expected.numel(), mismatches=int(diff.sum()))
        if item["mismatches"]:
            idx = tuple(diff.nonzero()[0].tolist())
            item.update(index=idx, expected=expected[idx].item(), actual=actual[idx].item(),
                        max_abs=(expected - actual).abs().max().item())
        report[name] = item
        return actual

    outputs = _replay(*args, exp=exp, sqrt=sqrt, div=div, capture=capture)
    for name, value in zip(("pre", "post", "comb"), outputs):
        capture(name, value.flatten(1))
    return report
