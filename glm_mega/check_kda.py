"""Isolate KDA from upstream projection differences using the device inputs.

The alternative CPU order models kda.h. The first 128-to-64 add is explicit
in the kernel and the remaining adjacent pairs follow the 910B4-1 lane probe.
Transcendental accuracy still depends on hardware. These diagnostics never
subtract from the mismatch count.
"""
import torch

from .reference import BF, causal_conv, recurrent, rms
from .snapshot import finite


def _reduce(x, *, rms_norm=False):
    if x.dtype == torch.float64:
        return x.sum(-1)
    if not rms_norm:
        x = x[..., :64] + x[..., 64:]
    while x.size(-1) > 1:
        x = x[..., ::2] + x[..., 1::2]
    return x.squeeze(-1)


def _replay(x, raw_beta, forget, gate, filters, a_log, bias, gamma, window, vk,
            *, head=None, exp=None, sqrt=None, div=None, high_precision=False, recur=None):
    """Change FP32 reduction order, or use FP64 on a single affected head.

    Both paths keep the convolution and recurrent output BF16 rounding points.
    Supply exp, sqrt and div on CPU tensors to use independent device vector
    primitives. Scalar inversions in kda.h use CPU FP32 reciprocal here.
    """
    exp, sqrt, div = exp or torch.exp, sqrt or torch.sqrt, div or torch.div
    dtype = torch.float64 if high_precision or head is not None else torch.float32
    h = slice(None) if head is None else slice(head, head+1)
    taps = torch.cat((window[:, :, h], x[:, :, h])).to(dtype)
    weights = filters[:, h].to(dtype)
    value = taps[:-3] * weights[..., 0]
    for t in range(1, 4):
        value += taps[t:t+len(x)] * weights[..., t]
    qkv = div(value, 1 + exp(-value)).to(BF)
    q, k, v = qkv.to(dtype).unbind(1)
    for vectors in (q, k):
        norm = sqrt(_reduce(vectors.square()))
        vectors.mul_(norm.masked_fill(norm == 0, 1).reciprocal().unsqueeze(-1))
    q *= 128 ** -.5

    def sigmoid(a):
        return div(torch.ones_like(a), 1 + exp(-a))

    beta = sigmoid(raw_beta[:, h].to(dtype))
    f = forget[:, h].to(dtype) + bias[h].to(dtype)
    decay = exp(-5 * sigmoid(exp(a_log[h].to(dtype)) * f))
    if recur is not None and dtype==torch.float32:
        state,out=recur(q,k,v,beta,decay,vk[h])
    else:
        state = vk[h].to(dtype).clone()
        out = torch.empty_like(v, dtype=BF)
        for t in range(len(x)):
            state *= decay[t, :, None]
            delta = (v[t] - _reduce(state * k[t, :, None])) * beta[t, :, None]
            state += delta[:, :, None] * k[t, :, None]
            out[t] = _reduce(state * q[t, :, None])

    y = out.to(dtype)
    var = _reduce(y.square(), rms_norm=True) / 128
    y *= sqrt(var + 1.e-5).reciprocal().unsqueeze(-1)
    y *= gamma.to(dtype)
    y *= sigmoid(gate[:, h].to(dtype))
    return qkv, state, y


def _diff(name, ref, actual):
    if ref.shape != actual.shape or ref.dtype != actual.dtype:
        raise ValueError(f"unexpected {name} shape or dtype")
    finite(name, actual)
    finite(name+".reference", ref)
    bits = torch.int16 if ref.dtype == BF else torch.int32
    mask = ref.contiguous().view(bits) != actual.contiguous().view(bits)
    result = dict(differences=int(mask.sum()), elements=ref.numel())
    if result["differences"]:
        first = mask.flatten().byte().argmax()
        idx = tuple(int(i) for i in torch.unravel_index(first, ref.shape))
        result.update(index=idx, reference=ref[idx].item(), actual=actual[idx].item(),
                      max_abs=(ref.float()-actual.float()).abs().max().item())
    return result, mask


def _probe(debug, args, actual_vk, actual_y, rank, history, *, exp=None, sqrt=None, div=None):
    """Each check consumes the preceding *observed* values to break error chains.

    Rebuild the VK sequence from the measured decay, correction and key. Check
    the correction, pre-round dot, gated output and final state independently.
    """
    exp, sqrt, div = exp or torch.exp, sqrt or torch.sqrt, div or torch.div
    x, raw_beta, forget, gate, filters, a_log, bias, gamma, window, vk = args
    debug = debug.reshape(len(x), 16, 1168)
    if debug.dtype != torch.float32:
        raise ValueError("KDA probe must be FP32")
    finite("kda_debug", debug)
    qkv, decay, q, k, delta, raw, sigmoid, aux = debug.split((384, 128, 128, 128, 128, 128, 128, 16), -1)
    nq, nk, beta, a, invq, invk = aux[..., :6].unbind(-1)
    inv, denom = aux[..., 8:10].unbind(-1)
    checks = []
    changed = {}

    def check(name, ref, actual):
        checks.append(name)
        result, mask = _diff(name, ref, actual)
        if result["differences"]:
            idx = result["index"]
            row, head = (len(x)-1, idx[0]) if name == "vk" else idx[:2]
            result.update(position=history+row, global_head=rank*16+head)
            if actual.dtype == torch.float32:
                result["one_ulp"] = int((mask & (torch.nextafter(ref, actual) == actual)).sum())
            changed[name] = result

    taps = torch.cat((window, x)).float()
    acc = taps[:-3] * filters[..., 0].float()
    for i in range(1, 4):
        acc += taps[i:i+len(x)] * filters[..., i].float()
    rounded = div(acc, 1 + exp(-acc)).to(BF).float()
    check("conv_silu", rounded.transpose(1, 2).flatten(2), qkv)
    u, z, value = qkv.chunk(3, -1)
    check("q_norm", sqrt(_reduce(u.square())), nq)
    check("k_norm", sqrt(_reduce(z.square())), nk)
    check("exp_A", exp(a_log).view(1, 16).expand_as(a), a)
    check("beta", div(torch.ones_like(beta), 1 + exp(-raw_beta.float())), beta)
    logit = (forget.float() + bias) * a.unsqueeze(-1)
    check("decay", exp(-5 * div(torch.ones_like(logit), 1 + exp(-logit))), decay)
    check("inv_q", torch.where(nq == 0, 0., nq.reciprocal()), invq)
    check("inv_k", torch.where(nk == 0, 0., nk.reciprocal()), invk)
    check("q", u * invq[..., None] * (128 ** -.5), q)
    check("k", z * invk[..., None], k)

    state = vk.clone()
    corrections, outputs = torch.empty_like(delta), torch.empty_like(raw)
    for t in range(len(x)):
        state *= decay[t, :, None]
        corrections[t] = (value[t] - _reduce(state * k[t, :, None])) * beta[t, :, None]
        state += delta[t, :, :, None] * k[t, :, None]
        outputs[t] = _reduce(state * q[t, :, None])
    check("correction", corrections, delta)
    check("dot_q", outputs, raw)
    check("vk", state, actual_vk)
    y = raw.to(BF).float()
    check("rms_denom", sqrt(_reduce(y.square(), rms_norm=True) / 128 + 1.e-5), denom)
    check("rms_inverse", denom.reciprocal(), inv)
    check("sigmoid_gate", div(torch.ones_like(sigmoid), 1 + exp(-gate.float())), sigmoid)
    check("kda", (y * inv[..., None] * gamma.float() * sigmoid).to(BF), actual_y)
    first = min(changed, key=lambda k: changed[k]["position"], default=None)
    return dict(checks=checks, first=first, mismatches=changed)


@torch.inference_mode()
def compare_kda(p, batch, vals, initial, *, exp=None, sqrt=None, div=None):
    """Return JSON diagnostics for a Front with the isolated layer selected.

    vals contains captured qkvbfg, forget, gate and kda. Optional conv and vk
    entries are the batch of rank-local state snapshots after execution.
    Optional kda_debug holds the GLM_PROBE intermediate capture.
    initial is the list of full-head prefix snapshots from initial_for().
    """
    if len(initial) != len(batch.requests) or batch.row_map != tuple(range(batch.n)):
        raise ValueError("KDA isolation requires initial state in request order")

    def w(key):
        return p.w("self_attn."+key)

    def fetch(name):
        if name in vals:
            return vals[name]
        return p.dev.get(*p.state[f"{p.layer}.{name}"])

    n = batch.n
    for name, width in (("qkvbfg", 6416), ("forget", 2048), ("gate", 2048), ("kda", 2048)):
        if vals[name].shape != (n, width) or vals[name].dtype != BF:
            raise ValueError(f"invalid KDA input {name}")
        finite(name, vals[name])

    x = vals["qkvbfg"][:, :6144].view(n, 3, 16, 128)
    raw_beta = vals["qkvbfg"][:, 6144:6160]
    forget, gate, y = (vals[k].view(n, 16, 128) for k in ("forget", "gate", "kda"))
    filters = torch.stack([w(c+"_conv1d.weight") for c in "qkv"]).view(3, 16, 128, 4)
    a_log = w("forget_gate.A_log").float().view(16, 1)
    bias = w("forget_gate.dt_bias").float().view(16, 128)
    gamma = w("o_norm.weight")
    decay = (-5 * (a_log.exp() * (forget.float() + bias)).sigmoid()).exp()
    beta = raw_beta.float().sigmoid()
    actual_conv, actual_vk = fetch("conv"), fetch("vk")
    report = dict(batch_id=batch.batch_id, layer=p.layer, rank=p.r, differences=0, requests=[])
    start = 0
    for slot, (req, prior) in enumerate(zip(batch.requests, initial)):
        if bool(req.history) != (prior is not None):
            raise ValueError("incorrect initial KDA history")
        if prior is None:
            window = x.new_zeros(3, 3, 16, 128)
            vk = x.new_zeros(16, 128, 128, dtype=torch.float32)
        else:
            window = prior["conv"].chunk(4, -2)[p.r]
            vk = prior["vk"].chunk(4, -3)[p.r]
        rows = slice(start, start + req.length)
        qkv, taps = causal_conv(x[rows], window, filters)
        out, state = recurrent(qkv, decay[rows], beta[rows], vk)
        expected = rms(out, gamma, gate[rows])
        record = dict(request_id=req.request_id, generation=req.generation, history=req.history)
        record["conv"], _ = _diff("conv", taps, actual_conv[slot])
        record["vk"], vk_diff = _diff("vk", state, actual_vk[slot])
        record["kda"], y_diff = _diff("kda", expected, y[rows])
        report["differences"] += sum(record[k]["differences"] for k in ("conv", "vk", "kda"))
        args = (x[rows], raw_beta[rows], forget[rows], gate[rows], filters,
                a_log, bias, gamma, window, vk)
        if "kda_debug" in vals:
            debug = vals["kda_debug"].reshape(n, 16, 1168)[rows]
            record["probe"] = _probe(debug, args, actual_vk[slot], y[rows], p.r, req.history,
                                     exp=exp, sqrt=sqrt, div=div)
        if record["vk"]["differences"] or record["kda"]["differences"]:
            ordered_qkv, ordered_vk, ordered_y = _replay(*args, exp=exp, sqrt=sqrt, div=div)
            record["reference_vs_ordered_qkv"], _ = _diff("qkv", qkv, ordered_qkv)
            high_precision = {}
            for key, ordered, observed, mask, axis in (
                ("vk", ordered_vk, actual_vk[slot], vk_diff, 0),
                ("kda", ordered_y.to(BF), y[rows], y_diff, 1),
            ):
                item = record[key]
                diag, remaining = _diff(key, ordered, observed)
                item["ordered_differences"] = diag["differences"]
                item["matched_by_ordered"] = int((mask & ~remaining).sum())
                if "index" in item:
                    idx = list(item["index"])
                    item["ordered_at_first"] = ordered[tuple(idx)].item()
                    head = idx[axis]
                    item["global_head"] = p.r*16 + head
                    item["position"] = req.history + idx[0] if key == "kda" else req.end-1
                    if head not in high_precision:
                        _, high_vk, high_y = _replay(*args, head=head)
                        high_precision[head] = {"vk": high_vk, "kda": high_y}
                    idx[axis] = 0
                    item["fp64_before_rounding"] = high_precision[head][key][tuple(idx)].item()
        report["requests"].append(record)
        start += req.length
    return report
