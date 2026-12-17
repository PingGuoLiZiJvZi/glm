"""Independent replay of one rank's DSA. Captures only enter via verify."""
import torch
import torch.nn.functional as F

from .check_mhc import _whole64, _four
from .reference import BF, dynamic, state_key


def _sum(x):
    """Count-mode ReduceSum uses a sequential accumulator over vcadd repeats."""
    blocks = _whole64(x.unflatten(-1, (-1, 64)))
    total = blocks[..., 0]
    for value in blocks.unbind(-1)[1:]:
        total = total + value
    return total.unsqueeze(-1)


def _rms(x, norm, sqrt):
    x = x.float()
    mean = _sum(x.square()) * (1. / x.shape[-1])
    return (x * sqrt(mean + 1e-5).reciprocal() * norm.float()).to(BF)


def _index_norm(k, weight, bias, sqrt):
    x = k.float()
    x = x - _sum(x) * (1. / 128)
    inv = sqrt(_sum(x.square()) * (1. / 128) + 1e-6).reciprocal()
    return x * inv * weight.float() + bias.float()


def _compress(keys, gate, tail, ape, exp, div):
    raw = torch.cat((tail, torch.stack((keys, gate.float()), 1)))
    cut = len(raw) // 4 * 4
    if not cut:
        return torch.empty(0, 128, dtype=BF), raw
    k, g = raw[:cut].view(-1, 4, 2, 128).unbind(2)
    z = g + ape.float()
    p = exp(z - z.amax(1, keepdim=True))
    w = div(p, _four(p, 1).expand_as(p))
    return _four(w * k, 1).squeeze(1).to(BF), raw[cut:]


def _combined(iq, iw):
    weights = (iw.float() * (1. / 64)).to(BF).float()
    q = iq.view(-1, 32, 128).float() * weights.unsqueeze(-1)
    for width in (16, 8, 4, 2, 1):
        q = q[:, :width] + q[:, width:]
    return q.squeeze(1)


def _select(query, pools, history):
    """Sort whole pools by score with lower-ID tie break, emit in time order."""
    selected = torch.full((len(query), 2056), -1, dtype=torch.int32)
    offsets = torch.arange(4)
    for t, q in enumerate(query):
        end = history + t + 1
        visible = end // 4
        if visible <= 512:
            selected[t, :end] = torch.arange(end)
            continue
        products = pools[:visible].float() * q
        scores = _whole64(products[:, :64] + products[:, 64:])
        ids = scores.argsort(descending=True, stable=True)[:512].sort().values
        selected[t, :2048] = (4 * ids[:, None] + offsets).flatten()
        selected[t, 2048:2048 + end%4] = 4 * visible + offsets[:end%4]
    return selected


def _sparse_tile(q, kv, prev, exp):
    # B queries with equal tile length, 16 heads, and up to 32 key positions.
    prod = q[:, :, None] * kv[:, None]
    for width in (256, 128, 64):
        prod = prod[..., :width] + prod[..., width:]
    logits = _whole64(prod) * (1. / 16)
    peak = logits.amax(-1, keepdim=True)
    if prev is None:
        weights = exp(logits - peak)
    else:
        old, prev_denom, prev_acc = prev
        peak = torch.maximum(peak, old)
        values = exp(torch.cat((logits, old), -1) - peak)
        weights, alpha = values[..., :-1], values[..., -1:]
    denom = _whole64(F.pad(weights, (0, 64 - weights.size(-1)))).unsqueeze(-1)
    partial = weights.unsqueeze(-1) * kv[:, None]
    # Match sparse_tile's odd-length split, retaining the middle element.
    while partial.size(2) > 1:
        left = partial.size(2)
        split = (left + 1) // 2
        partial[:, :, :left-split] += partial[:, :, split:]
        partial = partial[:, :, :split]
    acc = partial.squeeze(2)
    if prev is not None:
        denom = torch.addcmul(denom, alpha, prev_denom)
        acc = prev_acc * alpha + acc
    return peak, denom, acc


def _attention(q, kv, selected, exp):
    out = torch.empty_like(q)
    # Bound each FP32 product buffer to 32 MiB. Do not pad arithmetic tails.
    for first in range(0, len(q), 32):
        x = q[first:first+32].float()
        sel = selected[first:first+32]
        counts = (sel >= 0).sum(1)
        peak = torch.empty(len(x), 16, 1)
        denom = torch.empty_like(peak)
        acc = torch.empty_like(x)
        for start in range(0, int(counts.max()), 32):
            live = (counts - start).clamp(0, 32)
            for n in live.unique().tolist():
                if not n:
                    continue
                rows, = torch.where(live == n)
                keys = kv[sel[rows, start:start+n].long()].float()
                prev = (peak[rows], denom[rows], acc[rows]) if start else None
                peak[rows], denom[rows], acc[rows] = _sparse_tile(x[rows], keys, prev, exp)
        out[first:first+len(x)] = (acc * denom.reciprocal()).to(BF)
    return out


def dsa(x, w, r, batch, state, layer, verify, *, linear, exp, div, sqrt, attention_impl=_attention, leading_impl=None,
        select_impl=None):
    """Return BF16 [N,4096] before TP4. All state reads use the input snapshot."""
    if (r not in range(4) or x.dtype != BF or x.shape != (batch.n, 4096)
            or batch.row_map != tuple(range(batch.n))):
        raise ValueError("expected a TP4 rank and BF16 [N,4096] in request order")

    def att(name):
        return w("self_attn." + name, r)

    def idx(name):
        return att("indexer." + name)

    def project(label, data, *names):
        q, token = dynamic(data)
        matrix = torch.cat([att(k + ".weight") for k in names])
        channels = torch.cat([att(k + ".weight_scale") for k in names])
        acc = torch._int_mm(q.contiguous(), matrix.T)
        verify(label, acc, r)
        return (acc.float() * channels.T * token).to(BF)

    latent = project("latent", x, "q_a_proj", "kv_a_proj_with_mqa")
    qc = _rms(latent[:, :1536], att("q_a_layernorm.weight"), sqrt)
    kv = _rms(latent[:, 1536:], att("kv_a_layernorm.weight"), sqrt)
    verify("qc", qc, r)
    verify("kv", kv, r)
    q = project("q_b", qc, "q_b_proj")
    verify("q", q, r)
    wk, wv = att("kv_b_proj.weight").view(16, 2, 256, 512).unbind(1)
    q = q.view(-1, 16, 256)
    qa = torch.stack([linear(q[:, h], wk[h].T) for h in range(16)], 1)
    verify("qa", qa.flatten(1), r)

    ik = linear(x, idx("wk.weight"))
    ig = linear(x, idx("index_kpool_compress_gate"))
    iq = linear(qc, idx("wq_b.weight"))
    iw = linear(x, idx("weights_proj.weight"))
    for key, projection in (("ik", ik), ("ig", ig), ("iq", iq), ("iw", iw)):
        verify(key, projection, r)
    ik = _index_norm(ik, idx("k_norm.weight"), idx("k_norm.bias"), sqrt)
    combined = _combined(iq, iw)
    selected = torch.empty(batch.n, 2056, dtype=torch.int32)
    regions = []
    start = 0
    for slot, req in enumerate(batch.requests):
        rows = slice(start, start + req.length)
        if req.history:
            prefix = state_key(req, layer)
            old, pools, tail = (state[prefix + k] for k in ("kv", "pools", "tail"))
            if (old.shape != (req.history, 512) or pools.shape != (req.history//4, 128)
                    or tail.shape != (req.history%4, 2, 128)
                    or (old.dtype, pools.dtype, tail.dtype) != (BF, BF, torch.float32)):
                raise ValueError("DSA state does not match request history")
        else:
            old, pools, tail = kv[:0], ik[:0].to(BF), ik.new_empty(0, 2, 128)
        new, tail = _compress(ik[rows], ig[rows], tail, idx("index_kpool_compress_ape"), exp, div)
        pools = torch.cat((pools, new))
        keys = torch.cat((old, kv[rows]))
        for name, value in (("kv", keys), ("pools", pools), ("tail", tail)):
            verify(f"{name}.{slot}", value, r)
        selected[rows] = (select_impl or _select)(combined[rows], pools, req.history)
        regions.append((rows, keys))
        start += req.length
    verify("selected", selected, r)
    # A one-row prompt can also have a full cache. Use owner mode, never
    # the query shape, to identify a leading single-step decode request.
    attention = torch.cat([
        (leading_impl if leading_impl is not None and req.decode else attention_impl)(
            qa[rows], keys, selected[rows], exp)
        for req,(rows,keys) in zip(batch.requests,regions,strict=True)])
    verify("attention", attention.flatten(1), r)
    values = torch.cat([linear(attention[:, h], wv[h]) for h in range(16)], 1)
    verify("values", values, r)
    y = project("out_acc", values, "o_proj")
    verify("o_proj", y, r)
    return y
