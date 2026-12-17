"""Teacher-forced text reference, independent of the device graph.

The state is in logical request order. Only the external interface is packed.
All dots use FP32 accumulation or exact signed int8 x int8 -> int32.
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .budget import old_positions, reference_budget
from .protocol import Boundary, Feedback

BF = torch.bfloat16
BASE = "model.language_model."
EOS = (154820, 154827, 154829)


def rms(x, weight, gate=None):
    v = x.float()
    v = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-5) * weight.float()
    if gate is not None:
        v *= gate.float().sigmoid()
    return v.to(BF)


def dynamic(x):
    x = x.float()
    high = x.abs().amax(-1, keepdim=True)
    scale = torch.where(high == 0, 1., high / 127.)
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale


def project(x, weight):
    return F.linear(x.float(), weight.float()).to(BF)


def post_mix(b):
    result = b.hidden.float().unsqueeze(1) * b.post
    for j in range(4):
        result.add_(b.residual[:, j:j+1, :].float() * b.comb[:, j, :, None])
    return result.to(BF)


def pre_mix(x, fn, scale, base, norm):
    v, eps = x.float(), 1e-6
    flat = v.flatten(1)
    inv = torch.rsqrt(flat.square().mean(1, keepdim=True) + 1e-5)
    mix = F.linear(flat, fn.float()) * inv
    a, b, c = mix.split((4, 4, 16), 1)
    pre = (a * scale[0].float() + base[:4].float()).sigmoid() + eps
    post = 2 * (b * scale[1].float() + base[4:8].float()).sigmoid()
    comb = (c * scale[2].float() + base[8:].float()).view(-1, 4, 4)
    comb = comb.softmax(-1) + eps
    for i in range(20):
        if i:
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    y = (v * pre.unsqueeze(2)).sum(1).to(BF)
    return rms(y, norm), post.unsqueeze(2), comb


def route(x, gate, bias):
    scores = F.linear(x.float(), gate.float()).sigmoid()
    # Stable order makes the lower expert id win an exact tie.
    ranking = scores + bias.float()
    ids = ranking.argsort(descending=True, stable=True)[:, :8].contiguous()
    values = scores.gather(1, ids)
    return ids, 2.5 * (values / values.sum(1, keepdim=True)), ranking


def causal_conv(x, prev, weight):
    window = torch.cat((prev, x))
    v = window.unfold(0, 4, 1).float()
    out = F.silu((v * weight.float()).sum(-1)).to(BF)
    return out, window[-3:].clone()


def recurrent(qkv, decay, beta, state):
    q, k, v = qkv.float().unbind(1)
    q = F.normalize(q, dim=-1) * (128 ** -0.5)
    k = F.normalize(k, dim=-1)
    out = torch.empty_like(v, dtype=BF)
    # VK layout. Do not mutate the committed prefix before the block succeeds.
    state = state.clone()
    for t in range(q.shape[0]):
        state.mul_(decay[t, :, None, :])
        pred = torch.bmm(state, k[t, :, :, None]).squeeze(2)
        correction = beta[t, :, None] * (v[t] - pred)
        state.add_(correction[:, :, None] * k[t, :, None, :])
        out[t] = torch.bmm(state, q[t, :, :, None]).squeeze(2)
    return out, state


def compress(k, gate, tail, ape):
    keys, gates = torch.cat((tail, torch.stack((k, gate), 1)), 0).unbind(1)
    cut = len(keys) // 4 * 4
    weights = (gates[:cut].view(-1, 4, 128) + ape.float()).softmax(1)
    pools = (keys[:cut].view(-1, 4, 128) * weights).sum(1).to(BF)
    return pools, torch.stack((keys[cut:], gates[cut:]), 1)


def select(query, weights, pools, history):
    """Select whole visible pools plus all remaining causal positions.

    Pool ids are emitted chronologically, also for ties at the cutoff.
    Scores reduce the 32 heads before the key dot as in the GLM indexer.
    """
    result = torch.full((len(query), min(2051, history + len(query))), -1,
                        dtype=torch.int32, device=query.device)
    offsets = torch.arange(4, device=query.device)
    combined = (query.float() * weights.float().unsqueeze(-1)).sum(1)
    for t in range(len(query)):
        a = history + t + 1
        groups = a // 4
        if groups <= 512:
            result[t, :a] = torch.arange(a, device=query.device)
            continue
        scores = pools[:groups].float() @ combined[t]
        ids = scores.argsort(descending=True, stable=True)[:512].sort().values
        result[t, :2048] = (4 * ids[:, None] + offsets).flatten()
        result[t, 2048:2048+a%4] = groups * 4 + offsets[:a%4]
    return result


def attend(q, kv, selected):
    out = torch.empty_like(q)
    for t, indices in enumerate(selected):
        keys = kv[indices[indices >= 0].long()].float()
        logits = (q[t].float() @ keys.T) * (256 ** -0.5)
        out[t] = logits.softmax(1) @ keys
    return out


def state_key(r, layer):
    return f"{r.request_id}.{r.generation}.{layer}."


def unpack_rows(batch):
    idx = torch.tensor(batch.row_map)
    return idx, idx.argsort()


@dataclass
class Trace:
    # The optional callback can stream full tensors or diagnose one layer.
    observe: object = None
    routes: dict = field(default_factory=dict)
    old: dict = field(default_factory=dict)

    def record(self, layer, field, x):
        if self.observe:
            self.observe(layer, field, x)

    def budget(self, batch, stage=None):
        req = [(r.history, r.length) for r in batch.requests]
        return reference_budget(req, batch.y, self.routes, self.old, stage=stage)


class Layer:
    def __init__(self, layer, weights, trace):
        self.index = layer
        self.weights = weights
        self.prefix = BASE + f"layers.{layer}."
        self.trace = trace

    def w(self, name):
        return self.weights[self.prefix + name]

    def see(self, name, x):
        self.trace.record(self.index, name, x)
        return x

    def pre(self, x, kind):
        prefix = kind + "_hc."
        norm = "input_layernorm" if kind == "attn" else "post_attention_layernorm"
        y, post, comb = pre_mix(x, self.w(prefix+"fn"), self.w(prefix+"scale"),
                                self.w(prefix+"base"), self.w(norm+".weight"))
        self.see(kind+".pre", y)
        self.see(kind+".post", post)
        self.see(kind+".comb", comb)
        return y, post, comb

    def quantized(self, name, x, *, row_parallel=False):
        w, scale = self.w(name+".weight"), self.w(name+".weight_scale").reshape(1, -1)
        parts = 4 if row_parallel else 1
        y = None
        for rank, (a, b) in enumerate(zip(x.chunk(parts, 1), w.chunk(parts, 1))):
            integers, token_scale = dynamic(a)
            self.see(f"{name}.{rank}.int8", integers)
            self.see(f"{name}.{rank}.scale", token_scale)
            acc = torch._int_mm(integers.contiguous(), b.contiguous().T)
            z = (acc.float() * scale * token_scale).to(BF)
            y = z.float() if y is None else y + z.float()
        return y.to(BF)

    def mlp(self, name, x, tp):
        gate = self.quantized(name+".gate_proj", x).float().clamp_max(10.)
        up = self.quantized(name+".up_proj", x).float().clamp(-10., 10.)
        z = (F.silu(gate) * up).to(BF)
        return self.quantized(name+".down_proj", z, row_parallel=tp)

    def ffn(self, x):
        if self.index < 3:
            return self.mlp("mlp", x, True)
        ids, probs, scores = route(x, self.w("mlp.gate.weight"), self.w("mlp.gate.e_score_correction_bias"))
        self.see("gate.scores", scores)
        self.see("gate.probs", probs)
        self.trace.routes[self.index] = self.see("gate.ids", ids)
        y = self.mlp("mlp.shared_experts", x, True).float()
        # Each expert reads its whole down-projection input. Combine in rank/id order.
        for e in ids.unique(sorted=True).tolist():
            rows, slot = torch.where(ids == e)
            expert = self.mlp(f"mlp.experts.{e}", x[rows], False)
            y[rows] += expert.float() * probs[rows, slot, None]
        return y.to(BF)

    def kda(self, x, batch, state, updates):
        def w(name):
            return self.w("self_attn." + name)

        def linear(name, v=x):
            return project(v, w(name+"_proj.weight"))

        qkv = torch.stack([linear(c) for c in "qkv"], 1).view(-1, 3, 64, 128)
        conv = torch.stack([w(c+"_conv1d.weight") for c in "qkv"]).view(3, 64, 128, 4)
        raw = linear("forget_gate.f_b", linear("forget_gate.f_a")).float().view(-1, 64, 128)
        f = raw + w("forget_gate.dt_bias").float().view(64, 128)
        a = w("forget_gate.A_log").float().exp().view(64, 1)
        decay = self.see("decay", (-5. * (a * f).sigmoid()).exp())
        beta = self.see("beta", linear("b").float().sigmoid())
        gate = linear("g_b", linear("g_a")).view(-1, 64, 128)
        start = 0
        outputs = []
        for r in batch.requests:
            p = state_key(r, self.index)
            if r.history:
                prev, vk = state[p+"conv"], state[p+"vk"]
            else:
                prev = qkv.new_zeros(3, 3, 64, 128)
                vk = x.new_zeros(64, 128, 128, dtype=torch.float32)
            rows = slice(start, start+r.length)
            v, updates[p+"conv"] = causal_conv(qkv[rows], prev, conv)
            self.see(p+"qkv", v)
            out, updates[p+"vk"] = recurrent(v, decay[rows], beta[rows], vk)
            outputs.append(out)
            start += r.length
        y = rms(torch.cat(outputs), w("o_norm.weight"), gate)
        return self.tp_output(y.flatten(1), w("o_proj.weight"))

    @staticmethod
    def tp_output(x, w):
        parts = [project(a, b).float() for a, b in zip(x.chunk(4, 1), w.chunk(4, 1))]
        return sum(parts).to(BF)

    def dsa(self, x, batch, state, updates):
        def w(name):
            return self.w("self_attn." + name)
        def idx(name):
            return w("indexer." + name)

        qc = rms(self.quantized("self_attn.q_a_proj", x), w("q_a_layernorm.weight"))
        kv = rms(self.quantized("self_attn.kv_a_proj_with_mqa", x), w("kv_a_layernorm.weight"))
        q = self.quantized("self_attn.q_b_proj", qc).view(-1, 64, 256)
        wk, wv = w("kv_b_proj.weight").view(64, 2, 256, 512).unbind(1)
        qa = torch.bmm(q.transpose(0, 1).float(), wk.float()).transpose(0, 1).to(BF)
        ik = F.layer_norm(project(x, idx("wk.weight")).float(), (128,),
                          idx("k_norm.weight").float(), idx("k_norm.bias").float(), 1e-6)
        ig = project(x, idx("index_kpool_compress_gate")).float()
        iq = project(qc, idx("wq_b.weight")).view(-1, 32, 128)
        iw = project(x, idx("weights_proj.weight")) * (128 * 32) ** -0.5
        start = j = 0
        outputs = []
        for r in batch.requests:
            p = state_key(r, self.index)
            rows = slice(start, start+r.length)
            if r.history:
                old, pools, tail = state[p+"kv"], state[p+"pools"], state[p+"tail"]
                if (len(old), len(pools), len(tail)) != (r.history, r.history//4, r.history%4):
                    raise ValueError("DSA state length mismatch")
            else:
                old, pools, tail = kv[:0], x.new_empty(0, 128), ik.new_empty(0, 2, 128)
            new, updates[p+"tail"] = compress(ik[rows], ig[rows], tail, idx("index_kpool_compress_ape"))
            pools = updates[p+"pools"] = torch.cat((pools, new))
            keys = updates[p+"kv"] = torch.cat((old, kv[rows]))
            sel = self.see(p+"selected", select(iq[rows], iw[rows], pools, r.history))
            j += old_positions([(r.history, r.length)], sel)
            outputs.append(attend(qa[rows], keys, sel))
            start += r.length
        self.trace.old[self.index] = j
        y = torch.bmm(torch.cat(outputs).transpose(0, 1).float(), wv.transpose(1, 2).float())
        return self.quantized("self_attn.o_proj", y.transpose(0, 1).flatten(1).to(BF), row_parallel=True)

    def forward(self, x, batch, state, updates):
        residual = x if self.index == 0 else post_mix(x)
        self.see("attn.residual", residual)
        a, post, comb = self.pre(residual, "attn")
        attention = self.dsa if self.index % 4 == 3 else self.kda
        out = self.see("attn.output", attention(a, batch, state, updates))
        residual = self.see("ffn.residual", post_mix(Boundary(out, residual, post, comb)))
        a, post, comb = self.pre(residual, "ffn")
        return Boundary(self.see("ffn.output", self.ffn(a)), residual, post, comb)


def reordered(boundary, idx):
    return Boundary(*(getattr(boundary, n)[idx] for n in ("hidden", "residual", "post", "comb")))


@torch.inference_mode()
def run(weights, batch, inputs, state, trace, first=0, stop=24):
    """Return outputs and uncommitted updates. Pass only a single stage at once."""
    if not (0 <= first < stop <= 24 or 24 <= first < stop <= 45):
        raise ValueError("invalid layer interval")
    packed, logical = unpack_rows(batch)
    if first == 0:
        if inputs.shape != (batch.n,) or inputs.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected packed input ids")
        ids = inputs[logical]
        if ids.min() < 0 or ids.max() >= 154880:
            raise ValueError("invalid token")
        x = weights[BASE+"embed_tokens.weight"][ids.long()]
        trace.record(0, "embedding", x)
        x = x[:, None, :].expand(-1, 4, -1).contiguous()
    else:
        x = reordered(inputs, logical)
    updates = {}
    for i in range(first, stop):
        for r in batch.requests:
            p = state_key(r, i) + "position"
            if (p in state and state[p].item() != r.history) or (p not in state and r.history):
                raise ValueError(f"wrong prefix for {p}")
            updates[p] = torch.tensor([r.end], dtype=torch.int32)
        x = Layer(i, weights, trace).forward(x, batch, state, updates)
    if stop != 45:
        return reordered(x, packed), updates
    hidden = rms(post_mix(x).mean(1), weights[BASE+"norm.weight"])[packed]
    trace.record(44, "hidden", hidden)
    if batch.y:
        rows = hidden[list(batch.sample_rows)]
        logits = torch.cat([project(rows, w) for w in weights["lm_head.weight"].chunk(4)], 1).float()
        ids = logits.argmax(1).tolist()
    else:
        logits, ids = hidden.new_empty((0, 154880), dtype=torch.float32), []
    trace.record(44, "logits", logits)
    sampled = (r for r in batch.requests if r.sample)
    done = [r.request_id for r, token in zip(sampled, ids) if token in EOS]
    return (hidden, logits, Feedback.from_samples(batch, ids, done)), updates
