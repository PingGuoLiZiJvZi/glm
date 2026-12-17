"""Independent replay of device/moe.h. Captures only enter via the verifier."""
import torch

from .reference import BF, dynamic


def _group(ids, rank):
    """Assign compact rows by expert, then source row, without a prefix scan."""
    base = rank * 72
    flat = ids.flatten()
    local, = torch.where((flat >= base) & (flat < base + 72))
    order = local[flat[local].argsort(stable=True)]
    hits = torch.full_like(flat, -1)
    hits[order] = torch.arange(len(order), dtype=torch.int32)
    table = torch.zeros((1, 640), dtype=torch.int32)
    table[0, 608] = len(order)
    experts, counts = flat[order].unique_consecutive(return_counts=True)
    start = tiles = 0
    groups = []
    for expert, count in zip(experts.tolist(), counts.tolist()):
        stop = start + count
        groups.append((slice(start, stop), f"mlp.experts.{expert}."))
        for row in range(start, stop, 128):
            m = min(128, stop-row)
            tiles += 1
            table[0, tiles] = row | ((m-1) << 16) | ((expert-base) << 23)
        start = stop
    table[0, 0] = tiles
    return hits.view_as(ids), table, order // 8, groups


def moe(x, w, r, verify, *, linear, exp, div):
    """Return this rank's merged BF16 rows before TP4.

    linear takes BF16 input and router weight and returns raw FP32 logits.
    exp and div replay vector operations. Scalar divisions use CPU FP32.
    """
    if r not in range(4) or x.dtype != BF or x.ndim != 2 or x.shape[1] != 4096:
        raise ValueError("expected a TP4 rank and BF16 [N,4096]")

    def sigmoid(z):
        return div(torch.ones_like(z), 1 + exp(-z))

    logits = linear(x, w("mlp.gate.weight", r))
    if logits.dtype != torch.float32 or logits.shape != (len(x), 288):
        raise ValueError("router requires BF16 x BF16 -> FP32")
    verify("router", logits, r)
    p = sigmoid(logits)
    scores = p + w("mlp.gate.e_score_correction_bias", r)
    # The device compares with >, preserving the lower ID on exact ties.
    top = scores.argsort(dim=1, descending=True, stable=True)[:, :8]
    ids = top.int().contiguous()
    verify("ids", ids, r)
    chosen = p.gather(1, top)
    total = torch.zeros((len(x), 1))
    for j in range(8):
        total += chosen[:, j:j+1]
    prob = 2.5 * (chosen / total)
    verify("prob", prob, r)
    hits, table, rows, groups = _group(ids, r)
    verify("hits", hits, r)
    verify("table", table, r)

    def project(q, scale, spans, keys, width, label):
        acc = torch.empty((len(q), width), dtype=torch.int32)
        y = torch.empty_like(acc, dtype=BF)
        for sl, prefix in spans:
            names = [prefix + key + "_proj.weight" for key in keys]
            matrix = torch.cat([w(name, r) for name in names])
            channels = torch.cat([w(name + "_scale", r) for name in names])
            acc[sl] = torch._int_mm(q[sl], matrix.T)
            y[sl] = (acc[sl].float() * channels.T * scale[sl]).to(BF)
        verify(label, acc, r)
        return y

    def ffn(q, scale, spans, *, shared):
        width = 512 if shared else 2048
        prefix = "" if shared else "expert_"
        label = "gate_up" if shared else "expert_up"
        gu = project(q, scale, spans, ("gate", "up"), 2*width, label)
        gate, up = gu.float().chunk(2, 1)
        gate = gate.clamp_max(10.)
        if len(gate):
            gate = gate * sigmoid(gate)
        q, scale = dynamic((gate * up.clamp(-10., 10.)).to(BF))
        verify(prefix+"activation", q, r)
        verify(prefix+"down_scale", scale, r)
        return project(q, scale, spans, ("down",), 4096, prefix+"down")

    q, scale = dynamic(x)
    verify("quant", q, r)
    verify("scale", scale, r)
    shared = ffn(q, scale, [(slice(None), "mlp.shared_experts.")], shared=True)
    verify("shared", shared, r)
    expert_q, expert_scale = q[rows], scale[rows]
    verify("expert_q", expert_q, r)
    verify("expert_scale", expert_scale, r)
    expert = ffn(expert_q, expert_scale, groups, shared=False)

    # Combine in Top-8 slot order, not in the sort order of compacted rows.
    y = shared.float()
    for j in range(8):
        src, = torch.where(hits[:, j] >= 0)
        y[src] += expert[hits[src, j]].float() * prob[src, j:j+1]
    merged = y.to(BF)
    verify("merged", merged, r)
    return merged
