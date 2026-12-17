"""Stream a fresh prompt with sparse selection in chronological key order."""
import torch
import torch.nn.functional as F

from .check_mhc import _whole64
from .snapshot import finite


def _mask(first, selected):
    """Validate complete pools, the exact causal tail and all padding."""
    count = len(selected)
    end = torch.arange(first+1, first+count+1, dtype=torch.int32)[:, None]
    pools = selected[:, :2048].unflatten(1, (512, 4))
    starts = pools[:, :, 0]
    full = (end//4).clamp_max(512)
    live = torch.arange(512) < full
    bad = live & ((starts < 0) | (starts >= end//4*4) | (starts%4 != 0))
    bad |= live & (pools != starts[:, :, None]+torch.arange(4, dtype=torch.int32)).any(2)
    bad[:, 1:] |= live[:, 1:] & (starts[:, 1:] <= starts[:, :-1])
    # Before the first pruning, strict order of all complete pools also
    # proves the selected prefix is exactly 0..4*floor(end/4)-1.
    delta = torch.arange(2056, dtype=torch.int32)-full*4
    suffix = torch.where(delta < end%4, end//4*4+delta, -1)
    invalid = bad.any(1) | ((delta >= 0) & (selected != suffix)).any(1)
    if invalid.any():
        row = first+int(invalid.nonzero()[0, 0])
        raise ValueError(f"invalid masked selection at query {row}")
    # Padding -1 writes only the discarded sentinel column.
    mask = torch.zeros(count, first+count+1, dtype=torch.bool)
    mask.scatter_(1, (selected+1).long(), True)
    return mask[:, 1:]


def _probabilities(raw, mask, exp, div):
    """Consume FP32 QK. Preserve holes when assigning the 64-lane trees."""
    width = raw.size(1)
    raw.view(len(mask), 16, width).masked_fill_(~mask[:, None], -torch.inf)
    raw.mul_(1./16.)
    e = exp(raw.sub_(raw.amax(1, keepdim=True)))
    lanes = F.pad(e, (0, -width%64)) if width%64 else e
    sums = _whole64(lanes.unflatten(1, (-1, 64)))
    halves = _whole64(F.pad(sums, (0, 128-sums.size(1))).unflatten(1, (2, 64)))
    total = halves[:, :1]+halves[:, 1:]
    return div(e, total.expand_as(e))


def _pv(prob, vt, first):
    # Beyond 2048 a small native GEMM changes the reduction order. Use
    # the leading 128 rows of a 640 x 512 output, which keep a complete
    # K reduction. Only the independent replay has extra rows.
    y = torch.empty(len(prob), 512, dtype=torch.float32)
    if first >= 2048:
        v = vt[:, :prob.size(1)].contiguous().npu()
        for i, chunk in enumerate(prob.split(128)):
            k = first+(i//2+1)*16
            a = chunk[:, :k].contiguous().npu().repeat(5, 1)
            if not i%2:
                b = v[:, :k].contiguous()
            y[i*128:(i+1)*128] = torch.mm(a, b.T)[:128].cpu()
        finite("masked PV", y)
        return y.view(-1, 16, 512).bfloat16()
    for i, chunk in enumerate(prob.split(128)):
        group = first//8+i
        k = (group//2+1)*16
        a = chunk[:, :k].contiguous().npu()
        if i == 0 or group%2 == 0:
            panels = [panel[:, :k].contiguous().npu() for panel in vt.split(128)]
        for j, b in enumerate(panels):
            y[i*128:(i+1)*128, j*128:(j+1)*128] = torch.mm(a, b.T).cpu()
    finite("masked PV", y)
    return y.view(-1, 16, 512).bfloat16()


def native(q, kv, selected, exp, *, details=False):
    """Independent BF16 QK, masked FP32 probabilities and full-prefix FP32 PV."""
    from .ordered import router_linear, div
    n = len(q)
    supported = n in (2176, 4064) or (4096 <= n <= 8192 and n % 32 == 0)
    if (not supported or (details and n != 2176)
            or q.shape != (n, 16, 512) or kv.shape != (n, 512)
            or selected.shape != (n, 2056) or selected.dtype != torch.int32
            or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16
            or any(t.device.type != "cpu" for t in (q, kv, selected))):
        raise ValueError("expected one supported fresh prompt and int32 selections")
    if hasattr(torch.npu, "matmul"):
        torch.npu.matmul.allow_hf32 = False
    vt = kv.T.float().contiguous()
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if details:
        dots = torch.zeros(n*16, n, dtype=torch.float32)
        probs = torch.zeros_like(dots)
    for first in range(0, n, 512):
        stop = min(first+512, n)
        mask = _mask(first, selected[first:stop])
        raw = router_linear(q[first:stop].reshape(-1, 512), kv[:stop])
        if details:
            dots[first*16:stop*16, :stop] = raw
        prob = _probabilities(raw, mask, exp, div)
        del raw
        if details:
            probs[first*16:stop*16, :stop] = prob
        out[first:stop] = _pv(prob, vt, first)
        del prob
    return dict(raw=dots, prob=probs, vt=vt, out=out) if details else out


def ragged(q, kv, selected, exp, tail):
    """Process the short suffix with absolute key indices in the original KV."""
    bulk = len(q)//32*32
    if len(kv) != len(q) or bulk < 4096 or len(selected) != len(q):
        raise ValueError("expected one fresh long prompt")
    out = native(q[:bulk], kv[:bulk], selected[:bulk], exp)
    if bulk == len(q):
        return out
    return torch.cat((out, tail(q[bulk:], kv, selected[bulk:], exp)))
