"""Offline V220 L0B panel layout shared by all M buckets in device/cube.h."""
import torch


def pack(weight):
    """Pack a [N,K] BF16 or signed INT8 projection, without padding.

    Within each panel the storage order is [K/C0, width, C0]. Wider panels
    precede narrower ones, with at most one 16-column group difference.
    """
    if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.int8):
        raise ValueError("expected [N,K] BF16 or INT8")
    n, k = weight.shape
    if not n or not k or n % 16 or k % 128:
        raise ValueError("N must be 16-aligned and K 128-aligned")
    c0 = 32 // weight.element_size()
    panels = min(n // 16, 20 * ((n + 2559) // 2560))
    groups, wider = divmod(n // 16, panels)
    out = weight.new_empty(n * k)
    first = 0
    for count, width in ((wider, (groups + 1) * 16), (panels - wider, groups * 16)):
        if not count:
            continue
        end = first + count * width
        src = weight[first:end].reshape(count, width, k // c0, c0)
        out[first*k:end*k].view(count, k // c0, width, c0).copy_(src.transpose(1, 2))
        first = end
    return out


def pack_kv(weight, value=False):
    """Pack one rank's BF16 KV-B slice for a 16-head DSA projection.

    The key path computes Q @ Wk, the value path computes attention @ Wv.T.
    L0B panels store [N,K] with K broken into 32-byte chunks.
    """
    if weight.dtype != torch.bfloat16 or weight.shape != (8192, 512):
        raise ValueError("expected a [8192,512] BF16 KV-B slice")
    wk, wv = weight.reshape(16, 2, 256, 512).unbind(1)
    w = wv if value else wk.transpose(1, 2)
    _, n, k = w.shape
    panels = w.reshape(16, n // 128, 128, k // 16, 16)
    return panels.transpose(2, 3).contiguous().flatten()


def pack_hc(fn):
    if fn.shape!=(24,16384) or fn.dtype!=torch.bfloat16:
        raise ValueError("mHC requires the original BF16 coefficients")
    weight=torch.zeros(16,32,1024,dtype=fn.dtype)
    weight[:,:24]=fn.view(24,16,1024).transpose(0,1)
    return weight.view(16,32,64,16).transpose(1,2).contiguous()


def emit_hc(p, index, out, packed, partial, threshold):
    """Replace the single mHC descriptor with post, projection and pre."""
    label=p.labels[index]
    op=p.ops[index]
    if op[0]!=11 or index!=len(p.ops)-1:
        raise ValueError("expected a final mHC command")
    op[0]=28
    op[30]=threshold
    p.labels[index]=label+".post"
    p.add(label+".partial",2,out[1],packed,partial,1024,32,512,16384,0,16)
    p.ops[-1][30]=threshold
    tail=op.copy()
    tail[0]=29
    tail[14]=partial
    p.ops.append(tail)
    p.labels.append(label+".pre")
