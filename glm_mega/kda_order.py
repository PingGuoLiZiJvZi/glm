"""Independent FP32 reference for the 16-token KDA recurrence.

Q and K are normalized, and Q includes 1/sqrt(128).  Each call processes
one request on one TP rank.  The caller must choose the mode for the whole
batch before slicing out the requests.
"""
import torch
import torch.nn.functional as F

from .check_kda import _reduce
from .recurrent import recurrent as serial


HEADS, T, D = 16, 16, 128
WINDOW = 1024


def _blocked(rows):
    return rows >= 128 and rows % T == 0


def eligible(batch):
    if len(batch.requests) == 1:
        return not batch.requests[0].decode and (_blocked(batch.n) or batch.n >= 4096)
    from .causal import mixed_eligible, SIZES, LONG
    from .decoded import leading
    if mixed_eligible(batch, SIZES+LONG) and _blocked(batch.n-32):
        return True
    n = leading(batch)
    return n > 0 and len(batch.requests) == n+1 and batch.n-n >= 4096


def order_name(batch):
    if not eligible(batch):
        return "serial"
    return "chunk16+tail" if batch.requests[-1].length % T else "chunk16"


def short_continuation(batch):
    """Extra receiver path below the original long-prompt cutoff."""
    return (len(batch.requests)==1 and not batch.requests[0].decode
            and batch.requests[0].history>0 and 96<=batch.n<4096
            and not _blocked(batch.n))


def sender_order(batch):
    """Arithmetic modes of the PP0 handoff, independently of the receiver."""
    from .causal import mixed_eligible, SIZES, LONG
    leading = 32 if mixed_eligible(batch, SIZES+LONG) else 0
    chunked = (len(batch.requests) == 1 or leading) and _blocked(batch.n-leading)
    return dict(kda_order="chunk16" if chunked else "serial",
                mhc_order="split" if batch.n >= 128 else "vector",
                leading_decode=leading, aligned_prompt=0)


def _factors(q, k, v, beta, decay):
    """Forward substitution over independent (time block, head) pairs.

    R[j] is key j multiplied by the per-column decays from j+1 to i.
    Only live rows participate. No inverse decay or upper-triangular
    terms are formed, including for a zero key or gate.
    """
    blocks = len(q)//T

    def heads(x):
        return x.reshape(blocks,T,HEADS,-1).transpose(1,2).reshape(blocks*HEADS,T,-1)

    q,k,v,beta,decay = map(heads, (q,k,v,beta,decay))
    p = q.new_ones((len(q),D))
    r, c = torch.empty_like(q), torch.empty_like(q)
    a = q.new_zeros((len(q),T,T))
    uw = q.new_empty((len(q),T,2*D))
    for i in range(T):
        p.mul_(decay[:,i])
        r[:,:i].mul_(decay[:,i:i+1])
        r[:,i] = k[:,i]
        a[:,i,:i+1] = _reduce(r[:,:i+1] * q[:,i:i+1])
        c[:,i] = p*q[:,i]
        rhs = torch.cat((v[:,i], p*k[:,i]), dim=-1)
        if i:
            lower = _reduce(r[:,:i] * k[:,i:i+1])
            val = uw[:,:i] * lower[:,:,None]
            # An odd count retains its middle row in the lower half.
            while val.size(1) > 1:
                n = val.size(1)
                half = (n+1)//2
                val[:,:n-half].add_(val[:,half:])
                val = val[:,:half]
            rhs.sub_(val[:,0])
        uw[:,i] = rhs*beta[:,i]
    # Transfer 8,576 FP32 elements per pair, leaving diagonal expansion,
    # identities and the two zero-padded dimensions on the target device.
    return torch.cat((p, uw.flatten(1), r.flatten(1), c.flatten(1), a.flatten(1)), 1)


def _panels(factors, eye):
    count = len(factors)
    p,uw,r,c,a = factors.split((D, 2*T*D, T*D, T*D, T*T), dim=1)
    u,w = uw.reshape(count,T,2*D).chunk(2,dim=2)
    e = r.reshape(count,T,D).transpose(1,2)
    diag = p.unsqueeze(-1)*eye
    ident = eye[:T,:T].expand(count,T,T)
    # Each multiplication covers the full K=144 on a 128 x 128 output
    # panel, avoiding small-GEMM selection and split-K rounding changes.
    rz = F.pad(torch.cat((-w, ident),2), (0,0,0,D-T))
    rs = torch.cat((diag,e),2)
    ly = F.pad(torch.cat((c.reshape(count,T,D),a.reshape(count,T,T)),2), (0,0,0,D-T))
    return tuple(x.contiguous().unflatten(0,(-1,HEADS))
                 for x in (u.transpose(1,2), rz, rs, ly))


def _run(q,k,v,beta,decay,initial, *, native=True, capture=None):
    """Only isolated diagnostics use the CPU GEMM or capture intermediate panels."""
    data = q,k,v,beta,decay,initial
    if any(x.dtype != torch.float32 or x.device.type != "cpu" for x in data):
        raise ValueError("KDA reference requires CPU FP32 inputs")
    rows = len(q)
    if (not 1 <= rows <= 8192 or rows%T or initial.shape != (HEADS,D,D)
            or beta.shape != (rows,HEADS)
            or any(x.shape != (rows,HEADS,D) for x in (q,k,v,decay))):
        raise ValueError("expected complete KDA blocks of 16 tokens, 16 heads, 128 channels")
    if native:
        torch.npu.matmul.allow_hf32 = False
    state = initial.contiguous().npu() if native else initial
    eye = torch.eye(D,device=state.device,dtype=torch.float32)
    result = []
    for start in range(0,rows,WINDOW):
        factors = _factors(*(x[start:start+WINDOW] for x in data[:-1]))
        ut, rz, rs, ly = _panels(factors.npu() if native else factors, eye)
        if capture is not None:
            capture("factors",start,factors)
        for i in range(len(ut)):
            # S is [head,V,K]. Resolve Z first, then update S and compute
            # the output from that same pre-update S and the new correction.
            su = torch.cat((state,ut[i]),2)
            zt = torch.bmm(su,rz[i].transpose(1,2))[:,:,:T].contiguous()
            sz = torch.cat((state,zt),2)
            state = torch.bmm(sz,rs[i].transpose(1,2))
            y = torch.bmm(ly[i],sz.transpose(1,2))[:,:T].contiguous()
            result.append(y)
            if capture is not None:
                capture("zt",start+i*T,zt)
                capture("state",start+i*T,state)
    out = torch.stack(result).transpose(1,2).reshape(rows,HEADS,D).cpu()
    if capture is not None:
        capture("y",0,out)
    return state.cpu(), out.bfloat16()


def continued(q,k,v,beta,decay,initial):
    """Consume whole 16-row blocks, then advance only the real tail."""
    stop = len(q)//T*T
    xs = q,k,v,beta,decay
    state, prefix = _run(*(x[:stop] for x in xs), initial)
    if stop==len(q):
        return state,prefix
    state, suffix = serial(*(x[stop:] for x in xs), state)
    return state, torch.cat((prefix, suffix))


def recurrent(q,k,v,beta,decay,initial):
    """Return the FP32 end state and BF16 output before RMS and gating."""
    if len(q) >= 4096 and len(q) % T:
        return continued(q,k,v,beta,decay,initial)
    if not _blocked(len(q)):
        return serial(q,k,v,beta,decay,initial)
    return _run(q,k,v,beta,decay,initial)
