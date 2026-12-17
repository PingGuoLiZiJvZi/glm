"""Batch independent short-owner KDA vector operations in the PP1 oracle."""
import torch

from .check_kda import _replay


def packed(raw,beta,forget,gate,filters,alog,bias,gamma,windows,states,lengths,*,
           exp,sqrt,div,recur):
    """One convolution stream with three real predecessor rows per owner.

    Output of each inserted window is discarded. No synthetic row enters
    a recurrence, a router, a budget or a snapshot. The reduction trees
    are entirely within each 128-channel head.
    """
    if (min(lengths)<=0 or sum(lengths)!=len(raw) or len(lengths)<2 or
            len(windows)!=len(lengths) or len(states)!=len(lengths)):
        raise ValueError("invalid KDA owner partitions")
    spans=[]
    index=[]
    chunks=[]
    cursor=-3
    offset=0
    for win,block,n in zip(windows,raw.split(lengths),lengths,strict=True):
        chunks.extend((win,block))
        if offset:
            index.extend([offset]*3)
        index.extend(range(offset,offset+n))
        cursor+=3
        spans.append(slice(cursor,cursor+n))
        cursor+=n
        offset+=n
    taps=torch.cat(chunks)
    pick=torch.tensor(index)
    def advance(q,k,v,b,decay,initial):
        carried=[]
        output=torch.zeros_like(v,dtype=torch.bfloat16)
        for rows,prior in zip(spans,initial,strict=True):
            new,y=recur(q[rows],k[rows],v[rows],b[rows],decay[rows],prior)
            carried.append(new)
            output[rows]=y
        return carried,output
    _,updated,y=_replay(taps[3:],beta[pick],forget[pick],gate[pick],filters,alog,bias,gamma,
                        taps[:3],states,exp=exp,sqrt=sqrt,div=div,recur=advance)
    tails=[taps[s.stop:s.stop+3] for s in spans]
    return tails,updated,torch.cat([y[s] for s in spans]).bfloat16().flatten(1)
