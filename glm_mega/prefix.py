"""Recover an independent CPU prefix, preserving both history and token identity."""
from pathlib import Path

import torch

from .reference import state_key
from .snapshot import read, fingerprint


def restore(directory,step,batch,config,*,reader=None,history_reader=None,layers=range(24)):
    """Read a contiguous chain of saved prompt blocks per decode owner."""
    if (Path(directory)/"preset.json").is_file():
        from .preset import restore as preset
        return preset(directory,step,batch,config,first=layers.start,depth=layers.stop)
    if reader is None:
        reader=read
        if history_reader is None and Path(directory).name=="L1":
            from .long_prefix import _history
            history_reader=_history
    need={(r.request_id,r.generation):r for r in batch.requests if r.history}
    state,history,records={},{},{}
    if not need:
        return state,history,records
    cursor={key:r.history for key,r in need.items()}
    history={k:torch.empty(r.history,dtype=torch.int32) for k,r in need.items()}
    for i in range(step-1,-1,-1):
        # A full hash check is mandatory for every tensor supplying state.
        # Once all live owners have state, only earlier token logs are used.
        older = history_reader and all(pos < need[k].history for k,pos in cursor.items())
        before,data,meta=(history_reader if older else reader)(Path(directory)/f"{i}.safetensors")
        if i!=before.batch_id or config!=meta["config"]:
            raise ValueError("prefix runtime mismatch")
        offset=0
        ids=data["input"][torch.tensor(before.row_map).argsort()]
        for old in before.requests:
            key=old.request_id,old.generation
            segment=ids[offset:offset+old.length]
            offset+=old.length
            if key not in cursor:
                continue
            if cursor[key]!=old.end:
                raise ValueError("prefix position discontinuity")
            if cursor[key]==need[key].history:
                for layer in layers:
                    base=state_key(old,layer)
                    fields=("position","kv","pools","tail") if layer%4==3 else ("position","vk","conv")
                    for field in fields:
                        state[base+field]=data["state."+base+field]
                    if state[base+"position"].item()!=old.end:
                        raise ValueError("wrong initial state")
            history[key][old.history:old.end]=segment
            cursor[key]=old.history
            if not old.history:
                del cursor[key]
            records.setdefault(str(i),[]).append([old.request_id,old.generation,old.history,
                                                   old.length,fingerprint(segment)])
        if not cursor:
            return state,history,records
    raise ValueError(f"missing prefix blocks {cursor}")


def seed(program,batch,state,history,ids,max_tokens,prefill_tokens=None,*,prompt_lengths=None,bank=None,reuse_history=False):
    """Seed decode owners, then offer whole prompt streams for new owners.

    Existing M cases require a full 8193-token input. Supplementary cases
    supply their individual frozen lengths and per-owner generation limits.
    """
    from collections.abc import Mapping
    from .protocol import CONTEXT
    from .budget import V

    s=program.session
    if s.users or s.acknowledged!=s.seq or s.dev.get(s.counter,4,torch.int32).any():
        raise RuntimeError("snapshot restore requires an empty session")
    if batch.row_map!=tuple(range(batch.n)) or ids.shape!=(batch.n,):
        raise ValueError("expected one input token per request-ordered row")
    n=sum(r.decode for r in batch.requests)
    decoded,fresh=batch.requests[:n],batch.requests[n:]
    resume = not n and len(fresh)==1 and fresh[0].history>0
    if (not n and not resume) or not all(r.decode for r in decoded):
        raise ValueError("expected decode requests before all new prompts")
    def key_of(r):
        return r.request_id,r.generation
    keys={key_of(r) for r in fresh}
    lengths=prompt_lengths if prompt_lengths is not None else dict.fromkeys(keys,8193)
    if keys!=set(prefill_tokens or {}) or keys!=set(lengths):
        raise ValueError("missing or mismatched prompt owner")
    owners={key_of(r) for r in batch.requests}
    limits=max_tokens if isinstance(max_tokens,Mapping) else dict.fromkeys(owners,max_tokens)
    if set(limits)!=owners or any(not 0<k<=CONTEXT for k in limits.values()):
        raise ValueError("missing or invalid generation limit")
    streams={}
    cursor=n
    for r in fresh:
        key=key_of(r)
        prompt=torch.as_tensor(prefill_tokens[key])
        if (r.decode or (r.history and not resume) or r.offset!=r.history
                or not r.end<=lengths[key]<=CONTEXT
                or r.last!=(r.end==lengths[key]) or prompt.shape!=(lengths[key],)
                or prompt.dtype not in (torch.int32,torch.int64) or prompt.min()<0 or prompt.max()>=V):
            raise ValueError("expected the complete frozen prompt and matching last bit")
        if not torch.equal(prompt[r.history:r.end],ids[cursor:cursor+r.length]):
            raise ValueError("prompt does not match the frozen input rows")
        if resume and (key not in history or not torch.equal(prompt[:r.history],history[key])):
            raise ValueError("continuation does not match the frozen token log")
        streams[key]=prompt
        cursor+=r.length
    d=program.dev
    counter=torch.zeros(256,dtype=torch.int32)
    table=torch.full((s.slots,8192),-1,dtype=torch.int32)
    total=sum((r.end+127)//128 for r in batch.requests)
    if total>s.page_limit or len(batch.requests)>s.slots:
        raise ValueError("replay exceeds reserved capacity")
    seeded = fresh if resume else decoded
    for r in seeded:
        key=r.request_id,r.generation
        if key not in history or history[key].shape!=(r.history,):
            raise ValueError("bad token log")
    if reuse_history and (bank is not None or len(decoded)!=1 or fresh or decoded[0].history!=CONTEXT-2):
        raise ValueError("only an immediately repeated terminal decode may retain verified pages")
    if bank is not None:
        bank.restore(state,seeded)
    for slot,r in enumerate(seeded):
        key=r.request_id,r.generation
        values=streams[key] if resume else torch.cat((history[key],ids[slot:slot+1]))
        index=s.offer(r.request_id,values,r.generation,limits[key])
        ptr=s.owners+index*128
        owner=d.get(ptr,32,torch.int32)
        owner[:4]=torch.tensor([1,slot,r.history,len(values) if resume else r.history])
        d.put(owner,ptr)
        pages=(r.history+127)//128
        first=int(counter[0])
        table[slot,:pages]=torch.arange(first,first+pages,dtype=torch.int32)
        counter[0]+=pages
        counter[1]+=1
        counter[32+slot]=1
        if bank is not None:
            continue
        for layer in getattr(program,"layers_range",range(24)):
            base=state_key(r,layer)
            if int(state[base+"position"])!=r.history:
                raise ValueError("bad committed state")
            if layer%4==3:
                kv,pools,tails=program.pages_by_layer[layer]
                for field,dst,shape,dtype in (
                    ("kv",kv+first*128*1024,(r.history,512),torch.bfloat16),
                    ("pools",pools+first*32*256,(r.history//4,128),torch.bfloat16),
                    ("tail",tails+slot*3072,(r.history%4,2,128),torch.float32)):
                    data=state[base+field]
                    if data.shape!=shape or data.dtype!=dtype:
                        raise ValueError(f"bad {base}{field}")
                    # Only the append-only portion already checked on this card
                    # can survive a repeated terminal decode. The tail mutates.
                    if data.numel() and (not reuse_history or field=="tail"):
                        d.put(data,dst)
            else:
                for field,axis in (("conv",2),("vk",0)):
                    addr,shape,dtype=program.state[f"{layer}.{field}"]
                    value=state[base+field].chunk(4,axis)[program.r]
                    if value.shape!=shape[1:] or value.dtype!=dtype:
                        raise ValueError(f"bad {base}{field}")
                    d.put(value,addr+slot*value.nbytes)
    for r in (() if resume else fresh):
        # Admission and page reservation for each new owner stay on device.
        key=key_of(r)
        s.offer(r.request_id,streams[key],r.generation,limits[key])
    d.put(table,s.pages)
    d.put(counter,s.counter)
