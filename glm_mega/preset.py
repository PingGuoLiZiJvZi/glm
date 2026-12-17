"""Direct, reproducible state fixtures for L4 and the last G5/L1 positions."""
from pathlib import Path
from hashlib import sha256
from dataclasses import replace
import json
import torch
from safetensors import safe_open
from .inputs import load,sequences
from .protocol import Batch,Request,CONTEXT
from .reference import state_key
from .snapshot import fingerprint,describe,write

def restore(path,step,batch,config,*,first=0,depth=24,only_pools=False):
    path=Path(path)
    plan=json.loads((path/'preset.json').read_text())
    prompts,allrows=load(path.parent/'inputs.json')
    rows=allrows[path.name]
    logs=list(sequences(prompts,rows))
    state,hist={},{}
    records={'preset':plan}
    for j,r in enumerate(batch.requests):
        key=r.request_id,r.generation
        hist[key]=torch.tensor(logs[j][:r.history],dtype=torch.int32)
        src=plan['files'][j]
        carried=path.name=='L1' and r.decode
        if carried:
            src='127.safetensors'
        with safe_open(path/src,framework='pt') as f:
            raw=f.metadata()['record']
            meta=json.loads(raw)
            if meta['config']!=config:raise ValueError('preset configuration')
            digest=sha256(raw.encode()).hexdigest()
            if carried:
                records['127']=digest
                a,=meta['batch']['requests']
                if a['history']+a['length']!=r.history or not torch.equal(f.get_tensor('input'),hist[key][a['history']:]):
                    raise ValueError('G5 handoff')
            elif digest!=plan['headers'][j]:
                raise ValueError('preset source changed')
            for i in range(first,depth):
                k=state_key(r,i)
                if only_pools and i%4!=3:continue
                state[k+'position']=torch.tensor([r.history],dtype=torch.int32)
                length=f.get_tensor('state.'+k+'position').item()
                if carried and length!=r.history:raise ValueError('G5 state position')
                for field in (('pools','tail') if only_pools else ('kv','pools','tail') if i%4==3 else ('vk','conv')):
                    name='state.'+k+field
                    v=f.get_tensor(name)
                    if field in ('kv','pools') and length<r.history:
                        if length%4 or r.history%4:raise ValueError('preset tile alignment')
                        n=r.history if field=='kv' else r.history//4
                        dest=torch.empty(n,v.size(1),dtype=v.dtype)
                        for a in range(0,n,len(v)):
                            part=v[:min(n-a,len(v))]
                            dest[a:a+len(part)].copy_(part.roll(a//len(v),dims=1) if a else part)
                        v=dest
                    state[k+field]=v
    return state,hist,records

def generate(root,name):
    from . import oracle
    from .weights import Weights
    from .int_mm import DotProduct
    from .score_audit import capture
    from .pool_cache import cached_selection
    torch.manual_seed(5300)
    w=Weights()
    config=oracle.version(w,root/'inputs.json')
    config.update(integer_backend='sdot',integer_library=sha256(Path('build/libglm_int_mm.so').read_bytes()).hexdigest())
    path=root/name
    path.mkdir(exist_ok=True)
    files=[];headers=[]
    for j,i in enumerate([31] if name=='L1' else [0,1,2,12]):
        src=root.parent/name/f'{i}.safetensors'
        file=path/f'seed-{j}.safetensors'
        if not file.exists():file.hardlink_to(src)
        with safe_open(file,framework='pt') as f:headers.append(sha256(f.metadata()['record'].encode()).hexdigest())
        files.append(file.name)
    plan=dict(kind='preset-roll-v1',files=files,headers=headers)
    (path/'preset.json').write_text(json.dumps(plan))
    prompts,rows=load(root/'inputs.json')
    chunks=list(oracle.prefill_chunks(prompts,rows[name]))
    step=len(chunks)-1
    req,ids=chunks[-1]
    jobs=[(Batch(step,req),ids)]
    if name=='L1':
        stream,=sequences(prompts,rows[name])
        start=CONTEXT-8
        r=replace(req[0],history=start,length=6,decode=False,last=False,offset=start)
        jobs.insert(0,(Batch(step-1,(r,)),stream[start:r.end]))
    state,_,_=restore(path,jobs[0][0].batch_id,jobs[0][0],config,depth=45)
    for b,ids in jobs:
        file=path/f'{b.batch_id}.safetensors'
        print('preset',name,b.batch_id,b.n,b.requests,flush=True)
        with DotProduct() as backend,cached_selection():
            fb,data,events=oracle.step(w,b,torch.tensor(ids,dtype=torch.int32),state,file,config,layers=range(24))
        with safe_open(file,framework='pt') as f:
            ident=sha256(f.metadata()['record'].encode()).hexdigest()
        keys=[k for k in events if int(k.split('.')[0])<24]
        scores={k:data['trace.'+k] for k in keys if capture(int(k.split('.')[0]),k.split('.',1)[1])}
        write(path/f'score-cpu-{b.batch_id}.safetensors',b,scores,canonical=ident,hashes=len(keys),sdot=backend.calls)
        del data
if __name__=='__main__':
    import sys
    generate(Path('/runs/retained82'),sys.argv[1])
