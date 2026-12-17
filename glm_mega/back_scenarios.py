"""Freeze PP1 cases with distinct starting states in one weight mapping."""
import argparse
import ctypes
from pathlib import Path

import torch

from .back_prompts import NativeRanks
from .back_reference import LAYERS, check_binding, commit_state, handoff, reference
from .device import mapping
from .replay_inputs import case_steps
from .snapshot import compare, read
from .weights import Weights


def pending(root,case):
    if case=="G6":
        from .g6_inputs import STEPS
        return any(not (root/f"G6-{pages}"/f"back-{step}.safetensors").is_file()
                   for pages,steps in STEPS.items() for step in steps)
    path=root/("L1" if case=="G5" else case)
    steps=case_steps(root,case)
    saved=[(path/f"back-{step}.safetensors").is_file() for step in steps]
    if case=="G2":
        if saved!=sorted(saved,reverse=True):
            raise ValueError("G2 snapshot gap before a saved continuation")
        if saved[1] and not (path/"follow-64.safetensors").is_file():
            from .stage_record import _metadata
            if "follow" in _metadata(path/"back-64.safetensors"):
                # Recreate only the PP0 continuation, keeping both PP1 commits.
                saved[1]=False
    return tuple(step for step,exists in zip(steps,saved,strict=True) if not exists)


def resume_owners(path,step,following):
    """Restore just the owners that continue from the source commit."""
    b,_,front,_=handoff(path,step)
    live={(r.request_id,r.generation) for r in following.requests if r.history}
    owners={i for i,r in enumerate(b.requests) if (r.request_id,r.generation) in live}
    dsa={f"0.{layer}.{field}.{j}" for j in owners for layer in LAYERS if layer%4==3
         for field in ("kv","pools","tail")}
    # KDA snapshots group all owners in a single tensor per rank and layer.
    previous,result,info=read(path/f"back-{step}.safetensors",
                              include=lambda k:k in dsa or k.endswith((".conv",".vk")))
    check_binding(b,front,previous,info)
    state={}
    commit_state(b,result,state,owners=owners)
    return state


def freeze(weights,root,mapper,cases):
    from .back_follow import prepare
    if not isinstance(cases,dict):
        cases={case:missing for case in cases if (missing:=pending(root,case))}

    def run(name,step,state=None,*,source=None,publication=None):
        path=root/name
        if (path/f"back-{step}.safetensors").exists():
            from .back_run import load
            b,_,_,result,_,_,_=load(path,step,45)
            if state is None:
                state={}
            commit_state(b,result,state)
            print("restored",name,step,flush=True)
            return state
        if source is not None:
            publication=prepare(weights,path,source,step,mapper)
        return reference(weights,path,step,state=state,rank_map=mapper,publication=publication)

    for case,missing in cases.items():
        if case=="G6":
            from . import g6_inputs as pressure
            base,recovered=root/"G6-14",root/"G6-11"
            b,parts,front,cpu=handoff(base,0)
            alt,data,source,ack=handoff(recovered,0)
            if (b!=alt or cpu!=ack or front["config"]!=source["config"] or
                    front["library_sha256"]!=source["library_sha256"]):
                raise ValueError("different G6 initial state")
            for k,v in parts.items():
                compare(0,23,k,v,data[k])
            shared=run(base.name,0,publication=(b,parts,front,cpu))
            from .stage_record import _pin
            _pin(base/"back-0.safetensors",recovered/"back-0.safetensors")
            run(base.name,1,shared.copy(),source=0)
            for step in pressure.STEPS[11][1:]:
                # The rebuilt prefill has zero history and starts from empty
                # state. Only its own reconstructed A and B feed the last step.
                shared=run(recovered.name,step,{} if step==2 else shared,
                           source=0 if step in (1,3) else None)
        elif case in ("G2","G3"):
            path=root/case
            # G2 is a chain. Only G3 step 2 consumes an earlier batch,
            # and it consumes step 0 even though step 1 was published later.
            parents={64:63,65:64} if case=="G2" else {2:0}
            saved={}
            for step in missing:
                parent=parents.get(step)
                publication=(prepare(weights,path,parent,step,mapper) if parent in (0,63)
                             else handoff(path,step))
                if (path/f"back-{step}.safetensors").exists():
                    b,_,info,_=publication
                    old,_,meta=read(path/f"back-{step}.safetensors",include=lambda k:False)
                    check_binding(b,info,old,meta)
                    continue
                state=saved.pop(parent,None)
                if state is None and parent is not None:
                    state=resume_owners(path,parent,publication[0])
                state=reference(weights,path,step,state=state,rank_map=mapper,
                                publication=publication)
                if step in parents.values():
                    saved[step]=state
        else:
            name="L1" if case=="G5" else case
            for step in missing:
                run(name,step)


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("cases",nargs="+",choices=["L4","G5","L1","G3","G6","G2",
                                                "G1-M65","G1-M127","G1-M129","G1-M8191"])
    args.add_argument("--root",type=Path,default=Path("/runs/retained82"))
    a=args.parse_args()
    cases={case:missing for case in a.cases if (missing:=pending(a.root,case))}
    if not cases:
        return
    import torch_npu
    actual=mapping(ctypes.CDLL("libascendcl.so"))
    if actual not in ([8],[9]) and not (list(cases)==["G2"] and actual==[8,9,10,11]):
        raise ValueError("unexpected reference device mapping")
    torch.npu.set_device(0)
    mapper=NativeRanks(len(actual))
    try:
        freeze(Weights(),a.root,mapper,cases)
    finally:
        mapper.close()


if __name__=="__main__":
    main()
