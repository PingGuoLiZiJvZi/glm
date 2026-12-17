"""PP1 local sender controls. Only the resident scheduler can change owners."""
from dataclasses import replace
from hashlib import sha256
import json

import torch

from .snapshot import compare
from .inputs import load
from .g3_inputs import CAPACITY, offers, plan as admission_plan
from .g6_inputs import IDS, LENGTHS, streams, plan as pressure_plan


def graph_sweep():
    """Keep one resident entry across all exact graphs, holes and the return."""
    return ("D1","D2","G1-D3","D4","D8","G1-D9","D12","D16","G1-D17",
            "D24","D32","G1-M65","G1-M127","P128","G1-M129","P256",
            "G1-D33","D48","G1-D63","D64","P512","P1024","P2048",
            "P4096","G1-M8191","P8192","D1")


def reject_overflow(stage):
    """Reject a real oversized log on each side of the PP1 admission API."""
    from .protocol import CONTEXT
    from .resident import halves
    values=torch.zeros(CONTEXT+1,dtype=torch.int32)
    for s in stage.sessions:
        if s.users:
            raise ValueError("G5 rejection requires an empty replay")
        try:
            s.offer(11,values)
        except ValueError:
            pass
        else:
            raise ValueError("accepted overlong input")
        index=s.offer(11,[0])
        row=s.state()[index].clone()
        row[3]=row[14]=len(values)
        row[12:14]=torch.tensor(halves(s.dev.put(values)),dtype=torch.int32)
        s.dev.put(row,s.owners+index*128)
    for s,o in zip(stage.sessions,stage.command(),strict=True):
        if (o.action!="idle" or any(o.status[6:9]) or
                s.state()[0,:3].tolist()!=[5,-1,0]):
            raise ValueError("G5 invalid prompt changed page ownership")
    stage.clear_replay()
    return len(values)


def decisions(root):
    """Reconstruct the PP0 sender's four measured G4 conditions."""
    from .g4_replay import measured,plans
    path=root/"pp0-cab1f8b5-checked.json"
    raw=path.read_bytes()
    rows=json.loads(raw)["reports"]
    version=rows[0]["version"]
    times,ids=measured(rows,version,"pp0")
    replay=json.loads((root/"pp0-cab1f8b5-finish.json").read_bytes())
    runs={r["g4"]["condition"]:r for r in replay["reports"] if "g4" in r}
    for info in plans(times,8192):
        row=runs[info["condition"]]
        if (not row["correct"] or row["version"]!=version or not row["graph_ok"]
                or row["graph"]!=info["expected"] or row["d"]!=32
                or row["p"]!=info["prompt_rows"] or row["g4"]["feasible_rows"]!=info["feasible_rows"]):
            raise ValueError("G4 result does not match the frozen PP0 sender")
        source="M"+str(info["expected"]) if info["queue_depth"] else "D32"
        yield source,dict(info,scope="pp1",curve_scope="pp0",sample_ids=ids,
                          source_report=dict(report=path.name,sha256=sha256(raw).hexdigest()))


def completion(stage,expected):
    for s in stage.sessions:
        state=s.state()
        if (len(state)!=len(expected) or (state[:,0]!=3).any() or (state[:,6]!=0).any()
                or state[:,15].tolist()!=expected):
            raise ValueError("wrong delivery count or live owner after final ACK")
    if stage.command(kind=2)[0].action!="drained":
        raise ValueError("local sender did not drain")


class Admission:
    """Hold two PP0 publications until their simulated acknowledgements."""
    reserved=0
    def __init__(self,path,records):
        self.queue=offers(load(path.parent/"inputs.json")[0])
        self.index={q.rid:i for i,q in enumerate(self.queue)}
        self.held={}
        self.events=[]
        self.offered=0
        self.delivered=[0]*CAPACITY
        self.first=None
        self.records=records
        for i,record in enumerate(records):
            expected,tokens=admission_plan(self.queue,i,records[0][4])
            if expected!=record[0]:
                raise ValueError("G3 frozen request order changed")
            compare(i,23,"G3 token order",tokens,record[1])

    def before(self,stage,step):
        if step==2:
            del self.held[0]
        if step==3:
            self.held.clear()
            if stage.command(kind=2)[0].action!="drained":
                raise ValueError("G3 retained pending work during refill")
            for s in stage.sessions:
                if s.dev.get(s.counter,4,torch.int32).any():
                    raise ValueError("G3 retained pages after the first drain")
        stop=130 if step<3 else CAPACITY
        for i in range(self.offered,stop):
            item=self.queue[i]
            for s in stage.sessions:
                if s.offer(item.rid,item.tokens,1,item.limit)!=i:
                    raise ValueError("G3 offer order")
        self.offered=stop
        if step==2:
            expected,ids=admission_plan(self.queue,step,self.first)
            if self.records[step][0]!=expected:
                raise ValueError("G3 actual early EOS changed the request population")
            compare(step,23,"G3 first samples",ids,self.records[step][1])
        return {}

    def after(self,stage,step,outcomes,actual):
        o=outcomes[0]
        if not step:
            self.first=replace(actual,batch_id=0)
        bank=o.status[18]
        if (bank in self.held.values() or len(self.held)>=2 or
                tuple(self.index[r.request_id] for r in o.batch.requests)!=o.owners):
            raise ValueError("G3 owner or bank overwritten")
        for old,slot in self.held.items():
            for p,value in zip(stage.programs,self.records[old][2],strict=True):
                compare(old,23,"held PP0 shard",value,p.dev.get(p.shards[slot],value.shape,value.dtype))
        self.held[step]=bank
        for c in actual.commits:
            self.delivered[self.index[c.request_id]]+=1
        if step==1:
            for s in stage.sessions:
                state=s.state()
                if (state[128:,0]!=0).any() or (state[128:,2]!=0).any():
                    raise ValueError("G3 admitted request 129 before sender ACK")
        count=sum(len(self.records[i][0].requests) for i in self.held)
        if count>128 or step in (1,4) and count!=128:
            raise ValueError("G3 simulated sender occupancy")
        self.events.append(dict(step=step,pending=count,offered=self.offered,
                                banks=dict(self.held),waiting=self.offered-128 if step==1 else 0))
        return dict(g3_step=step,slots=o.slots,peer_events=self.events.copy())

    def finish(self,stage):
        self.held.clear()
        if not all(self.delivered):
            raise ValueError("G3 skipped request")
        completion(stage,self.delivered)
        stage.clear_replay()


class Pressure:
    def __init__(self,path,records):
        self.pages=int(path.name.split("-")[1])
        self.logs=streams(path.parent)
        self.reserved=8192-self.pages
        self.events=[]
        self.records=records
        self.first=None

    def before(self,stage,step):
        if not step:
            for s in stage.sessions:
                if s.page_limit!=8192 or s.users:
                    raise ValueError("G6 needs an empty page pool")
                s.dev.put(torch.tensor([self.reserved],dtype=torch.int32),s.counter)
                for rid,log in zip(IDS,self.logs,strict=True):
                    s.offer(rid,log,1,2)
        expected,ids=pressure_plan(self.logs,self.pages,step,self.first)
        if expected!=self.records[step][0]:
            raise ValueError("G6 owner set changed")
        compare(step,23,"G6 actual next input",ids,self.records[step][1])
        if self.pages!=11 or step!=1:
            return {}
        release=stage.command(row_limit=3,batch_id=stage.steps)[0]
        epoch=release.status[9]
        if release.action!="release" or not epoch:
            raise ValueError("G6 expected three pages of pressure")
        for confirm in (0,1):
            if confirm:
                release=stage.command(kind=2,release_epoch=epoch,confirmed=confirm)[0]
            if (release.action!="release" or release.status[6:10]!=[8192,3,0,epoch]):
                raise ValueError("G6 released pages before both acknowledgements")
            for s in stage.sessions:
                state=s.state()
                if state[:,0].tolist()!=[4,4,1] or tuple(state[:,2].tolist())!=LENGTHS:
                    raise ValueError("G6 did not retain the 8-page owner")
            self.events.append(dict(epoch=epoch,confirmed=confirm,held=11))
        return dict(release_epoch=epoch,confirmed=2)

    def after(self,stage,step,outcomes,actual):
        o=outcomes[0]
        if not step:
            self.first=replace(actual,batch_id=0)
        expected={14:[(11,3),(0,0)],11:[(11,3),(0,0),(3,2),(0,0)]}[self.pages][step]
        if (o.status[6]-self.reserved,o.status[7])!=expected or o.status[8] or o.status[9]:
            raise ValueError("G6 wrong post-commit page count")
        if self.pages==11 and step in (1,2):
            for s in stage.sessions:
                state=s.state()
                if (state[:,15].tolist()!=[1,1,2] or
                        state[:2,4].tolist()!=([128,256] if step==1 else [0,0])):
                    raise ValueError("G6 wrong rebuild cursor or redelivery")
        self.events.append(dict(step=step,pages=expected[0],owners=expected[1],sampled=o.batch.y))
        return dict(g6_step=step,g6_available=self.pages,g6_control=self.events.copy())

    def finish(self,stage):
        completion(stage,[2]*3)
        stage.clear_replay(reserved=self.reserved)


def compare_rebuilt(reference,recovered):
    """Match A/B's rebuilt prompt and all resumed tokens to the 14-page run."""
    for step,base,rows,slots in ((1,1,slice(2,3),(2,)),(2,0,slice(0,384),(0,1)),(3,1,slice(0,2),(0,1))):
        left,right=reference[base],recovered[step]
        if step!=2 and left[4].commits[rows]!=right[4].commits:
            raise ValueError("G6 token changed after recovery")
        for key,value in right[3].items():
            if key in ("samples","control") or key=="logits" and step==2:
                continue
            if key.endswith((".conv",".vk")):
                original=left[3][key][list(slots)]
            elif len(key.split("."))==4:
                name,slot=key.rsplit(".",1)
                original=left[3][name+"."+str(slots[int(slot)])]
            else:
                original=left[3][key][rows]
            compare(step,44,"G6 "+key,original,value)
