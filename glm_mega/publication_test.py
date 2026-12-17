"""Compare two ways of publishing four already prepared command lines."""
from statistics import median
import torch

from .control_test import create,check
from .protocol import Batch,Feedback
from .resident import Publication
from .runtime import devices
from .stage import Stage


def main():
    with devices() as ranks:
        # The program is the small queue test, with no GLM weights.
        s=[create(d,128,1,2) for d in ranks]
        publication=Publication(s)
        expected=[0]*s[0].ring
        def check_lines():
            for session,ptr in zip(s,publication.tickets,strict=True):
                actual=session.dev.get(ptr,(session.ring,16),torch.int64)
                assert actual[:,0].tolist()==expected and not actual[:,1:].any()
        def run(shared,**kwargs):
            plans=[v.prepare(**kwargs) for v in s]
            if shared:
                publication.submit(plans)
                expected[(s[0].seq-1)%s[0].ring]=s[0].seq
            else:
                for v,plan in zip(s,plans):
                    v.submit(plan)
            results=[v.collect() for v in s]
            check_lines()
            return results
        for v in s:
            v.start()
        assert all(o.action=="idle" for o in run(True))
        clock=type("Calibration",(),{"sessions":s})()
        Stage.calibrate(clock)
        check_lines()
        totals=[[],[]]
        starts=[[],[]]
        steps=25
        for v in s:
            v.offer(713,[213],generation=2,max_tokens=steps)
        feedback=None
        for i in range(steps):
            group=i%2
            outcomes=run(group,feedback=feedback,batch_id=i)
            batch=Batch.agree([o.batch for o in outcomes])
            intervals=[]
            for v,o,(lo,hi) in zip(s,outcomes,clock.clock):
                check(v,o,[213+i])
                offset=(lo+hi)//2
                intervals.append((offset+20*o.trace[0],offset+20*o.trace[-1]))
            feedback=Feedback.from_samples(batch,[214+i])
            if i:
                begin,end=zip(*intervals)
                starts[group].append((max(begin)-min(begin))/1e3)
                totals[group].append((max(end)-min(begin))/1e3)
        assert all(o.action=="drained" for o in run(True,feedback=feedback,kind=2))
        for v in s:
            row=v.state()[0]
            assert (int(row[0]),int(row[2]),int(row[15]))==(3,steps,steps)
        assert all(o.action=="exit" for o in run(True,kind=3))
        for k in range(2):
            print("shared",bool(k),"batches",len(totals[k]),"median/max us",
                  "spread",median(starts[k]),max(starts[k]),"step",median(totals[k]),max(totals[k]))


if __name__=="__main__":
    main()
