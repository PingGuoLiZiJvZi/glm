"""Isolated TP4 guard and arithmetic checks at the algorithm switch."""
import torch

from .front import Exchange, BF, H
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare


def main():
    torch.manual_seed(53)
    with devices() as ranks:
        size = 8192
        e = Exchange(ranks, size)
        from .links_test import register
        register(ranks,e,size)
        outputs = [d.alloc(2*size*H) for d in ranks]
        guard = torch.full((size,H), -107., dtype=BF)
        for step,n in enumerate((127,128,129,4095,4096,8191)):
            batch=Batch(step,(Request(0,1,0,n,False,True),))
            slot=step%2
            x=torch.randn((4,n,H)).to(BF)
            expected=guard.clone()
            expected[:n]=x.float().sum(0).to(BF)
            programs=[]
            for d in ranks:
                r=d.rank
                d.put(guard,outputs[r])
                d.put(guard[:,:H//4],e.parts[slot][r])
                d.put(x[r],e.values[slot][r])
                p=Program(d)
                p.add("tp4",17,r,*e.control,*e.values[slot],*e.parts[slot],outputs[r])
                p.freeze([batch.graph])
                p.bind([batch])
                programs.append(p)
            traces=execute(programs)
            e.check(ranks,step+1)
            for d,y in zip(ranks,outputs):
                r=d.rank
                compare(step,0,f"tp4.{r}",expected,d.get(y,expected.shape))
                part=guard[:,:H//4].clone()
                if n>=4096:
                    part[:n]=expected[:n].view(4,n,H//4)[r]
                elif n>=128:
                    part[:n]=expected[:n].chunk(4,1)[r]
                compare(step,0,f"part.{r}",part,d.get(e.parts[slot][r],part.shape))
            print("TP4 exact",n,batch.graph,[v[0]["ticks"]["tp4"] for v in traces])


if __name__ == "__main__":
    main()
