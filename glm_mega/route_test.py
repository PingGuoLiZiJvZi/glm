"""Directed ties and exact bias reordering, including the ninth sort group."""
import torch
from .protocol import Batch,Request
from .runtime import Program,devices,execute
from .snapshot import compare


def main():
    with devices() as (dev,):
        for i in range(4):
            x=torch.zeros(3,288)
            bias=torch.zeros(288)
            x[1,256:263]=2
            x[2,[0,127,128,256,257,258,269,287,145]]=2
            if i==1:
                bias[[127,128,256,287]]=2
            elif i==2:
                bias[257:260]=2**-24
            elif i==3:
                x[0,256:]=100
                bias[256:]=-.5
            expected=(x.sigmoid()+bias).argsort(dim=1,descending=True,stable=True)[:,:8].int()
            p=Program(dev)
            guard=torch.full((128,8),-10,dtype=torch.int32)
            out=dev.put(guard)
            p.add("route",22,dev.put(x),dev.put(bias),out,dev.alloc(128*32))
            b=Batch(i,(Request(0,1,0,3,False,True),))
            p.freeze([b.graph])
            p.bind([b])
            execute([p])
            guard[:3]=expected
            compare(i,3,"ties",guard,dev.get(out,guard.shape,guard.dtype))
        print("route ties and padding exact")


if __name__=="__main__":
    main()
