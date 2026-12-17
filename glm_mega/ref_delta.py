"""Report all changed PP0 events after using explicit FP32 accumulators."""
from collections import Counter
from pathlib import Path
from .snapshot import read


def audit(directory,step):
    b,prev,m=read(directory/"native-bf16"/f"ordered-{step}.safetensors")
    new,data,n=read(directory/f"ordered-{step}.safetensors")
    if b!=new or m["source"]!=n["source"] or prev.keys()!=data.keys():
        raise ValueError("input versions changed")
    diff=[k for k in m["events"] if m["events"][k]!=n["events"][k]]
    print(directory.name,step,"changed events",len(diff),Counter(k.split(".")[2] for k in diff),
          "first",diff[:2])
    for k in data:
        if k.startswith(("input","shard.")) and not prev[k].equal(data[k]):
            print("changed",k)
    if directory.name=="natural-0":
        assert data["0.15.pools.0"][1,26].item()==-0.0087890625


if __name__=="__main__":
    for directory,step in (("natural-0",0),("natural-0",1),("P128",0)):
        audit(Path("/runs")/directory,step)
