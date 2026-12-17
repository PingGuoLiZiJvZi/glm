"""Reorder the DSA projection prefix in a caller-selected graph."""


def overlap_dsa(ops, labels):
    """Return a new schedule. Call after specializing the target table."""
    commands, names = list(ops), list(labels)
    expected = ("latent_norm", "q_b.quant", "q_b", "q_dequant", "qa",
                "ik_ig_iw", "iq", "indexer")
    for start, op in enumerate(ops):
        if op[0] != 19:
            continue
        layer = labels[start].split(".", 1)[0]
        group = ops[start:start+8]
        if (tuple(item[0] for item in group) != (19, 14, 3, 16, 1, 1, 1, 20)
                or any(item[29] for item in group)
                or names[start:start+8] != [f"{layer}.{name}" for name in expected]):
            raise ValueError(f"unexpected DSA dependencies at {labels[start]}")
        # Start one projection and join it after the independent vector step.
        # Finish q_dequant and qa before entering either attention path.
        for offset, j in enumerate((5, 0, 6, 1, 2, 7, 3, 4)):
            item = group[j].copy()
            name = labels[start+j]
            if offset < 6:
                item[29] = int(offset % 2 == 0)
                name += "." + ("ik_ig_iw", "iq", "q_b")[offset//2] + "_overlap"
            commands[start+offset] = item
            names[start+offset] = name
    return commands, names


def overlap_query(ops,labels,capacity):
    """Let VT run during QA and QK on a full-history short decode."""
    if capacity not in (1,2,4):
        raise ValueError("the short transpose workspace is limited to four rows")
    out,names=list(ops),list(labels)
    for i,qa in enumerate(ops):
        if qa[0]!=1 or qa[4:10]!=[256,512,8192,4096,0,16]:
            continue
        group=ops[i:i+6]
        if ([op[0] for op in group]!=[1,21,34,36,37,35] or
                [op[29] for op in group]!=[0,0,1,0,0,0] or
                not all(op[28] for op in group[1:]) or any(qa[25:28])):
            raise ValueError("unmatched short attention geometry")
        _,sparse,qk,vt,soft,pv=group
        if (qa[3]!=qk[1] or sparse[1:6]!=qk[1:6] or qk[2:6]!=vt[1:5] or
                soft[1]!=qk[6] or pv[1:4]!=[qk[6],vt[5],sparse[6]]):
            raise ValueError("inconsistent short attention sources")
        latent,index=ops[i-8:i-6]
        if (latent[0]!=3 or latent[4:10]!=[4096,2048,2048,4096,0,0]
                or index[0]!=1 or index[4:10]!=[4096,288,288,4096,0,3]
                or not index[29] or latent[24] or index[24]):
            raise ValueError("unexpected compact projection geometry")
        for j in (i-8,i-7):
            out[j]=ops[j].copy()
            out[j][24]=1
            names[j]+=".compact"
        out[i]=qa.copy()
        out[i][25]=1 if capacity==1 else 2
        names[i]+=".qa_qk_vt_overlap"
        values=ops[i+6] if i+6<len(ops) else None
        if (values is None or values[0]!=1 or values[1]!=pv[3] or
                values[4:10]!=[512,256,4096,8192,0,16] or pv[25] or any(values[25:30])):
            raise ValueError("missing value projection after decode PV")
        out[i+5]=pv.copy()
        out[i+5][25]=1
        names[i+5]+=".pv_values_overlap"
    return out,names
