def bind_live_combine(ops,labels):
    """Short decode. Consume expert down's flag inside op 47."""
    out,names=[],[]
    for op,label in zip(ops,labels,strict=True):
        if op[0]==26:
            down,shared=out[-2:]
            if (down[0]!=3 or not down[8] or down[29]!=1 or down[4:8]!=[2048,4096,4096,2048]
                    or down[3]!=op[5] or shared[0]!=16 or shared[4]!=op[8] or shared[5]!=4096
                    or shared[29] or op[29] or any(op[10:13])):
                raise ValueError("unexpected dependencies for PP1 short expert combine")
            out.pop()
            names.pop()
            op=op.copy()
            op[0]=47
            op[10:13]=shared[1:4]
            label+="_live"
        out.append(op)
        names.append(label)
    return out,names


def bind_moe_chain(ops):
    """Use the fixed five-pair schedule only on the single-row decode graph."""
    commands=list(ops)
    for i,router in enumerate(ops):
        if router[0]!=2 or not router[13]:
            continue
        group=ops[i:i+10]
        if ([op[0] for op in group]!=[2,14,3,39,3,15,3,25,3,47] or
                [op[29] for op in group]!=[1,0]*5 or router[25] or
                group[2][13]!=router[13] or not group[4][8] or group[6][8] or
                not group[8][8] or any(any(op[14:16]) for op in group[4::2])):
            raise ValueError("incompatible single-row expert dependencies")
        commands[i]=router.copy()
        commands[i][25]=1
    return commands
