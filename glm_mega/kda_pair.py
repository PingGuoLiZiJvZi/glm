"""Schedule the low-rank KDA projections directly after their input panels."""


def pair_projections(ops, labels, *, stage_state=False):
    commands, names = [], []
    i = 0
    while i < len(ops):
        q, name = ops[i], labels[i]
        if q[0] == 1 and q[4:6] == [4096, 6416]:
            layer = name.split(".", 1)[0]
            if (name != layer+".qkvbfg" or i+1 >= len(ops)
                    or labels[i+1] != layer+".forget_gate"):
                raise ValueError("missing KDA projection pair")
            f = ops[i+1]
            if (q[6:8] != [6416,4096] or any(q[8:31])
                    or f[0] != 1 or f[1] != q[3]+6160*2
                    or f[4:10] != [128,2048,2048,6416,0,2] or any(f[11:31])
                    or not (f[2] and f[3] and f[10])):
                raise ValueError("invalid KDA projection pair")
            q = q.copy()
            q[13:16] = f[2], f[3], f[10]
            if stage_state:
                if i+2>=len(ops) or ops[i+2][0]!=12:
                    raise ValueError("missing KDA state consumer")
                state=ops[i+2].copy()
                if state[1:4]!=[q[3],f[3],f[10]] or state[16] or state[29]:
                    raise ValueError("KDA state staging requires the same projection and live rows")
                q[16]=state[16]=1
                commands.extend((q,state))
                names.extend((name,labels[i+2]))
                i+=3
                continue
            i += 1
        commands.append(q)
        names.append(name)
        i += 1
    return commands, names
