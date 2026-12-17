"""Bind mHC projections and consecutive pre rows to independent addresses."""

STRIPE = 640


def stripes(ops, labels, capacity):
    commands, names = [], []
    i = 0
    while i < len(ops):
        a, name = ops[i], labels[i]
        if a[0] != 2 or a[9] != 16:
            commands.append(a)
            names.append(name)
            i += 1
            continue
        b = ops[i+1]
        if (a[4:10] != [1024,32,512,16384,0,16] or b[0] != 29
                or a[1] != b[10] or a[3] != b[14]
                or a[30] != 128 or b[30] != 128 or any(a[26:30]+b[26:30])):
            raise ValueError("inconsistent mHC dependencies")
        pending = None
        for offset in range(0, capacity, STRIPE):
            q, p = a.copy(), b.copy()
            for op in (q,p):
                op[26],op[27] = STRIPE,offset
                op[30] = max(128,offset+1)
            q[1] += offset * 32768
            q[3] += offset * 2048
            q[29] = int(pending is not None)
            p[10], p[14] = q[1], q[3]
            for word, stride in ((9,8192),(11,16),(12,64)):
                p[word] += stride*offset
            commands.append(q)
            names.append(f"{name}.{offset}.partial")
            if pending is not None:
                commands.append(pending)
                names.append(f"{name}.{pending[27]}.pre_partial")
            pending = p
        commands.append(pending)
        names.append(f"{name}.{pending[27]}.pre")
        i += 2
    return commands, names
