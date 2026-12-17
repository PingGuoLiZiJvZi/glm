"""Bind a two-range KDA output projection and its immediate TP4 consumer."""


def stream_projection(ops, labels):
    out, names = [], []
    i = 0
    while i < len(ops):
        proj = ops[i]
        if [op[0] for op in ops[i:i+3]] != [1, 38, 17]:
            out.append(proj)
            names.append(labels[i])
            i += 1
            continue
        stage, tp = ops[i+1:i+3]
        if (tp[1] not in range(4) or proj[3] != tp[6+tp[1]]
                or proj[4:8] != [2048, 4096, 4096, 2048] or not proj[12]
                or stage[1:3] != [proj[12], proj[3]] or proj[3] == proj[12]
                or any(proj[8:12]+proj[13:30]+tp[15:31]+stage[3:30])
                or proj[30] != 1024 or stage[30] != 1024):
            raise ValueError("inconsistent streamed KDA projection and TP4 descriptors")
        op = proj.copy()
        op[0] = 40
        op[13:27] = tp[1:15]
        out.append(op)
        names.append(labels[i]+"_tp")
        i += 3
    return out, names
