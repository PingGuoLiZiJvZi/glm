"""Plan causal score buffers and the grouped sparse decode pipeline."""

from .decoded import DEPTH


def group_decode(ops, labels):
    """Run QK, VT, softmax and PV in 10-row groups on the PP1 decode prefix."""
    commands, names = [], []
    i = 0
    while i < len(ops):
        q = ops[i]
        if q[0] != 34 or not q[28]:
            commands.append(q)
            names.append(labels[i])
            i += 1
            continue
        group = ops[i:i+4]
        if ([op[0] for op in group] != [34,36,37,35]
                or [op[29] for op in group] != [1,0,0,0]
                or not all(op[28] for op in group)):
            raise ValueError("incomplete decode attention panel")
        _, vt, softmax, pv = group
        if (q[2:6] != vt[1:5] or q[6] != softmax[1]
                or pv[1:3] != [q[6],vt[5]] or not pv[3]):
            raise ValueError("decode attention buffers do not match")
        panel = [0]*32
        panel[:6] = [48, *q[1:6]]
        panel[8:11] = pv[1:4]
        panel[28] = 1
        commands.append(panel)
        names.append(labels[i].removesuffix(".decoded_qk") + ".decode_panels")
        i += 4
    return commands, names


def _schedule(group, layer, capacity, receiver):
    chunks = capacity//512
    if [x[0] for x in group] != [31,32,33,30]+[31,33,30]*(chunks-1):
        raise ValueError("incomplete attention stripe list")
    q, t, s, v = group[:4]
    scores = q[5]
    if (not q[29] == 1 or t[1:4] != q[2:5] or t[4] != v[2]
            or not s[2] or s[1] != scores or v[1] != scores or v[4:7] != [0,1,1]
            or any(x[26] or not x[28] or x[27] or x[29] for x in (t,s,v))
            or q[26] or q[27] or not q[28]):
        raise ValueError("invalid masked attention dependencies")
    for i in range(1,chunks):
        for k, template in enumerate((q,s,v)):
            ref = template.copy()
            ref[27], ref[29] = 512*i, 0
            if group[3*i+1+k] != ref:
                raise ValueError("attention operands changed between stripes")
    stripe = 512 if capacity == 4096 else 256
    if receiver:
        # Two active stripes total 80 MiB. Each full stripe has a whole
        # number of PV waves and softmax workers, independent of KV pages.
        stripe = 160 if capacity == 4096 else 80
    words = stripe*16*capacity
    if 2*words > 64*512*DEPTH:
        raise ValueError("score buffers exceed shared scratch")
    count = (capacity+stripe-1)//stripe

    def item(src, i, label, join=0):
        op = src.copy()
        op[5 if src[0] == 31 else 1] = scores + (i%2)*words*4
        op[26], op[27], op[29] = stripe, stripe*i, join
        return op, f"{layer}.stripe{i*stripe}.{label}"

    # One producer and at most one independent consumer per join.
    yield item(q,0,"qk",1)
    yield t, f"{layer}.transpose"
    yield item(q,1,"qk",1)
    yield item(s,0,"causal_qk")
    for i in range(1,count):
        if i > 1:
            yield item(q,i,"qk")
        yield item(v,i-1,"pv",1)
        yield item(s,i,"causal_pv")
    yield item(v,count-1,"pv")


def stream_attention(ops, labels, capacity, *, receiver=False):
    if capacity not in (4096,8192) or len(ops) != len(labels):
        raise ValueError("expected one long prompt table")
    commands, names = [], []
    i = 0
    while i < len(ops):
        op = ops[i]
        if op[0] == 31 and op[28]:
            stop = i + 1 + 3*(capacity//512)
            layer = labels[i].removesuffix(".qk")
            for x, label in _schedule(ops[i:stop],layer,capacity,receiver):
                commands.append(x)
                names.append(label)
            i = stop
        else:
            commands.append(op)
            names.append(labels[i])
            i += 1
    return commands, names
