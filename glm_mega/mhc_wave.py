"""Overlap mHC Sinkhorn with a KDA input or grouped MoE up projection."""


def _check_moe(pre, group):
    """Accept only overlap_moe(..., pipeline=True) through shared SwiGLU."""
    if ([x[0] for x in group] != [2, 14, 3, 22, 23, 24, 3, 15]
            or [x[29] for x in group] != [1, 0, 3, 0, 0, 0, 1, 0]
            or any(x[30] for x in group)):
        raise ValueError("unexpected MoE pipeline or pending join")
    router, quant, gate, route, table, gather, expert, act = group
    if (router[4:8] != [4096, 288, 288, 4096] or quant[4] != 4096
            or gate[4:8] != [4096, 1024, 1024, 4096] or act[6] != 512
            or expert[4:8] != [4096]*4 or not expert[8]
            or any(router[8:29]+gate[8:29]+expert[9:29])):
        raise ValueError("unexpected MoE projection geometry or prefetch")
    if (not (pre[9] == router[1] == quant[1]) or route[1] != router[3]
            or table[1] != route[3] or gather[1] != table[2] or expert[8] != table[3]
            or gate[1] != quant[2] or gather[2:4] != quant[2:4] or expert[1] != gather[4]
            or act[1] != gate[3] or act[3] != quant[3]):
        raise ValueError("inconsistent MoE dependencies")
    # No intermediate may read or overwrite the pending combination logits.
    if pre[12] in (router[1:4]+quant[1:4]+gate[1:4]+route[1:5]+table[1:4]+table[5:6]
                  +gather[1:6]+expert[1:4]+act[1:6]):
        raise ValueError("MoE uses the deferred comb buffer")


def defer_sinkhorn(ops, labels):
    """Specialize one graph at a time, after removing unreachable commands."""
    commands, names = [], []
    for i, (op, label) in enumerate(zip(ops, labels, strict=True)):
        commands.append(op)
        names.append(label)
        if label.endswith(".qkvbfg"):
            span, projection = 1, -1
        elif label.endswith(".swiglu.expert_up_overlap"):
            span, projection = 8, -2
        else:
            continue
        start = i-span
        if start < 0 or ops[start][0] != 29:
            continue
        if start < 2 or [x[0] for x in ops[start-2:start]] != [28, 2]:
            raise ValueError("incomplete mHC sequence")
        post, partial, pre = ops[start-2:start+1]
        if (any(x[30] != 128 for x in (post, partial, pre))
                or any(x[29] for x in (post, partial, pre))
                or pre[15] or pre[1:14] != post[1:14]
                or partial[4:10] != [1024, 32, 512, 16384, 0, 16]
                or partial[1] != pre[10] or partial[3] != pre[14]
                or not pre[12] or pre[12] in pre[9:12]):
            raise ValueError("inconsistent mHC projection dependencies")
        if span == 8:
            _check_moe(pre, ops[start+1:i+1])
            suffix = "expert_up_overlap"
        else:
            if (op[0] != 1 or op[4:8] != [4096, 6416, 6416, 4096] or any(op[8:31])
                    or pre[9] != op[1] or pre[12] in op[1:4]):
                raise ValueError("inconsistent qkvbfg projection dependencies")
            suffix = "qkvbfg_overlap"
            names[-1] = label+"_overlap"
        # Every command in this verified span is present exactly once.
        # Only the last Cube projection waits for the new tail command.
        commands[-span-1] = pre.copy()
        commands[-span-1][15] = 1
        commands[projection] = commands[projection].copy()
        commands[projection][29] += 1
        tail = [0]*32
        tail[0], tail[1], tail[30] = 41, pre[12], pre[30]
        commands.append(tail)
        names.append(label.split(".", 1)[0]+".sinkhorn."+suffix)
    return commands, names
