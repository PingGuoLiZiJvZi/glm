"""Overlap the leading expert activation rows with the rest of expert up."""


def stream_experts(ops, labels):
    """Apply after defer_sinkhorn. Keep the shared down / activation tail join."""
    commands, names = [], []
    ops = list(ops)
    for i, (act, label) in enumerate(zip(ops, labels, strict=True)):
        if act[0] == 25 and i >= 4 and ops[i-2][0] == 41:
            group = ops[i-4:i+2]
            if ([c[0] for c in group] != [3, 15, 41, 3, 25, 3]
                    or [c[29] for c in group] != [2, 0, 0, 1, 0, 1]
                    or any(c[30] for c in group if c[0] != 41)):
                raise ValueError("unexpected expert overlap schedule")
            up, swiglu, sinkhorn, shared, _, down = group
            busy = (up[1], up[2], up[3], up[8], sinkhorn[1], shared[1])
            if (up[4:8] != [4096]*4 or down[4:8] != [2048, 4096, 4096, 2048]
                    or not up[8] or not (up[8] == act[9] == down[8])
                    or any(up[14:16]+down[14:16]) or act[10]
                    or not (up[3] == act[4] and act[7] == down[1])
                    or shared[1] != swiglu[4] or any(ptr in busy for ptr in act[7:9])):
                raise ValueError("inconsistent expert activation dependencies")
            # AIC publishes the prefix once. Both stages must be present
            # even when the actual table contains no local expert rows.
            commands[-4] = up.copy()
            commands[-4][14], commands[-4][29] = 1, 3
            # Both verified M128 projections can reuse A between the
            # two column panels per AIC. Copy before annotating either.
            commands[-4][15] = 1
            ops[i+1] = down.copy()
            ops[i+1][15] = 1
            early, act = act.copy(), act.copy()
            early[10], act[10] = 1, 2
            commands.insert(-1, early)
            names.insert(-1, label.split(".", 1)[0]+".expert_prefix.expert_up_overlap")
        commands.append(act)
        names.append(label)
    return commands, names
