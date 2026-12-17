"""Deliver TP4 BF16 shards to the next mHC post directly in UB."""


def gather_post(ops, labels, capacity, *, joint_front=False):
    """Bind only an adjacent sole consumer, after the other graph rewrites."""
    commands, names = [], []
    split_tail = capacity == 8192 and bool(ops) and (joint_front or ops[0][0] == 42)
    for op, label in zip(ops, labels, strict=True):
        if op[0] == 28 and commands and commands[-1][0] in (17,40):
            tp = commands[-1]
            if tp[0] == 40:
                # Only stream_projection can reserve the four spare words
                # of this single-head BF16 projection for a post consumer.
                if (capacity < 1024 or tp[4:8] != [2048,4096,4096,2048]
                        or tp[30] != 1024 or any(tp[8:12]+tp[27:30])
                        or not tp[12] or tp[13] not in range(4) or tp[3] != tp[18+tp[13]]):
                    raise ValueError("inconsistent streamed TP4 dependencies")
                rank, hidden, slot = tp[13], tp[26], 8
            else:
                if any(tp[15:31]):
                    raise ValueError("reserved TP4 arguments in use")
                rank, hidden, slot = tp[1], tp[14], 15
            args = [*op[2:5], op[10]]
            if (rank not in range(4) or op[29] or op[30] != 128 or op[16]
                    or not hidden or hidden != op[1] or not all(args) or hidden in args):
                raise ValueError("inconsistent TP4 and post dependencies")
            tp = tp.copy()
            tp[slot:slot+4] = args
            commands[-1] = tp
            names[-1] += "_post"
            if 128 < capacity <= 4096:
                # All live sizes assigned to this table have a supported layout.
                continue
            # Table 128 can receive short prompts. Table 8192 can have a
            # split row at a contiguous quarter. Mark the original post so
            # the device executes exactly one producer for either layout.
            op = op.copy()
            op[16] = 1
            if split_tail and tp[0] == 17:
                tp[19] = 1
                op[16] = 2
        commands.append(op)
        names.append(label)
    return commands, names


def bind_short_post(ops, labels):
    """Only D1–D8 graphs pair a direct TP4 reduction with a split mHC."""
    out, names = [], []
    for op, label in zip(ops, labels, strict=True):
        if op[0] == 11 and out and out[-1][0] == 17:
            tp = out.pop()
            prefix = names.pop()
            if (tp[1] not in range(4) or tp[14] != op[1] or not all(tp[2:10])
                    or any(tp[15:31]+op[18:30]) or not all(op[1:14])
                    or tp[14] in op[2:14]):
                raise ValueError("invalid short TP and mHC dependency")
            op = op.copy()
            # Preserve the existing scratch limit at 17. The barrier and
            # direct reads take their rank, controls and peer slots at 18.
            op[18:27] = tp[1:10]
            label = prefix+"_mhc"
        out.append(op)
        names.append(label)
    return out, names
