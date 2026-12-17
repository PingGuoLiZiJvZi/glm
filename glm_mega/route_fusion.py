"""Specialize the MoE route in decode tables through D8."""


def fuse_route(ops, labels):
    """Replace the three vector steps overlapping shared gate/up in short decode."""
    commands, names = [], []
    i = 0
    while i < len(ops):
        route = ops[i]
        if route[0] != 22:
            commands.append(route)
            names.append(labels[i])
            i += 1
            continue
        if not commands or [op[0] for op in ops[i:i+3]] != [22, 23, 24]:
            raise ValueError("expected short decode route, group, gather")
        gate = commands[-1].copy()
        group, gather = ops[i+1:i+3]
        if (gate[0] != 3 or gate[29] != 3 or gate[8] or gate[4:6] != [4096, 1024]
                or route[3] != group[1] or group[2] != gather[1]
                or gate[1] != gather[2] or group[4] not in range(4)
                or any(op[31] > 8 for op in (gate, route, group, gather))):
            raise ValueError("unexpected short decode shared projection or route dependencies")
        gate[29] = 1
        commands[-1] = gate
        fused = route.copy()
        fused[0] = 39
        fused[5:12] = group[2:5] + gather[2:6]
        commands.append(fused)
        names.append(labels[i].replace(".top8.", ".route_one."))
        i += 3
    return commands, names
