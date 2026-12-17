"""Bind one short-decode router to its immediately following shared gate/up projection."""


def bind_router_prefetch(ops):
    """Apply to D1 through D8 after fuse_route, before freezing the descriptors."""
    commands = list(ops)
    for i, route in enumerate(ops):
        if route[0] in (2, 3) and route[13]:
            raise ValueError("short-decode projection word 13 in use")
        if route[0] != 39:
            continue
        # Only quantization may run between these projections. Any unrelated
        # Cube command could overwrite the prefetched gate weights in L1.
        if i < 3 or [op[0] for op in ops[i-3:i]] != [2, 14, 3]:
            raise ValueError("expected router, quant and gate/up before short-decode route")
        router, quant, gate = ops[i-3:i]
        if (router[4:8] != [4096, 288, 288, 4096] or
                gate[4:8] != [4096, 1024, 1024, 4096] or quant[4] != 4096 or
                not gate[2] or any(op[8] or op[9] or op[29] != 1 or op[30]
                                   for op in (router, gate)) or
                router[31] not in (0, 1, 2, 4, 8)
                or any(op[31] != router[31] for op in (quant, gate, route))):
            raise ValueError("unexpected short-decode router or shared projection geometry")
        if (router[1] != quant[1] or router[3] != route[1] or
                not (quant[2] == gate[1] == route[8]) or quant[3] != route[9]):
            raise ValueError("unexpected short-decode router or shared projection inputs")
        for j in (i-3, i-1):
            commands[j] = ops[j].copy()
            commands[j][13] = gate[2]
    return commands
