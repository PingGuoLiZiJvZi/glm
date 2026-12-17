"""Bind the two 80-row KDA coefficient banks to one rank's op12 descriptors."""
import torch


def bind_chunks(program, *, prefetch=False):
    if program.size < 128:
        return
    ops = [x for x in program.ops if x[0] == 12]
    if not ops:
        return
    if any(any(x[11:16]) or x[17] or x[29] for x in ops):
        raise ValueError("KDA scratch words in use or outstanding join")
    dev = program.dev
    lane = torch.arange(16*128,dtype=torch.int32)
    # 16 diagonal 8x8 tiles in L1 NZ order. Index 128 points to the
    # dedicated zero immediately after the cumulative decay vector.
    i = torch.arange(1024,dtype=torch.int32)
    diag = torch.where(i%8 == i//8%8, i//8, 128)
    tables = torch.cat([*(4*((lane%16)*stride+lane//16) for stride in (256,128)),4*diag])
    args = [program.scratch("kda_z",128*16,torch.float32,rows=16),
            program.scratch("kda_coeff",9472,torch.float32,rows=160),
            dev.put(tables), dev.put(torch.eye(16)), dev.put(torch.zeros(128,128))]
    for x in ops:
        x[11:16] = args
        x[17] = int(prefetch)
