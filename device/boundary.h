#pragma once
#include "vector.h"

namespace glm {
// Input and output bases are rank-local, 32-byte aligned GM allocations.
// Every BF16 piece has a whole number of 32-byte blocks, even for N=1.
DEV void boundary_bulk(Ptr src, Ptr dst, U n) {
    constexpr U tile = 32768; // BF16 elements
    for (U off=0; off<n; off+=tile) {
        U bank = (off/tile)%2;
        U count = n-off < tile ? n-off : tile;
        auto buf = bf(bank*(tile/2));
        if (off >= 2*tile) WaitFlag<HardEvent::MTE3_MTE2>(bank);
        DataCopy(buf, gm(src+off), count);
        SetFlag<HardEvent::MTE2_MTE3>(bank);
        WaitFlag<HardEvent::MTE2_MTE3>(bank);
        auto out = gm(dst+off);
        DataCopy(out, buf, count);
        if (off+2*tile < n) SetFlag<HardEvent::MTE3_MTE2>(bank);
    }
    wait();
}

// GM addresses at the post/comb seam may only have FP32 alignment.
// Both transfers specify bytes, so no padded element enters the payload.
DEV void boundary_fp(FP src, FP dst, U n) {
    DataCopyExtParams p{1, n*4, 0, 0, 0};
    DataCopyPad(f(), gm(src), p, DataCopyPadExtParams<float>{false,0,0,0.f});
    fence<HardEvent::MTE2_MTE3>();
    auto out = gm(dst);
    DataCopyPad(out, f(), p);
    wait();
}

// op[1..4]: full hidden, residual, deferred post and comb.
// op[5], op[7]: payload banks, each 10260 * capacity bytes. op[6]: rank.
// The caller synchronizes all writers before publishing the batch descriptor.
FUNC void publish(Op op, U rows, U id, U bank) {
    static_assert(AIV == 40, "boundary split assumes 8+32 vector cores");
    U rank = op[6], n = rows*128;
    Ptr src = id < 8 ? (Ptr)op[1] + (rank*8+id)*n
                     : (Ptr)op[2] + (rank*32+id-8)*n;
    Ptr out = (Ptr)op[bank ? 7 : 5];
    boundary_bulk(src, out+id*n, n);

    // Partition the concatenated FP32 region on destination block boundaries.
    U blocks = (5*rows+7)/8;
    U start = blocks*id/AIV*8, stop = blocks*(id+1)/AIV*8;
    if (stop > 5*rows) stop = 5*rows;
    if (start >= stop) return;
    FP meta = (FP)(out+AIV*n);
    if (start < rows) {
        U end = stop < rows ? stop : rows;
        boundary_fp((FP)op[3]+rank*rows+start, meta+start, end-start);
        start = end;
    }
    if (start < stop)
        boundary_fp((FP)op[4]+rank*4*rows+(start-rows), meta+start, stop-start);
}
}
