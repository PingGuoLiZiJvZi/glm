#pragma once
#include "vector.h"

namespace glm {
// op32. [1] BF16 KV[physical page,128,512], [2] I32 page table,
// [3] table stride in entries, [4] FP32 VT[512,rows] in logical order.
// The caller selects a single zero-history request and validates its pages.
FUNC void transpose_kv(Op op, U rows, U id, IP req) {
    if (id >= 32 || rows < 96 || rows > 8192 || rows%32) return;
    const U shift = rows%128 || rows == 128 ? 5 : rows == 256 ? 6 : 7;
    const U tile = 1U << shift, count = tile*64;
    const U col = (id%8)*64, first = (id/8)*tile;
    if (req[3] < 0 || (rows+127)/128 > op[3]) return;
    IP pages = (IP)op[2] + L(req[3])*op[3];
    auto offsets = f().ReinterpretCast<U>();
    auto out = f(8192), padded = f(16384);
    auto raw = bf();
    for (U start=first; start<rows; start+=4*tile) {
        IP entry = pages + start/128;
        flush(entry);
        I page = *entry;
        if (page < 0) return;
        Ptr src = (Ptr)op[1] + (L(page)*128 + start%128)*512 + col;
        DataCopy(raw, gm(src), DataCopyParams{uint16_t(tile),4,28,0});
        if (start == first) {
            // For j=c*tile+t the padded FP32 source is at byte 4*(72*t+c).
            auto index = offsets.ReinterpretCast<I>();
            auto column = out.ReinterpretCast<I>();
            CreateVecIndex(index, I(0), count); v();
            ShiftRight(column.ReinterpretCast<U>(), offsets, shift, count); v();
            Muls(index, index, I(72*4), count);
            Muls(column, column, I((72*tile-1)*4), count); v();
            Sub(index, index, column, count); v();
        }
        fence<HardEvent::MTE2_V>();
        Cast(padded, raw, RoundMode::CAST_NONE, 64, uint8_t(tile), {1,1,9,4}); v();
        Gather(out, padded, offsets, 0U, count);
        fence<HardEvent::V_MTE3>();
        auto dst = gm((FP)op[4] + col*rows + start);
        DataCopy(dst, out, DataCopyParams{64,uint16_t(tile/8),0,uint16_t((rows-tile)/8)});
        wait();
    }
}
}
