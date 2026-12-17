#pragma once
#include "vector.h"

namespace glm {
// op 33, one zero-history request. Local rows are 32-aligned in [96,2048].
// Each job owns eight of the sixteen heads at one position.
FUNC void causal(Op op, U rows, U id) {
    auto prob = f(), score = f(16384);
    auto partial = f(32768), result = f(33280), broad = f(33288);
    for (U job=id; job<rows*2; job+=AIV) {
        const U n = job/2 + 1;
        const U k = (n+15)/16*16;
        const U blocks = (n+63)/64, pitch = blocks*64;
        auto data = gm((FP)op[1] + job*8*rows);
        const uint16_t len = k/8, gap = (rows-k)/8, pad = (pitch-k)/8;
        DataCopy(prob, data, DataCopyParams{8,len,gap,pad});
        // Less than every finite score after scaling. QK need not write
        // [k,rows), and even [n,k) must not participate in the arithmetic.
        Duplicate(score, -0x1p+125f, 8*pitch); v();
        fence<HardEvent::MTE2_V>();
        for (U h=0; h<8; ++h)
            Muls(score[h*pitch], prob[h*pitch], 1.f/16.f, n);
        v();
        for (U h=0; h<8; ++h)
            WholeReduceMax(partial[h*64], score[h*pitch], 64, blocks, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
        v();
        WholeReduceMax(result, partial, blocks, 8, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        v();
        Brcb(broad, result, 1, {1,8});
        Duplicate(prob, 0.f, 8*pitch);
        Duplicate(partial, 0.f, 8*64);
        v();
        for (U h=0; h<8; ++h)
            Sub(score[h*pitch], score[h*pitch], broad[h*8], 64, blocks, {1,1,0,8,8,0});
        v();
        for (U h=0; h<8; ++h)
            Exp(prob[h*pitch], score[h*pitch], n);
        v();
        // Preserve zeros outside the visible prefix at both reduction levels.
        for (U h=0; h<8; ++h)
            WholeReduceSum(partial[h*64], prob[h*pitch], 64, blocks, 1, 1, 8);
        v();
        WholeReduceSum(result, partial, 64, 8, 1, 1, 8); v();
        Brcb(broad, result, 1, {1,8}); v();
        for (U h=0; h<8; ++h)
            Div(prob[h*pitch], prob[h*pitch], broad[h*8], 64, blocks, {1,1,0,8,8,0});
        fence<HardEvent::V_MTE3>();
        DataCopy(data, prob, DataCopyParams{8,len,pad,gap});
        fence<HardEvent::MTE3_MTE2>();
    }
}
}
