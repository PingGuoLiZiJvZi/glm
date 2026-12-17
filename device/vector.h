#pragma once
#include "common.h"

namespace glm {
using F = LocalTensor<float>;
using B = LocalTensor<BF>;
// Indices in FP32 elements. Reserve the top 32 KiB for DMA staging and
// reduction scratch. Each operator reuses UB once its last DMA completes.
DEV F f(U offset = 0) { return F(TPosition::VECCALC, offset * 4, 49152 - offset); }
DEV B bf(U offset = 40960) { return B(TPosition::VECCALC, offset * 4, 98304 - offset * 2); }
DEV void v() { PipeBarrier<PIPE_V>(); }
DEV void wait() { PipeBarrier<PIPE_ALL>(); }
template<HardEvent event> DEV void fence() { SetFlag<event>(0); WaitFlag<event>(0); }
DEV void flush(IP ptr) { dcci(ptr, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT); }
DEV void load(F dst, Ptr p, U n) {
    auto t = bf();
    DataCopy(t, gm(p), n);
    fence<HardEvent::MTE2_V>();
    Cast(dst, t, RoundMode::CAST_NONE, n);
    fence<HardEvent::V_MTE2>();
    v();
}
DEV void store(Ptr p, F x, U n) {
    auto t = bf();
    Cast(t, x, RoundMode::CAST_RINT, n);
    fence<HardEvent::V_MTE3>();
    auto y = gm(p);
    DataCopy(y, t, n);
    fence<HardEvent::MTE3_V>();
    fence<HardEvent::MTE3_MTE2>();
}
DEV void round_bf(F x, U n) {
    auto t = bf();
    Cast(t, x, RoundMode::CAST_RINT, n); v();
    Cast(x, t, RoundMode::CAST_NONE, n); v();
    fence<HardEvent::V_MTE2>();
}
DEV float scalar(F x) {
    fence<HardEvent::V_S>();
    return x.GetValue(0);
}
DEV float sum(F x, U n) {
    auto y = f(48000);
    ReduceSum(y, x, f(46080), n);
    return scalar(y);
}
DEV void sigmoid(F dst, F x, U n) {
    Muls(dst, x, -1.f, n); v();
    Exp(dst, dst, n); v();
    Adds(dst, dst, 1.f, n); v();
    Duplicate(f(32768), 1.f, n); v();
    Div(dst, f(32768), dst, n); v();
}
}
