#pragma once
#include "vector.h"

namespace glm {
// op[1] Q BF16 [N,16,512], [2] compressed KV BF16 [pages,128,512],
// [3] logical indices I32 [N,2056], [4] page ids I32 [slots,op[5]],
// [6] absorbed attention output BF16 [N,16,512].
constexpr U SPARSE_TILE = 32, SPARSE_DIM = 512, SPARSE_HEADS = 16;
constexpr U SPARSE_PITCH = 2056;

// Only the live indices are dereferenced. Coalesce full pools without
// assuming that adjacent logical pages have adjacent physical addresses.
DEV bool sparse_gather(Ptr kv, IP pages, U stride, LocalTensor<I> positions,
                       U end, U n, U& cached, I& page) {
    auto raw = bf();
    for (U i = 0; i < n;) {
        U pos = positions.GetValue(i);
        U logical = pos / 128;
        if (pos >= end || logical >= stride) return false;
        if (logical != cached) {
            flush(pages + logical);
            page = pages[logical];
            if (page < 0) return false;
            cached = logical;
        }
        U run = 1;
        if (i+4 <= n && pos%4 == 0 && pos+4 <= end &&
            U(positions.GetValue(i+1)) == pos+1 &&
            U(positions.GetValue(i+2)) == pos+2 &&
            U(positions.GetValue(i+3)) == pos+3) run = 4;
        L offset = (L(page)*128 + pos%128)*SPARSE_DIM;
        DataCopy(raw[i*SPARSE_DIM], gm(kv + offset), run*SPARSE_DIM);
        i += run;
    }
    return true;
}

DEV void sparse_logits(F scores, F q, F kv, F tmp, U n) {
    // Each repeat spans one 64-element slice of a 512-element row.
    for (U d = 0; d < SPARSE_DIM; d += 64)
        Mul(tmp[d], kv[d], q[d], 64, n, {1,1,1,64,64,0});
    v();
    for (U step = SPARSE_DIM/2; step >= 64; step /= 2) {
        for (U d = 0; d < step; d += 64)
            Add(tmp[d], tmp[d], tmp[step+d], 64, n, {1,1,1,64,64,64});
        v();
    }
    WholeReduceSum(scores, tmp, 64, n, 1, 1, 64); v();
    Muls(scores, scores, 1.f/16.f, n); v();
}

DEV void sparse_tile(U h, U n, bool first) {
    auto kv = f(), tmp = f(16384);
    auto q = f(32768 + h*SPARSE_DIM), acc = f(34816 + h*SPARSE_DIM);
    auto scores = f(38920), broad = f(38960), state = f(39216);
    Duplicate(scores, 0.f, 40); v();
    sparse_logits(scores, q, kv, tmp, n);
    // The next KV tile can occupy the entire 32 KiB BF16 staging area.
    auto top = f(39232), scratch = f(39360);
    ReduceMax(top, scores, scratch, n);
    float peak = scalar(top);
    if (!first) {
        float old = state.GetValue(h);
        if (old > peak) peak = old;
        // Append one exponent for rescaling the preceding blocks.
        scores.SetValue(n, old);
        fence<HardEvent::S_V>();
    }
    U width = first ? n : n+1;
    Adds(scores, scores, -peak, width); v();
    Exp(scores, scores, width); v();
    ReduceSum(top, scores, scratch, n);
    float denom = scalar(top);
    if (!first) {
        float alpha = scores.GetValue(n);
        denom += alpha * state.GetValue(h+4);
        Muls(acc, acc, alpha, SPARSE_DIM); v();
    }
    state.SetValue(h, peak);
    state.SetValue(h+4, denom);

    Brcb(broad, scores, (n+7)/8, {1,8}); v();
    for (U d = 0; d < SPARSE_DIM; d += 64)
        Mul(tmp[d], kv[d], broad, 64, n, {1,1,0,64,64,1});
    v();
    // Retain the middle term of odd-sized blocks in the lower half.
    for (U left = n; left > 1;) {
        U split = (left + 1)/2;
        Add(tmp, tmp, tmp[split*SPARSE_DIM], (left-split)*SPARSE_DIM); v();
        left = split;
    }
    if (first) Muls(acc, tmp, 1.f, SPARSE_DIM);
    else Add(acc, acc, tmp, SPARSE_DIM);
    v();
}

// All four heads share a 32-key tile. Keep the running peak on the
// vector pipe, and leave the FP32 denominator FMA on the scalar pipe.
FUNC void sparse_four(U start, bool last) {
    auto scores=f(38920), kv=f(), tmp=f(16384);
    const U bank=(start/32)%2;
    auto peak=f(39048+bank*8), old=f(39048+(1-bank)*8);
    auto alpha=f(39064), sums=f(39072);
    auto high=f(39080), scale=f(39144), state=f(39216), weights=f(39360);
    for (U h=0;h<4;++h)
        sparse_logits(scores[h*32],f(32768+h*512),kv,tmp,32);
    WholeReduceMax(peak,scores,32,4,1,1,4,ReduceOrder::ORDER_ONLY_VALUE); v();
    if (start) {
        Max(peak,peak,old,4); v();
        Sub(alpha,old,peak,4); v();
        Exp(alpha,alpha,4); v();
        Brcb(scale,alpha,1,{1,8});
    }
    Brcb(high,peak,1,{1,8}); v();
    Sub(scores,scores,high,32,4,{1,1,0,4,4,1}); v();
    Exp(scores,scores,128); v();
    WholeReduceSum(sums,scores,32,4,1,1,4);
    SetFlag<HardEvent::V_S>(0);
    Brcb(weights,scores,16,{1,8}); v();
    for (U h=0;h<4;++h) {
        auto acc=f(34816+h*512);
        if (start) Mul(acc,acc,scale[h*8],64,8,{1,1,0,8,8,0});
        for (U d=0;d<512;d+=64)
            Mul(tmp[d],kv[d],weights[h*256],64,32,{1,1,0,64,64,1});
        v();
        for (U step=16;step;step/=2) {
            Add(tmp,tmp,tmp[step*512],step*512); v();
        }
        if (start) Add(acc,acc,tmp,512);
        else Muls(acc,tmp,1.f,512);
        v();
    }
    WaitFlag<HardEvent::V_S>(0);
    for (U h=0;h<4;++h) {
        float denom=sums.GetValue(h);
        if (start) denom+=alpha.GetValue(h)*state.GetValue(h+4);
        state.SetValue(h+4,denom);
        if (last) state.SetValue(h,peak.GetValue(h));
    }
}

template<U Heads>
DEV void sparse_group(Op op, U row, U job, IP req) {
    constexpr U width = SPARSE_DIM * Heads;
    U end = req[2] + row - req[0] + 1;
    U live = end < 2048 ? end : 2048 + end%4;
    U offset = job*width;
    Ptr dst = (Ptr)op[6] + offset;
    U stride = op[5], cached = stride;
    IP pages = (IP)op[4] + L(req[3])*stride;
    I page = -1;
    auto positions = f(36864).ReinterpretCast<I>();
    load(f(32768), (Ptr)op[1] + offset, width);
    DataCopy(positions, gm((IP)op[3] + row*SPARSE_PITCH), (live+7)/8*8);
    fence<HardEvent::MTE2_S>();
    const bool grouped=Heads==4 && op[7] && (op[7]==2 || req[2]>=2047) && req[1]>=128;
    U n = live < SPARSE_TILE ? live : SPARSE_TILE;
    bool valid = sparse_gather((Ptr)op[2], pages, stride, positions, end, n, cached, page);
    for (U start = 0; valid && start < live; start += SPARSE_TILE) {
        fence<HardEvent::MTE2_V>();
        Cast(f(), bf(), RoundMode::CAST_NONE, n*SPARSE_DIM); v();
        fence<HardEvent::V_MTE2>();
        U next = start+n;
        U tail = live-next < SPARSE_TILE ? live-next : SPARSE_TILE;
        if (tail) {
            valid = sparse_gather((Ptr)op[2], pages, stride, positions[next], end, tail, cached, page);
            if (!valid) break;
        }
        if (grouped && n==SPARSE_TILE) sparse_four(start,tail<SPARSE_TILE);
        else for (U h = 0; h < Heads; ++h) sparse_tile(h, n, start == 0);
        n = tail;
    }
    if (!valid) {
        // Drain partial gathers before replacing their buffer with NaNs.
        wait();
        Duplicate(bf().ReinterpretCast<uint16_t>(), uint16_t(0x7fc0), width);
        fence<HardEvent::V_MTE3>();
        DataCopy(gm(dst), bf(), width);
        wait();
        return;
    }
    auto state = f(39216);
    for (U h = 0; h < Heads; ++h) {
        auto acc = f(34816 + h*SPARSE_DIM);
        Muls(acc, acc, 1.f / state.GetValue(h+4), SPARSE_DIM);
    }
    v();
    store(dst, f(34816), width);
    wait();
}

template<U Heads>
DEV void sparse_rows(Op op, U rows, U id, IP requests, U count, U first, U skip) {
    constexpr U groups = SPARSE_HEADS / Heads;
    U request = first;
    for (U job = (first+skip)*groups + id; job < rows*groups; job += AIV) {
        U row = job/groups;
        while (request+1 < count && row >= U(requests[(request+1)*8])) ++request;
        sparse_group<Heads>(op, row, job, requests + request*8);
    }
}

FUNC void sparse(Op op, U rows, U id, IP requests, U count, U first, U skip) {
    // Up to two rows fit all heads in one wave without splitting a reduction.
    if (rows-first-skip <= 2) sparse_rows<1>(op, rows, id, requests, count, first, skip);
    else sparse_rows<4>(op, rows, id, requests, count, first, skip);
}
}
