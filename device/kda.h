#pragma once
#include "vector.h"

namespace glm {
// op[1] BF16 [N,6416] packed Q,K,V,beta,f_a,g_a
//   [2,3] BF16 f_b, g_b [N,2048]   [4] BF16 filters [4,3,16,128]
//   [5,6] FP32 A_log [16], dt_bias [16,128]   [7] BF16 gamma [128]
//   [8] BF16 [slot,time=3,QKV=3,16,128]   [9] FP32 [slot,16,V=128,K=128]
//   [10] BF16 [N,2048] output to TP projection
constexpr U KDA_IN = 6416, KDA_WIDTH = 2048;

template<U R, bool Finish = true> DEV void kda_dot(F dst, F state, F key, F tmp) {
    for (U d = 0; d < 128; d += 64)
        Mul(tmp[d], state[d], key[d], 64, R, {1,1,1,16,16,0});
    v();
    Add(tmp[64], tmp, tmp[64], 64, R, {1,1,1,16,16,16}); v();
    WholeReduceSum(dst, tmp[64], 64, R, 1, 1, 16);
    if constexpr (Finish) v();
}

template<U R> DEV void kda_decay(F state, F decay) {
    for (U d=0; d<128; d+=64)
        Mul(state[d], state[d], decay[d], 64, R, {1,1,1,16,16,0});
}

DEV void kda_norm(F x, F gate, F gamma, F tmp, Ptr dst) {
    auto a = f(48000);
    Mul(tmp, x, x, 128); v();
    ReduceSum(a, tmp, f(46080), 128); v();
    Muls(a, a, 1.f/128.f, 1); v();
    Adds(a, a, 1.e-5f, 1); v();
    Sqrt(a, a, 1); v();
    Muls(x, x, 1.f/scalar(a), 128); v();
    Mul(x, x, gamma, 128); v();
    sigmoid(gate, gate, 128);
    Mul(x, x, gate, 128); v();
    store(dst, x, 128);
}

// Gather one head of Q,K,V from a run of rows into [n,3,128].
DEV void kda_load_rows(B raw, Ptr src, U n) {
    for (U s = 0; s < 3; ++s)
        DataCopy(raw[s*128], gm(src + s*KDA_WIDTH),
                 DataCopyParams{uint16_t(n),8,(KDA_IN-128)/16,16});
}

template<U T> DEV void kda_load_tile(Op op, B raw, U row, U col, U n) {
    Ptr x = (Ptr)op[1] + row*KDA_IN;
    kda_load_rows(raw, x+col, n);
    DataCopy(raw[T*384], gm((Ptr)op[2]+row*KDA_WIDTH+col),
             DataCopyParams{uint16_t(n),8,120,0});
    DataCopy(raw[T*512], gm(x+6144), DataCopyParams{uint16_t(n),1,(KDA_IN-16)/16,0});
}

// The short decode graph binds QKV immediately to op12. Each head has one
// owner and keeps its state at the regular R=128 offsets until flag 7.
FUNC void kda_inputs(Op op, IP requests, U count, U id) {
    if (id>=count*16) return;
    IP req=requests+(id/16)*8;
    if (!req[2]) return;
    constexpr U base=33792, win=base+2880;
    U slot=req[3],head=id%16,col=head*128;
    auto raw=bf();
    DataCopy(f(),gm((FP)op[9]+slot*262144+head*16384),16384);
    DataCopy(raw,gm((Ptr)op[4]+col),DataCopyParams{12,8,120,0});
    DataCopy(f(base+1536),gm((FP)op[6]+col),128);
    DataCopy(f(base+1664),gm((FP)op[5]),16);
    DataCopy(raw[1536],gm((Ptr)op[8]+slot*18432+col),DataCopyParams{9,8,120,0});
    fence<HardEvent::MTE2_V>();
    Cast(f(base),raw,RoundMode::CAST_NONE,1536);
    Cast(f(win),raw[1536],RoundMode::CAST_NONE,1152);
    Exp(f(base+1664),f(base+1664),16); v();
    fence<HardEvent::V_MTE2>();
}

// R=128 handles an entire head on single-step requests. R=64 owns a
// disjoint V slice through all time tiles, with its own copy of Q and K.
template<U R> DEV void kda_head(Op op, IP req, U head, U first_v, U skip=0) {
    constexpr U T = R == 128 ? 1 : 8;
    constexpr U base = R == 128 ? 33792 : 16384;
    constexpr U win = base + 2880, mix = win + (3+T)*384;
    constexpr U fg = mix + 2*T*384, aux = fg + T*144;
    auto state = f(), tmp = f(R*128), weight = f(base);
    auto bias = f(base+1536), alog = f(base+1664);
    auto broad = f(base+1728), delta = f(base+2752);
    auto window = f(win), qkv = f(mix), acc = f(mix+T*384);
    auto decay = f(fg), beta = f(fg+T*128), norms = f(aux);
    auto raw = bf(), outputs = bf(44032);
    U start = req[0]+skip, length = req[1]-skip, history = req[2]+skip, slot = req[3];
    U col = head * 128;
    Ptr conv = (Ptr)op[8] + slot*18432 + col;
    FP vk = (FP)op[9] + slot*262144 + head*16384 + first_v*128;
    const bool staged=R==128 && history && op[16];
    if (!staged) {
        DataCopy(raw, gm((Ptr)op[4]+col), DataCopyParams{12,8,120,0});
        DataCopy(bias, gm((FP)op[6]+col), 128);
        DataCopy(alog, gm((FP)op[5]), 16);
        if (history) {
            // A final partial block has at least three preceding projection rows.
            if (skip) kda_load_rows(raw[1536], (Ptr)op[1]+(start-3)*KDA_IN+col, 3);
            else DataCopy(raw[1536], gm(conv), DataCopyParams{9,8,120,0});
            DataCopy(state, gm(vk), R*128);
        }
    }
    if constexpr (R == 128) {
        // Read single-step operands into disjoint UB ranges in one round.
        kda_load_tile<1>(op,raw[2688],start,col,1);
        DataCopy(raw[3216],gm((Ptr)op[7]),128);
        DataCopy(raw[3344],gm((Ptr)op[3]+start*KDA_WIDTH+col),128);
    }
    fence<HardEvent::MTE2_V>();
    if constexpr (R == 128) {
        Cast(window[1152],raw[2688],RoundMode::CAST_NONE,384);
        Cast(decay,raw[3072],RoundMode::CAST_NONE,128);
        Cast(beta,raw[3200],RoundMode::CAST_NONE,16);
        Cast(f(aux+64),raw[3216],RoundMode::CAST_NONE,128);
        Cast(f(aux+192),raw[3344],RoundMode::CAST_NONE,128);
    }
    if (!staged) {
        Cast(weight, raw, RoundMode::CAST_NONE, 1536);
        if (history) {
            Cast(window, raw[1536], RoundMode::CAST_NONE, 1152);
        } else {
            Duplicate(window, 0.f, 1152);
            Duplicate(state, 0.f, R*128);
        }
        Exp(alog, alog, 16); v();
    }
    float a = scalar(alog[head]);
    fence<HardEvent::V_MTE2>();
    for (U off=0; off<length; off+=T) {
        U n = length-off < T ? length-off : T;
        U row = start + off;
        if constexpr (R == 64) {
            if (!off) kda_load_tile<T>(op, raw, row, col, n);
            fence<HardEvent::MTE2_V>();
            Cast(window[1152], raw, RoundMode::CAST_NONE, n*384);
            Cast(decay, raw[T*384], RoundMode::CAST_NONE, n*128);
            Cast(beta, raw[T*512], RoundMode::CAST_NONE, n*16); v();
        }
        // Causal convolution in tap order. The oldest input uses tap 0.
        for (U r=0; r<n; ++r) Mul(acc[r*384], window[r*384], weight, 384);
        v();
        for (U t=1; t<4; ++t) {
            for (U r=0; r<n; ++r)
                MulAddDst(acc[r*384], window[(r+t)*384], weight[t*384], 384);
            v();
        }
        Silu(qkv, acc, n*384); v();
        round_bf(qkv, n*384);
        // round_bf releases raw with V_MTE2. The output DMA uses a separate
        // UB range and the next tile's Cast still waits for MTE2_V.
        if (R == 64 && off+n < length) {
            U left = length-off-n;
            kda_load_tile<T>(op, raw, row+n, col, left < T ? left : T);
        }
        // GLM uses unit Q/K, preserving zero vectors, and bounded decay.
        Mul(acc, qkv, qkv, n*384); v();
        Add(acc[64], acc, acc[64], 64, 3*n, {1,1,1,16,16,16}); v();
        WholeReduceSum(norms, acc[64], 64, 3*n, 1, 1, 16); v();
        Sqrt(norms, norms, 3*n); v();
        for (U d=0; d<128; d+=64)
            Add(decay[d], decay[d], bias[d], 64, n, {1,1,1,16,16,0});
        v();
        Muls(decay, decay, a, n*128); v();
        sigmoid(decay, decay, n*128);
        Muls(decay, decay, -5.f, n*128); v();
        Exp(decay, decay, n*128); v();
        sigmoid(beta, beta, n*16);
        fence<HardEvent::V_S>();
        for (U r=0; r<n; ++r) {
            auto q = qkv[r*384], k = qkv[r*384+128], value = qkv[r*384+256+first_v];
            if constexpr (R == 64) kda_decay<R>(state, decay[128*r]);
            float nq = norms.GetValue(3*r), nk = norms.GetValue(3*r+1);
            float b = beta.GetValue(16*r+head);
            Muls(q, q, nq == 0.f ? 0.f : 1.f/nq, 128);
            Muls(k, k, nk == 0.f ? 0.f : 1.f/nk, 128); v();
            Muls(q, q, 0.08838834764831845f, 128);
            if constexpr (R == 128) {
                v();
                kda_decay<R>(state, decay[128*r]); v();
            }
            kda_dot<R>(delta, state, k, tmp);
            Sub(delta, value, delta, R); v();
            Muls(delta, delta, b, R); v();
            Brcb(broad, delta, R/8, {1,8}); v();
            if constexpr (R==64) {
                for (U d=0; d<128; d+=64)
                    MulAddDst(state[d], k[d], broad, 64, R, {1,1,0,16,0,1});
                v();
            } else {
                for (U d=0; d<128; d+=64)
                    Mul(tmp[d], k[d], broad, 64, R, {1,1,0,16,0,1});
                v();
                Add(state, state, tmp, R*128); v();
            }
            if (R == 128) {
                kda_dot<R>(delta, state, q, tmp);
                // State is now read-only. Drain its write with output and tap history.
                fence<HardEvent::V_MTE3>();
                DataCopy(gm(vk),state,128*128);
                round_bf(delta, 128);
                auto gamma = f(aux+64), gate = f(aux+192);
                kda_norm(delta, gate, gamma, tmp, (Ptr)op[10]+row*KDA_WIDTH+col);
            } else {
                // The next decay touches only state. Its barrier also
                // completes this reduction before tmp is reused for K.
                kda_dot<R, false>(f(aux+64+r*64), state, q, tmp);
            }
        }
        if (R == 128) {
            Cast(raw, window[384], RoundMode::CAST_RINT, 1152);
            fence<HardEvent::V_MTE3>();
            auto dst = gm(conv);
            DataCopy(dst, raw, DataCopyParams{9,8,0,120});
        } else {
            v();
            Cast(outputs, f(aux+64), RoundMode::CAST_RINT, n*64);
            fence<HardEvent::V_MTE3>();
            auto dst = gm((Ptr)op[10]+row*KDA_WIDTH+col+first_v);
            DataCopy(dst, outputs, DataCopyParams{uint16_t(n),4,0,124});
            if (off+n < length) {
                Adds(window, window[T*384], 0.f, 1152); v();
            }
        }
        wait();
    }
    if constexpr (R == 64) {
        DataCopy(gm(vk), state, R*128);
        wait();
    }
}

// The two V workers read identical old taps. Only advance the shared
// window after both are done. Short chunks keep the newest old taps.
DEV void kda_commit_taps(Op op, IP req, U head) {
    U n = req[1] < 3 ? req[1] : 3;
    U keep = 3-n, row = req[0]+req[1]-n, col = head*128;
    Ptr conv = (Ptr)op[8] + req[3]*18432 + col;
    auto raw = bf();
    if (keep && req[2]) {
        DataCopy(raw, gm(conv+n*6144), DataCopyParams{uint16_t(3*keep),8,120,0});
    } else if (keep) {
        Duplicate(f(), 0.f, keep*384); v();
        Cast(raw, f(), RoundMode::CAST_RINT, keep*384);
        fence<HardEvent::V_MTE2>();
    }
    kda_load_rows(raw[keep*384], (Ptr)op[1] + row*KDA_IN + col, n);
    wait();
    auto dst = gm(conv);
    DataCopy(dst, raw, DataCopyParams{9,8,0,120});
    wait();
}

// The two R64 workers have committed both BF16 halves of each head.
// Keep RMS over all 128 elements and the scalar FP32 reciprocal, but
// amortize DMA and vector/scalar synchronization over adjacent heads.
DEV void kda_norm_rows(Op op, U rows, U id, U offset=0) {
    constexpr U B = 64;
    const U first = rows*16*id/AIV, end = rows*16*(id+1)/AIV;
    if (first == end) return;
    auto x = f(), gate = f(8192), squares = f(16384);
    auto gamma = f(24576), left = f(24704), right = f(24768);
    auto raw = bf();
    load(gamma, (Ptr)op[7], 128);
    for (U i = first; i < end; i += B) {
        const U n = end-i < B ? end-i : B;
        const U size = n*128;
        Ptr y = (Ptr)op[10]+(offset*16+i)*128;
        DataCopy(raw, gm(y), size);
        DataCopy(raw[8192], gm((Ptr)op[3]+(offset*16+i)*128), size);
        fence<HardEvent::MTE2_V>();
        Cast(x, raw, RoundMode::CAST_NONE, size);
        Cast(gate, raw[8192], RoundMode::CAST_NONE, size); v();
        Mul(squares, x, x, size); v();
        // RMS sums adjacent pairs before joining the two halves. The
        // recurrent dot does this in the opposite order and cannot be reused.
        WholeReduceSum(left, squares, 64, n, 1, 1, 16);
        WholeReduceSum(right, squares[64], 64, n, 1, 1, 16); v();
        Add(left, left, right, n); v();
        Muls(left, left, 1.f/128.f, n); v();
        Adds(left, left, 1.e-5f, n); v();
        Sqrt(left, left, n);
        fence<HardEvent::V_S>();
        for (U r = 0; r < n; ++r)
            Muls(x[r*128], x[r*128], 1.f/left.GetValue(r), 128);
        v();
        for (U d = 0; d < 128; d += 64)
            Mul(x[d], x[d], gamma[d], 64, n, {1,1,1,16,16,0});
        v();
        sigmoid(gate, gate, size);
        Mul(x, x, gate, size); v();
        store(y, x, size);
    }
}

FUNC void kda(Op op, U rows, U id, IP requests, U count,U first) {
    if ((op[31] && op[31]<=64) || rows == count) {
        for (U i=id; i<count*16; i+=AIV)
            kda_head<128>(op, requests+(i/16)*8, i%16, 0);
        return;
    }
    for (U i=id;i<first*16;i+=AIV)
        kda_head<128>(op,requests+i/16*8,i%16,0);
    for (U i=id+first*32; i<count*32; i+=AIV)
        kda_head<64>(op, requests+(i/32)*8, i/2%16, (i%2)*64);
    SyncAll<true>();
    for (U i=id+first*16; i<count*16; i+=AIV)
        kda_commit_taps(op, requests+(i/16)*8, i%16);
    kda_norm_rows(op, rows-first, id, first);
}
}
