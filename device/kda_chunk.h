#pragma once
#include "kda.h"

namespace glm {
namespace chunk {
using Tile = LocalTensor<float>;
constexpr U STRIPE = 80;
constexpr U S = 128*128, Z = 128*16, EYE = 16*16;
constexpr U D = 0, W = S, UT = W+Z, E = UT+Z, C = E+Z, A = C+Z;
constexpr U PACK = A+EYE, Z_BASE = 2*S, I_BASE = Z_BASE+Z, B_BASE = I_BASE+EYE;
constexpr U GAP = S-1024, SMALL = PACK-GAP;
constexpr U WORDS = B_BASE+2*PACK, SLOT = 128*64;
static_assert(WORDS*4 == 331*1024, "unexpected L1 footprint");

DEV void load_nz(Tile dst, FP src, U rows, U cols) {
    Nd2NzParams nd{};
    nd.ndNum = 1;
    nd.nValue = nd.dstNzC0Stride = rows;
    nd.dValue = nd.srcDValue = cols;
    nd.dstNzNStride = nd.dstNzMatrixStride = 1;
    DataCopy(dst, gm(src), nd);
}

DEV void coefficients(Tile l1, FP p, U slot) {
    Tile dst = l1[B_BASE + slot*PACK];
    DataCopy(dst[D], gm(p), DataCopyParams{16,8,0,128});
    load_nz(dst[W], p+(W-GAP), 16, 128);
    load_nz(dst[UT], p+(UT-GAP), 128, 16);
    load_nz(dst[E], p+(E-GAP), 128, 16);
    load_nz(dst[C], p+(C-GAP), 16, 128);
    load_nz(dst[A], p+(A-GAP), 16, 16);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
}

// L1 has the same [k/8, rows, 8] layout for both operands. The current
// state and Z can therefore serve as the left operand and later as right.
template<U M, U N, U K, bool Init>
DEV void part(Tile a, Tile b, Tile acc, U h) {
    Tile a0(TPosition::A2, 0, 2*SLOT), b0(TPosition::B2, 0, 2*SLOT);
    LoadData2DParams ap{}, bp{};
    ap.repeatTimes = K/8;
    ap.srcStride = M/16;
    bp.repeatTimes = N*K/128;
    bp.srcStride = 1;
    WaitFlag<HardEvent::M_MTE1>(h);
    for (U r=0; r<M; r+=16) LoadData(a0[h*SLOT+r*K], a[r*8], ap);
    LoadData(b0[h*SLOT], b, bp);
    SetFlag<HardEvent::MTE1_M>(h);
    MmadParams mm{};
    mm.m = M;
    mm.n = N;
    mm.k = K;
    mm.cmatrixInitVal = Init;
    WaitFlag<HardEvent::MTE1_M>(h);
    if constexpr (Init) WaitFlag<HardEvent::FIX_M>(0);
    Mmad(acc, a0[h*SLOT], b0[h*SLOT], mm);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(h);
}

template<U M, U N>
DEV void main_k(Tile a, Tile b, Tile acc, U first) {
    part<M,N,64,true>(a, b, acc, first);
    part<M,N,64,false>(a[M*64], b[N*64], acc, 1-first);
}

template<class T>
DEV void save(__gm__ T* dst, Tile acc, U m, U n, U stride) {
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsV220 fix(n, m, m, stride, false);
    if constexpr (sizeof(T) == 2) fix.quantPre = QuantMode_t::F322BF16;
    auto y = gm(dst);
    Fixpipe<T, float, CFG_ROW_MAJOR>(y, acc, fix);
    SetFlag<HardEvent::FIX_M>(0);
}

DEV void reload(Tile dst, FP src, U cols, U flag) {
    SetFlag<HardEvent::FIX_MTE2>(0);
    WaitFlag<HardEvent::FIX_MTE2>(0);
    load_nz(dst, src, 128, cols);
    SetFlag<HardEvent::MTE2_MTE1>(flag);
}

// Per-head state is carried between 16-row blocks in GM. The previous
// state remains in L1 until both its correction and output are complete.
FUNC void advance(Op op, IP req, U start, U rows, U bank) {
    const U head = GetBlockIdx();
    if (head >= 16) return;
    const U chunks = rows/16;
    FP state = (FP)op[9]+(req[3]*16+head)*S;
    FP pack = (FP)op[12] + (bank*STRIPE+head)*SMALL;
    Tile la(TPosition::A1, 0, WORDS);
    Tile lb(TPosition::B1, 0, WORDS);
    Tile acc(TPosition::CO1, 0, S);
    SetHF32Mode(false);
    load_nz(lb[I_BASE], (FP)op[14], 16, 16);
    load_nz(la, (start || req[2]) ? state : (FP)op[15], 128, 128);
    SetFlag<HardEvent::MTE2_MTE1>(2);
    if (!start) {
        // Both diagonal slots persist across the 80-row handshakes.
        for (U j=0;j<2;++j)
            load_nz(lb[B_BASE+j*PACK], (FP)op[15], 128, 128);
        PipeBarrier<PIPE_MTE2>();
    }
    coefficients(lb, pack, 0);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);

    for (U i=0; i<chunks; ++i) {
        const U slot = i%2, s = slot*S, b = B_BASE+slot*PACK;
        FP z = (FP)op[11]+head*Z, next = state;
        WaitFlag<HardEvent::MTE2_MTE1>(2);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);

        // Zt = S (-W)^T + Ut I. Its FP32 write is consumed by this AIC.
        main_k<128,16>(la[s], lb[b+W], acc, 0);
        part<128,16,16,false>(la[b+UT], lb[I_BASE], acc, 0);
        save(z, acc, 128, 16, 16);
        reload(la[Z_BASE], z, 16, 3);
        if (i+1 < chunks) {
            if (i) WaitFlag<HardEvent::MTE1_MTE2>(1-slot);
            coefficients(lb, pack+(i+1)*16*SMALL, 1-slot);
        }

        // S' = S D + Zt E^T. The first K128 can overlap the Z reload.
        main_k<128,128>(la[s], lb[b+D], acc, 1);
        WaitFlag<HardEvent::MTE2_MTE1>(3);
        part<128,128,16,false>(la[Z_BASE], lb[b+E], acc, 1);
        save(next, acc, 128, 128, 128);
        if (i+1 < chunks) reload(la[(1-slot)*S], next, 128, 2);

        // The old S remains valid for Y while the new S enters the other slot.
        main_k<16,128>(la[b+C], lb[s], acc, 0);
        part<16,128,16,false>(la[b+A], lb[Z_BASE], acc, 0);
        if (i+2 < chunks) SetFlag<HardEvent::MTE1_MTE2>(slot);
        const U offset = (req[0]+start+i*16)*2048+head*128;
        save((Ptr)op[10]+offset, acc, 16, 128, 2048);
    }
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}
constexpr U PREP = 8448;
constexpr U TRANSPOSE = 27648;

// Words 1..10 retain op12 semantics. Extra buffers are shared between
// layers. [11] Z, [12] two banks of coefficients, [13] gather indices,
// [14] identity, [15] a zero initial state shared by the 16 readers.
// [17] enables PP1 read-ahead. Bias and A_log sit beyond the transpose
// indices and below the BF16 staging area during the coefficient sweep.
DEV void read_inputs(Op op, IP req, U first, U head) {
    const U col=head*128;
    auto raw=bf();
    auto bias=f(33792), alog=f(33920);
    kda_load_tile<16>(op,raw,req[0]+first,col,16);
    if (first) {
        kda_load_rows(raw[8448],(Ptr)op[1]+(req[0]+first-3)*KDA_IN+col,3);
    } else if (req[2]) {
        DataCopy(raw[8448],gm((Ptr)op[8]+req[3]*18432+col),DataCopyParams{9,8,120,0});
    }
    DataCopy(raw[9600],gm((Ptr)op[4]+col),DataCopyParams{12,8,120,0});
    DataCopy(bias,gm((FP)op[6]+col),128);
    DataCopy(alog,gm((FP)op[5]),16);
}

DEV void prepare(Op op, IP req, U first, U head, bool prefetch) {
    auto qkv = f(), decay = f(6144), beta = f(8192);
    auto window = f(8448), weight = f(15744), acc = f(17280);
    auto bias=f(33792), alog=f(33920), norms=f(23568);
    auto raw=bf();
    if (!prefetch) read_inputs(op,req,first,head);
    fence<HardEvent::MTE2_V>();
    if (!first && !req[2]) Duplicate(window,0.f,1152);
    else Cast(window,raw[8448],RoundMode::CAST_NONE,1152);
    Cast(window[1152],raw,RoundMode::CAST_NONE,6144);
    Cast(weight,raw[9600],RoundMode::CAST_NONE,1536);
    Cast(decay,raw[6144],RoundMode::CAST_NONE,2048);
    Cast(beta,raw[8192],RoundMode::CAST_NONE,256);
    Exp(alog,alog,16); v();
    float scale = scalar(alog[head]);
    if (prefetch) {
        for (U d=0; d<384; d+=64)
            Mul(acc[d],window[d],weight[d],64,16,{1,1,1,48,48,0});
        v();
        for (U t=1; t<4; ++t) {
            for (U d=0; d<384; d+=64)
                MulAddDst(acc[d],window[t*384+d],weight[t*384+d],64,16,{1,1,1,48,48,0});
            v();
        }
    } else {
        for (U i=0; i<16; ++i) Mul(acc[i*384],window[i*384],weight,384);
        v();
        for (U t=1; t<4; ++t) {
            for (U i=0; i<16; ++i)
                MulAddDst(acc[i*384],window[(i+t)*384],weight[t*384],384);
            v();
        }
    }
    Silu(qkv,acc,6144); v();
    round_bf(qkv,6144);
    Mul(acc,qkv,qkv,6144); v();
    Add(acc[64],acc,acc[64],64,48,{1,1,1,16,16,16}); v();
    WholeReduceSum(norms,acc[64],64,48,1,1,16); v();
    Sqrt(norms,norms,48); v();
    for (U d=0; d<128; d+=64)
        Add(decay[d],decay[d],bias[d],64,16,{1,1,1,16,16,0});
    v();
    Muls(decay,decay,scale,2048); v();
    sigmoid(decay,decay,2048);
    Muls(decay,decay,-5.f,2048); v();
    Exp(decay,decay,2048); v();
    sigmoid(beta,beta,256);
    fence<HardEvent::V_S>();
    for (U i=0; i<16; ++i) {
        auto q = qkv[i*384], k = qkv[i*384+128];
        float nq = norms.GetValue(i*3), nk = norms.GetValue(i*3+1);
        Muls(q,q,nq == 0.f ? 0.f : 1.f/nq,128);
        Muls(k,k,nk == 0.f ? 0.f : 1.f/nk,128);
    }
    v();
    if (prefetch) {
        for (U d=0;d<128;d+=64)
            Muls(qkv[d],qkv[d],0.08838834764831845f,64,16,{1,1,48,48});
    } else {
        for (U i=0; i<16; ++i)
            Muls(qkv[i*384],qkv[i*384],0.08838834764831845f,128);
    }
    v();
}

DEV void forward(Op op, U job) {
    auto qkv=f(), decay=f(6144), beta=f(8192);
    auto r=f(PREP), uw=f(10496), tmp=f(W), key=f(W+2048);
    auto a=f(A), c=f(C), p=f(PACK), broad=f(PACK+128), l=f(PACK+256);
    Duplicate(p,1.f,128);
    Duplicate(a,0.f,256); v();
    fence<HardEvent::V_S>();
    for (U i=0; i<16; ++i) {
        float b = beta.GetValue(i*16+job%16);
        auto q=qkv[i*384], k=qkv[i*384+128], value=qkv[i*384+256];
        // Only older R rows are attenuated. No inverse decay is evaluated.
        Mul(p,p,decay[i*128],128);
        if (i) {
            for (U d=0; d<128; d+=64)
                Mul(r[d],r[d],decay[i*128+d],64,i,{1,1,1,16,16,0});
        }
        Muls(r[i*128],k,1.f,128);
        Muls(uw[i*256],value,1.f,128); v();
        Mul(c[i*128],p,q,128);
        Mul(uw[i*256+128],p,k,128);
        for (U d=0; d<128; d+=64) {
            Mul(tmp[d],r[d],q[d],64,i+1,{1,1,1,16,16,0});
            if (i) Mul(key[d],r[d],k[d],64,i,{1,1,1,16,16,0});
        }
        v();
        Add(tmp[64],tmp,tmp[64],64,i+1,{1,1,1,16,16,16});
        if (i) Add(key[64],key,key[64],64,i,{1,1,1,16,16,16});
        v();
        WholeReduceSum(a[i*16],tmp[64],64,i+1,1,1,16);
        if (i) {
            WholeReduceSum(l,key[64],64,i,1,1,16); v();
            Brcb(broad,l,(i+7)/8,{1,8}); v();
            for (U d=0; d<256; d+=64)
                Mul(tmp[d],uw[d],broad,64,i,{1,1,0,32,32,1});
            v();
            for (U left=i; left>1;) {
                U halfRows=(left+1)/2;
                Add(tmp,tmp,tmp[halfRows*256],(left-halfRows)*256); v();
                left=halfRows;
            }
            Sub(uw[i*256],uw[i*256],tmp,256); v();
        }
        Muls(uw[i*256],uw[i*256],b,256); v();
    }

    // C and A already occupy their packed positions. Transform the
    // remaining three small matrices before reusing R/U/W for the diagonal.
    auto map=f(TRANSPOSE).ReinterpretCast<U>();
    Gather(f(UT),uw,map,0U,2048);
    Gather(f(E),r,map[2048],0U,2048);
    for (U i=0; i<16; ++i) Muls(f(W+i*128),uw[i*256+128],-1.f,128);
    v();
    Duplicate(broad,0.f,8); v();
    Gather(f(GAP),p,map[4096],0U,1024);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm((FP)op[12]+job*SMALL),f(GAP),SMALL);
    wait();
}


// Each head reads its own old state before overwriting it. The 4 unused
// AICs participate in both handshake directions, just like the active 16.
FUNC void consume(Op op, U rows, IP req) {
    for (U start=0; start<rows; start+=STRIPE) {
        U n=rows-start<STRIPE ? rows-start : STRIPE;
        CrossCoreWaitFlag(5);
        advance(op,req,start,n,start/STRIPE%2);
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<2,PIPE_FIX>(7);
    }
}

FUNC void produce(Op op, U rows, IP requests, U count, U id) {
    IP req=requests+(count-1)*8;
    const U decode=count-1;
    DataCopy(f(TRANSPOSE).ReinterpretCast<U>(),gm((__gm__ U*)op[13]),5120);
    fence<HardEvent::MTE2_V>();
    const bool prefetch=op[17];
    static_assert(STRIPE%AIV==0 && STRIPE%16==0, "KDA work must align with the next stripe");
    if (prefetch && id<rows) read_inputs(op,req,id/16*16,id%16);
    for (U start=0; start<rows; start+=STRIPE) {
        U n=rows-start<STRIPE ? rows-start : STRIPE;
        U bank=start/STRIPE%2;
        for (U job=id;job<n;job+=AIV) {
            prepare(op,req,start+job/16*16,job%16,prefetch);
            // The coefficient sweep does not use the raw staging area.
            U next=start+job+AIV;
            if (prefetch && next<rows) {
                fence<HardEvent::V_MTE2>();
                read_inputs(op,req,next/16*16,next%16);
            }
            forward(op,bank*STRIPE+job);
        }
        // While producing i, Cube may still read i-1. Joining its flag
        // here completes every i-1 read before i+1 reuses the bank.
        if (start) CrossCoreWaitFlag(7);
        SyncAll<true>();
        CrossCoreSetFlag<2,PIPE_MTE3>(5);
    }
    // Last bank released: the transpose table in UB is now dead. Each
    // leading single-step request owns an independent output and state.
    for (U i=id;i<decode*16;i+=AIV)
        kda_head<128>(op,requests+i/16*8,i%16,0);
    if (id<16) kda_commit_taps(op,req,id);
    CrossCoreWaitFlag(7);
    SyncAll<true>();
    // Both halves of VK are complete before the last 1..15 steps.
    if (rows < U(req[1])) {
        if (id < 32) kda_head<64>(op,req,id/2,(id%2)*64,rows);
        SyncAll<true>();
    }
    kda_norm_rows(op,req[1],id,decode);
}
}
}
