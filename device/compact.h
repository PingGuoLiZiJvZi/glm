#pragma once
#include "common.h"

namespace glm {
// Joint short decode. Prefetch a complete K=4096 panel before the input
// signal. The grouped BF16 result has three distinct destination strides.
template<bool Latent>
FUNC void compact_projection(Op op,U rows) {
    constexpr bool Index=!Latent;
    using T=typename std::conditional<Latent,int8_t,BF>::type;
    using Acc=typename std::conditional<Latent,I,float>::type;
    using TargetType=typename std::conditional<Latent,I,BF>::type;
    constexpr U M=16, PANELS=Index ? 18 : AIC;
    constexpr U K=4096, N=Index ? 16 : 112;
    constexpr U WIDE=8;
    constexpr U BK=Index ? 1024 : Latent ? 256 : 128, AE=BK*M, BE=BK*N;
    static_assert(K*(M+N)*sizeof(T)<=512*1024 && 2*AE*sizeof(T)<=65536 && 2*BE*sizeof(T)<=65536);
    LocalTensor<T> a(TPosition::A1,0,K*M);
    LocalTensor<T> b(TPosition::B1,K*M*sizeof(T),K*N);
    LocalTensor<T> a0(TPosition::A2,0,2*AE);
    LocalTensor<T> b0(TPosition::B2,0,2*BE);
    LocalTensor<Acc> c0(TPosition::CO1,0,M*N);
    const U id=GetBlockIdx();
    const U panel=id;
    const U width=Index ? 16 : (panel<WIDE ? 112 : 96);
    const U col=Index ? panel*16 : panel*96+(panel<WIDE ? panel : WIDE)*16;
    if (id<PANELS) DataCopy(b,gm((__gm__ T*)op[2]+col*K),width*K);
    {
        CrossCoreWaitFlag(5);
        if (id>=PANELS) return;
        Nd2NzParams nd{};
        nd.ndNum=nd.dstNzNStride=nd.dstNzMatrixStride=1;
        nd.nValue=rows;
        nd.dValue=nd.srcDValue=K;
        nd.dstNzC0Stride=M;
        DataCopy(a,gm((__gm__ T*)op[1]),nd);
    }
    SetFlag<HardEvent::MTE2_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    LoadData2DParams ap{},bp{};
    ap.repeatTimes=BK*sizeof(T)/32;
    bp.repeatTimes=width*BK*sizeof(T)/512;
    ap.srcStride=bp.srcStride=1;
    MmadParams mm{};
    mm.m=M;
    mm.n=width;
    mm.k=BK;
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    for (U k=0;k<K/BK;++k) {
        U h=k%2;
        WaitFlag<HardEvent::M_MTE1>(h);
        LoadData(a0[h*AE],a[k*AE],ap);
        LoadData(b0[h*BE],b[k*width*BK],bp);
        SetFlag<HardEvent::MTE1_M>(h);
        mm.cmatrixInitVal=k==0;
        WaitFlag<HardEvent::MTE1_M>(h);
        Mmad(c0,a0[h*AE],b0[h*BE],mm);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(h);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    const U stride=Index ? (col<256 ? 128 : 32) : U(op[6]);
    const L ptr=(Index && col>=128) ? op[9+col/128] : op[3];
    FixpipeParamsV220 fix(width,rows,M,stride,false);
    auto y=gm((__gm__ TargetType*)ptr+(Index ? col%128 : col));
    if constexpr (!Latent) fix.quantPre=QuantMode_t::F322BF16;
    Fixpipe<TargetType,Acc,CFG_ROW_MAJOR>(y,c0,fix);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}
}
