#pragma once
#include "common.h"

namespace glm {
// D1 through D8. op[13] binds an immediately following shared projection. Only
// vector instructions can run between the two projection commands.
template<bool Router, class T, class Acc,bool Large=false>
FUNC void router_projection(Op op,U rows) {
    constexpr U K=4096, M=16, BK=Large ? (Router ? 1024 : 512) : 256/sizeof(T), STEPS=K/BK;
    constexpr U MAXN=Router ? 16 : 64;
    constexpr U AE=M*BK, BE=MAXN*BK;
    static_assert(2*AE*sizeof(T)<=65536 && 2*BE*sizeof(T)<=65536, "router L0");
    constexpr U A_BYTES=128*1024, R_BYTES=128*1024, G_BYTES=256*1024;
    static_assert(A_BYTES+R_BYTES+G_BYTES==512*1024, "L1 allocation");
    static_assert(M*K*sizeof(T)<=A_BYTES && MAXN*K*sizeof(T)<=(Router?R_BYTES:G_BYTES),
                  "panel too large");
    const U id=GetBlockIdx();
    const U gw=id<4 ? 64 : 48;
    const U gc=id*48 + (id<4 ? id : 4)*16;
    const U col=Router ? id*16 : gc;
    const U width=Router ? 16 : gw;
    LocalTensor<T> a(TPosition::A1,0,M*K);
    LocalTensor<T> b(TPosition::B1,Router ? A_BYTES : A_BYTES+R_BYTES,MAXN*K);
    LocalTensor<T> a0(TPosition::A2,0,2*AE);
    LocalTensor<T> b0(TPosition::B2,0,2*BE);
    LocalTensor<Acc> c0(TPosition::CO1,0,M*MAXN);

    if constexpr (Router) {
        if (id<18) DataCopy(b,gm((Ptr)op[2]+col*K),16*K);
        LocalTensor<int8_t> gate(TPosition::B1,A_BYTES+R_BYTES,G_BYTES);
        DataCopy(gate,gm((__gm__ int8_t*)op[13]+gc*K),gw*K);
    }
    // All 20 cores consume this flag, including the two with no FP32
    // output. The caller's PIPE_ALL drains their gate DMA before flag 6.
    CrossCoreWaitFlag(5);
    if constexpr (Router) {
        if (id>=18) return;
    }
    Nd2NzParams nd{};
    nd.ndNum=1;
    nd.nValue=rows;
    nd.dValue=K;
    nd.srcDValue=K;
    nd.dstNzC0Stride=M;
    nd.dstNzNStride=nd.dstNzMatrixStride=1;
    DataCopy(a,gm((__gm__ T*)op[1]),nd);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    LoadData2DParams ap{}, bp{};
    ap.repeatTimes=BK*sizeof(T)/32;
    bp.repeatTimes=width*(BK*sizeof(T)/32)/M;
    ap.srcStride=bp.srcStride=1;
    MmadParams mm{};
    mm.m=M;
    mm.n=width;
    mm.k=BK;
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    for (U k=0; k<STEPS; ++k) {
        const U bank=k%2;
        WaitFlag<HardEvent::M_MTE1>(bank);
        LoadData(a0[bank*AE],a[k*AE],ap);
        LoadData(b0[bank*BE],b[k*width*BK],bp);
        SetFlag<HardEvent::MTE1_M>(bank);
        mm.cmatrixInitVal=k==0;
        WaitFlag<HardEvent::MTE1_M>(bank);
        Mmad(c0,a0[bank*AE],b0[bank*BE],mm);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(bank);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsV220 fix(width,rows,M,U(op[6]),false);
    auto dst=gm((__gm__ Acc*)op[3]+col);
    Fixpipe<Acc,Acc,CFG_ROW_MAJOR>(dst,c0,fix);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}

// The entry selects short decode op 2 and 3 with the shared weight in word 13.
// Each projection waits for its own activation publication (flag 5).
DEV void project_router(Op op,U rows) {
    if (rows>=2) {
        if (op[0]==2) router_projection<true,BF,float,true>(op,rows);
        else router_projection<false,int8_t,I,true>(op,rows);
    } else if (op[0]==2) router_projection<true,BF,float>(op,rows);
    else router_projection<false,int8_t,I>(op,rows);
}
}
