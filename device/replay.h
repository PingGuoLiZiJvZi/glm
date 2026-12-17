#pragma once
#include "vector.h"

namespace glm::replay {
// Local, synchronous validation commands. No graph, TP epoch, owner,
// feedback or queue sequence is shared with a running model command.
constexpr U WORDS=8192;
DEV void read_words(LocalTensor<I> out,IP ptr,U n) {
    if (!(n%8)) DataCopy(out,gm(ptr),n);
    else DataCopyPad(out,gm(ptr),DataCopyExtParams{1,n*4,0,0,0},
                     DataCopyPadExtParams<I>{false,0,0,0});
}
FUNC void transfer(Op item,IP status,U id) {
    Op spans=(Op)item[2];
    U count=item[3];
    bool compare=item[1]==5;
    auto a=f().ReinterpretCast<I>(), b=f(WORDS).ReinterpretCast<I>();
    auto bits=f(2*WORDS).ReinterpretCast<uint16_t>();
    if (compare) { Duplicate(bits,uint16_t(0),2*WORDS); v(); }
    for (U j=0;j<count;++j) {
        Op segment=spans+j*3;
        IP dst=(IP)segment[0],src=(IP)segment[1];
        U size=segment[2]/4;
        for (U k=id*WORDS;k<size;k+=AIV*WORDS) {
            U n=size-k<WORDS ? size-k : WORDS;
            read_words(a,src+k,n);
            if (compare) {
                read_words(b,dst+k,n);
                fence<HardEvent::MTE2_V>();
                Sub(a,a,b,n); v();
                Or(bits,bits,a.ReinterpretCast<uint16_t>(),2*n); v();
                fence<HardEvent::V_MTE2>();
            } else {
                fence<HardEvent::MTE2_MTE3>();
                if (!(n%8)) DataCopy(gm(dst+k),a,n);
                else DataCopyPad(gm(dst+k),a,DataCopyExtParams{1,n*4,0,0,0});
                fence<HardEvent::MTE3_MTE2>();
            }
        }
    }
    if (compare) {
        for (U stride=WORDS;stride>=16;stride/=2) {
            Or(bits,bits,bits[stride],stride); v();
        }
        fence<HardEvent::V_MTE3>();
        DataCopy(gm((IP)item[4]+id*8),bits.ReinterpretCast<I>(),8);
    }
    wait();
    if (!id) { status[0]=8; sync_cache(status); }
    SyncAll<true>();
}
}
