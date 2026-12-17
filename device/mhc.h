#pragma once
#include "vector.h"

namespace glm {
// op[1..4] input hidden/residual/post/comb, null comb denotes expansion.
// op[5..8] FP32 fn[24,16384], scale[3], base[24], BF16 norm[4096].
// op[9..12] output normed hidden/residual/post/comb. All rows are packed.
DEV void hc_post(Op op, U r) {
    auto x = f(), old = f(4*H), hidden = f(8*H), tmp = f(9*H);
    load(hidden, (Ptr)op[1] + r*H, H);
    if (op[4]) {
        load(old, (Ptr)op[2] + r*4*H, 4*H);
        auto post = f(40960), comb = f(40968);
        DataCopyPad(post, gm((FP)op[3] + r*4), DataCopyExtParams{1,16,0,0,0},
                    DataCopyPadExtParams<float>{false,0,0,0.f});
        DataCopy(comb, gm((FP)op[4] + r*16), 16);
        wait();
        for (U k = 0; k < 4; ++k) {
            Muls(x[k*H], hidden, post.GetValue(k), H); v();
            for (U j = 0; j < 4; ++j) {
                Muls(tmp, old[j*H], comb.GetValue(j*4+k), H); v();
                Add(x[k*H], x[k*H], tmp, H); v();
            }
        }
        fence<HardEvent::S_V>();
    } else {
        for (U k = 0; k < 4; ++k) Muls(x[k*H], hidden, 1.f, H);
        v();
    }
    // The next projection consumes precisely the BF16 residual published here.
    store((Ptr)op[10] + r*4*H, x, 4*H);
    Cast(x, bf(), RoundMode::CAST_NONE, 4*H);
    wait();
}

// 16384 FP32 products -> 8192 -> 128 -> 64 -> scalar. Each reduction
// destination is a separate aligned block. No scalar access in the dot loop.
DEV void hc_dot(F dst, F x, F y, F tmp) {
    auto partial = f(33536);
    Mul(tmp, x, y, 2*H);
    Mul(tmp[2*H], x[2*H], y[2*H], 2*H); v();
    Add(tmp, tmp, tmp[2*H], 2*H); v();
    WholeReduceSum(partial, tmp, 64, 128, 1, 1, 8); v();
    Add(partial, partial, partial[64], 64); v();
    WholeReduceSum(dst, partial, 64, 1, 1, 1, 8); v();
}

DEV float hc_inv_rms(F a, float factor) {
    Muls(a, a, factor, 1); v();
    Adds(a, a, 1.e-5f, 1); v();
    Sqrt(a, a, 1); v();
    return 1.f / scalar(a);
}

// Distinct workers own disjoint columns of all four residuals. Read the
// entire slice before reusing any of its storage in the next sublayer.
DEV void hc_post_slice(Op op, U row, U part) {
    constexpr U width=H/4;
    const U col=part*width;
    auto x=f(), old=f(4*width), hidden=f(8*width), tmp=f(9*width);
    auto post=f(13*width), comb=f(13*width+8);
    const U off=row*4*H+col;
    DataCopy(bf(),gm((Ptr)op[1]+row*H+col),width);
    if (op[4]) {
        DataCopy(bf()[width],gm((Ptr)op[2]+off),DataCopyParams{4,width/16,(H-width)/16,0});
        DataCopyPad(post,gm((FP)op[3]+row*4),DataCopyExtParams{1,16,0,0,0},
                    DataCopyPadExtParams<float>{false,0,0,0.f});
        DataCopy(comb,gm((FP)op[4]+row*16),16);
        wait();
        Cast(hidden,bf(),RoundMode::CAST_NONE,width);
        Cast(old,bf()[width],RoundMode::CAST_NONE,4*width); v();
        for (U k=0;k<4;++k) Muls(x[k*width],hidden,post.GetValue(k),width);
        v();
        for (U j=0;j<4;++j) {
            for (U k=0;k<4;++k)
                Muls(tmp[k*width],old[j*width],comb.GetValue(j*4+k),width);
            v();
            Add(x,x,tmp,4*width); v();
        }
    } else {
        fence<HardEvent::MTE2_V>();
        for (U k=0;k<4;++k) Cast(x[k*width],bf(),RoundMode::CAST_NONE,width);
        v();
    }
    Cast(bf(),x,RoundMode::CAST_RINT,4*width);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm((Ptr)op[10]+off),bf(),DataCopyParams{4,width/16,0,(H-width)/16});
    wait();
}

// The four TP sources reside in immutable peer slots until the next
// publication. Each worker consumes its own columns directly from UB.
template<U W>
DEV void hc_tp_slice(Op op,U rows,U id) {
    constexpr U parts=H/W;
    if (id>=rows*parts) return;
    U r=id/parts, col=id%parts*W, off=r*4*H+col;
    auto x=f(),old=f(4*W),hidden=f(8*W),tmp=f(9*W);
    auto post=f(13*W), comb=f(13*W+8);
    for (U j=0;j<4;++j)
        DataCopy(bf()[j*W],gm((Ptr)op[23+j]+r*H+col),W);
    DataCopy(bf()[4*W],gm((Ptr)op[2]+off),DataCopyParams{4,W/16,(H-W)/16,0});
    DataCopyPad(post,gm((FP)op[3]+r*4),DataCopyExtParams{1,16,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopy(comb,gm((FP)op[4]+r*16),16);
    wait();
    Cast(hidden,bf(),RoundMode::CAST_NONE,4*W);
    Cast(old,bf()[4*W],RoundMode::CAST_NONE,4*W); v();
    for (U j=1;j<4;++j) { Add(hidden,hidden,hidden[j*W],W); v(); }
    round_bf(hidden,W);
    for (U k=0;k<4;++k) Muls(x[k*W],hidden,post.GetValue(k),W);
    v();
    for (U j=0;j<4;++j) {
        for (U k=0;k<4;++k)
            Muls(tmp[k*W],old[j*W],comb.GetValue(j*4+k),W);
        v();
        Add(x,x,tmp,4*W); v();
    }
    Cast(bf(),x,RoundMode::CAST_RINT,4*W);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm((Ptr)op[10]+off),bf(),DataCopyParams{4,W/16,0,(H-W)/16});
    wait();
}

// Up to four rows. Reserve worker zero for the TP epoch. Each other
// worker stages a 256-column slice for every dot, in projection order.
DEV void hc_weight_slice(Op op,U rows,U id) {
    if (id && id<=rows*16 && id<=32)
        DataCopy(f(4096),gm((FP)op[27]+((id-1)%16)*24576),24576);
}


// Pair rows r and r+2. Four strided peer reads supply both posts.
FUNC void hc_two_posts(Op op,U lane) {
    constexpr U W=256;
    const U r=lane/16,col=lane%16*W;
    auto x=f(),old=f(2048),hidden=f(28672),tmp=f(30720);
    auto post=f(31744),comb=f(31760);
    for (U j=0;j<4;++j)
        DataCopy(bf()[j*2*W],gm((Ptr)op[23+j]+r*H+col),DataCopyParams{2,W/16,(2*H-W)/16,0});
    for (U n=0;n<2;++n) {
        U row=r+n*2;
        DataCopy(bf()[8*W+n*4*W],gm((Ptr)op[2]+row*4*H+col),DataCopyParams{4,W/16,(H-W)/16,0});
        DataCopyPad(post[n*8],gm((FP)op[3]+row*4),DataCopyExtParams{1,16,0,0,0},
                    DataCopyPadExtParams<float>{false,0,0,0.f});
        DataCopy(comb[n*16],gm((FP)op[4]+row*16),16);
    }
    wait();
    Cast(hidden,bf(),RoundMode::CAST_NONE,8*W);
    Cast(old,bf()[8*W],RoundMode::CAST_NONE,8*W); v();
    for (U j=1;j<4;++j) { Add(hidden,hidden,hidden[j*2*W],2*W); v(); }
    round_bf(hidden,2*W);
    for (U n=0;n<2;++n) {
        auto y=x[n*4*W];
        for (U k=0;k<4;++k) Muls(y[k*W],hidden[n*W],post.GetValue(n*8+k),W);
        v();
        for (U j=0;j<4;++j) {
            for (U k=0;k<4;++k)
                Muls(tmp[k*W],old[(n*4+j)*W],comb.GetValue(n*16+j*4+k),W);
            v();
            Add(y,y,tmp,4*W); v();
        }
    }
    Cast(bf(),x,RoundMode::CAST_RINT,8*W);
    fence<HardEvent::V_MTE3>();
    for (U n=0;n<2;++n)
        DataCopy(gm((Ptr)op[10]+(r+n*2)*4*H+col),bf()[n*4*W],DataCopyParams{4,W/16,0,(H-W)/16});
    wait();
}

DEV void hc_first_dots(Op op,U lane) {
    auto w=f(4096), tmp=f(28672), partial=f(2248);
    for (U c=0;c<24;c+=12) {
        for (U half=0;half<2;++half) {
            for (U d=0;d<512;d+=64)
                Mul(tmp[half*6144+d],w[half*12288+c*512+d],f(half*512+d),64,12,{1,1,1,64,64,0});
        }
        v();
        Add(tmp,tmp,tmp[6144],6144); v();
        WholeReduceSum(partial[c*8],tmp,64,96,1,1,8); v();
    }
    Mul(tmp,f(),f(),1024); v();
    Add(tmp,tmp,tmp[512],512); v();
    WholeReduceSum(partial[192],tmp,64,8,1,1,8);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm((FP)op[13]+lane*200),partial,200);
}

FUNC void hc_column_dots(Op op,U rows,U id) {
    if (id && id<=rows*16 && id<=32) {
        U lane=id-1;
        if (lane+32<rows*16) {
            hc_two_posts(op,lane);
            Cast(f(),bf(),RoundMode::CAST_NONE,2048); v();
            hc_first_dots(op,lane);
            lane+=32;
        } else {
            hc_tp_slice<256>(op,rows,lane);
            Cast(f(),bf(),RoundMode::CAST_NONE,1024); v();
        }
        auto x=f(lane>=32 ? 1024 : 0), w=f(4096), partial=f(2048);
        for (U half=0;half<2;++half) {
            for (U d=0;d<512;d+=64) {
                auto a=w[half*12288+d];
                Mul(a,a,x[half*512+d],64,24,{1,1,1,64,64,0});
            }
            Mul(w[24576+half*512],x[half*512],x[half*512],512);
        }
        v();
        Add(w,w,w[12288],12288); v();
        Add(w[12288],w[24576],w[25088],512); v();
        WholeReduceSum(partial,w,64,200,1,1,8);
        fence<HardEvent::V_MTE3>();
        DataCopy(gm((FP)op[13]+lane*200),partial,200);
        wait();
    }
    SyncAll<true>();
    if (id>=2*rows) return;
    U row=id%rows;
    // Recover the original [2,25,64] reduction order before the last
    // two levels. The two consumers independently form gates and comb.
    auto parts=f(16384), terms=f(19584);
    auto order=f(22784).ReinterpretCast<U>();
    DataCopy(parts,gm((FP)op[13]+row*3200),3200);
    DataCopy(order,gm((__gm__ U*)op[28]),3200);
    if (id<rows) DataCopy(bf(),gm((Ptr)op[10]+row*4*H),4*H);
    fence<HardEvent::MTE2_V>();
    Gather(terms,parts,order,0U,3200);
    if (id<rows) Cast(f(),bf(),RoundMode::CAST_NONE,4*H);
    v();
    Add(terms,terms,terms[1600],1600); v();
    WholeReduceSum(f(33024),terms,64,25,8,1,8); v();
}

FUNC void hc_tp(Op op,U rows,U id) {
    if (rows<=2) hc_tp_slice<256>(op,rows,id);
    else if (rows<=4) hc_tp_slice<512>(op,rows,id);
    else hc_tp_slice<1024>(op,rows,id);
}

// The lead worker updates the TP epoch and cannot retain a first panel.
// Assign it the final lane, which has fewer remaining weight reads.
DEV U hc_lane(U workers,U id) {
    return id==0 ? workers-1 : (id==workers-1 ? 0 : id);
}

DEV void hc_early_weight(Op op,U rows,U id) {
    const U workers=AIV/rows;
    if (id && id<workers*rows)
        DataCopy(f(4*H),gm((FP)op[5]+hc_lane(workers,id)%workers*4*H),4*H);
}

// Work units never divide a single reduction. Each dot preserves the
// original FP32 product and reduction tree, including the energy dot.
DEV void hc_parallel(Op op,U rows,U id) {
    // Resident D1 has capacity 1. Static isolation leaves the word zero.
    const bool prefetch=rows==1 && op[31]<=1;
    const bool early=op[19] && rows>=3 && rows<=8;
    U lane=id;
    if (op[19]) hc_tp(op,rows,id);
    if (rows==1) {
        if (!op[19] && id<4) hc_post_slice(op,0,id);
        if (prefetch) {
            // The 24 readers do not touch the in-place post. Worker 0
            // keeps x for pre after computing the energy in slot 24.
            if (id>=AIV-24) {
                lane=id-(AIV-24);
                DataCopy(f(4*H),gm((FP)op[5]+lane*4*H),4*H);
            } else lane=id ? 25 : 24;
        }
    } else if (!op[19] && id<rows) hc_post(op,id);
    SyncAll<true>();
    U workers=AIV/rows;
    if (workers>25) workers=25;
    if (early) lane=hc_lane(workers,id);
    U row=lane/workers;
    if (row<rows) {
        auto x=f(), w=f(4*H);
        // load's MTE2 -> V fence also covers the earlier fn transfer.
        load(x,(Ptr)op[10]+row*4*H,4*H);
        for (U k=lane%workers;k<25;k+=workers) {
            auto dot=f(33024+k*8);
            if (k<24) {
                if (!prefetch && !(early && id && k<workers)) {
                    fence<HardEvent::V_MTE2>();
                    DataCopy(w,gm((FP)op[5]+k*4*H),4*H);
                    fence<HardEvent::MTE2_V>();
                }
                hc_dot(dot,x,w,w);
            } else hc_dot(dot,x,x,w);
            fence<HardEvent::V_MTE3>();
            DataCopy(gm((FP)op[13]+(row*25+k)*8),dot,8);
        }
        wait();
    }
    SyncAll<true>();
}

DEV void hc_projection(Op op, F gates, F comb, bool split, U row, bool local_x, bool mix) {
    auto x = f(), w = f(4*H);
    auto dots = f(33024), scale = f(33248), base = f(33256), norm = f(33312);
    if (split) {
        if (!op[27]) {
            DataCopy(dots,gm((FP)op[13]+row*200),200);
            if (local_x || mix) fence<HardEvent::MTE2_V>();
            else load(x,(Ptr)op[10]+row*4*H,4*H);
        }
        norm=f(33024+24*8);
    } else hc_dot(norm, x, x, w);
    float inv = hc_inv_rms(norm, 1.f/(4*H));
    if (!split) for (U k = 0; k < 24; ++k) {
        fence<HardEvent::V_MTE2>();
        DataCopy(w, gm((FP)op[5] + k*4*H), 4*H);
        fence<HardEvent::MTE2_V>();
        hc_dot(dots[k*8], x, w, w);
    }
    DataCopyPad(scale, gm((FP)op[6]), DataCopyExtParams{1,12,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopy(base, gm((FP)op[7]), 24);
    wait();
    for (U k = mix ? 8 : 0; k < (split && !mix ? 8 : 24); ++k) {
        float a = dots.GetValue(k*8) * inv;
        float b = a * scale.GetValue(k < 4 ? 0 : (k < 8 ? 1 : 2));
        float y = b + base.GetValue(k);
        if (k < 8) gates.SetValue(k, y);
        else comb.SetValue(k-8, y);
    }
    fence<HardEvent::S_V>();
    if (mix) return;
    sigmoid(gates, gates, 8);
    fence<HardEvent::V_S>();
}

// The four values along an axis are read before any one of them is updated.
DEV void hc_norm4(float& a, float& b, float& d, float& e, float before, float after) {
    float denom = a + b + d + e + before;
    a = a/denom + after;
    b = b/denom + after;
    d = d/denom + after;
    e = e/denom + after;
}

DEV void hc_exponential(F c, U count=16) {
    for (U i = 0; i < count; i += 4) {
        float peak = c.GetValue(i);
        for (U j = 1; j < 4; ++j) {
            float y = c.GetValue(i+j);
            if (y > peak) peak = y;
        }
        for (U j = 0; j < 4; ++j) c.SetValue(i+j, c.GetValue(i+j)-peak);
    }
    fence<HardEvent::S_V>();
    Exp(c, c, count);
    fence<HardEvent::V_S>();
}

DEV void hc_iterations(F c) {
    constexpr float eps = 1.e-6f;
    float x[16];
    #pragma unroll
    for (U j=0; j<16; ++j) x[j]=c.GetValue(j);
    for (U t = 0; t < 20; ++t) {
        #pragma unroll
        for (U i = 0; i < 4; ++i)
            hc_norm4(x[4*i], x[4*i+1], x[4*i+2], x[4*i+3], t ? eps : 0.f, t ? 0.f : eps);
        #pragma unroll
        for (U j = 0; j < 4; ++j) hc_norm4(x[j], x[j+4], x[j+8], x[j+12], eps, 0.f);
    }
    #pragma unroll
    for (U j=0; j<16; ++j) c.SetValue(j,x[j]);
}

DEV void hc_sinkhorn(F c) {
    hc_exponential(c);
    hc_iterations(c);
}

// op41 follows the KDA input projection. Short effective batches have
// already normalized comb in op28. Their projection must still join here.
FUNC void finish_comb(Op op, U rows, U id) {
    if (rows<op[30]) return;
    const U per=(rows+AIV-1)/AIV, start=id*per;
    if (start>=rows) return;
    const U n=(rows-start<per ? rows-start : per)*16;
    auto c=f();
    auto slot=gm((FP)op[1]+start*16);
    DataCopy(c,slot,n);
    fence<HardEvent::MTE2_S>();
    hc_exponential(c,n);
    for (U i=0;i<n;i+=16) hc_iterations(c[i]);
    fence<HardEvent::S_MTE3>();
    DataCopy(slot,c,n);
    wait();
}

// The Cube command has published all 16 partial projections. Retain the
// normalization weight across rows. If op[15] is set, publish the unnormalized
// comb logits here for op41 and complete the pre output immediately.
// Reuse the upper half of hc_dot's temporary after the last norm
// reduction. Only the first H words of tmp are used until the next dot.
template<bool Deferred>
FUNC void hc_cube_pre(Op op, U rows, U id) {
    if (id>=rows) return;
    auto x=f(), tmp=f(4*H), gamma=f(34816);
    auto gates=f(33216), post=f(33224), scale=f(33248), base=f(33256), mean=f(33312);
    auto comb=f(33232);
    auto raw=bf(6*H);
    DataCopyPad(scale,gm((FP)op[6]),DataCopyExtParams{1,12,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopy(base,gm((FP)op[7]),24);
    DataCopy(raw,gm((Ptr)op[10]+id*4*H),4*H);
    DataCopy(f(33792),gm((FP)op[14]+id*512),512);
    load(gamma,(Ptr)op[8],H);
    for (U r=id, bank=0;r<rows;r+=AIV,bank^=1) {
        auto part=f(33792+bank*512);
        fence<HardEvent::MTE2_V>();
        Cast(x,raw,RoundMode::CAST_NONE,4*H); v();
        hc_dot(mean,x,x,tmp);
        if (r+AIV<rows) {
            fence<HardEvent::V_MTE2>();
            DataCopy(raw,gm((Ptr)op[10]+(r+AIV)*4*H),4*H);
        }
        float inv=hc_inv_rms(mean,1.f/(4*H));
        for (U stride=256;stride>=32;stride/=2) {
            Add(part,part,part[stride],stride); v();
        }
        if (r+AIV<rows)
            DataCopy(f(33792+(bank^1)*512),gm((FP)op[14]+(r+AIV)*512),512);
        fence<HardEvent::V_S>();
        // The last multiply-add must use scalar FP32 contraction.
        for (U k=0;k<24;++k) {
            float a=part.GetValue(k)*inv;
            float y=a*scale.GetValue(k<4 ? 0 : (k<8 ? 1 : 2))+base.GetValue(k);
            if (k<8) gates.SetValue(k,y);
            else comb.SetValue(k-8,y);
        }
        fence<HardEvent::S_V>();
        sigmoid(gates,gates,8);
        fence<HardEvent::V_S>();
        if constexpr (!Deferred) hc_exponential(comb);
        for (U j=0;j<4;++j) {
            Muls(x[j*H],x[j*H],gates.GetValue(j)+1.e-6f,H);
            post.SetValue(j,2.f*gates.GetValue(j+4));
        }
        v();
        for (U j=1;j<4;++j) {
            Add(x,x,x[j*H],H); v();
        }
        Cast(bf(),x,RoundMode::CAST_RINT,H); v();
        Cast(x,bf(),RoundMode::CAST_NONE,H); v();
        Mul(tmp,x,x,H); v();
        ReduceSum(mean,tmp,f(46080),H); v();
        Muls(mean,mean,1.f/H,1); v();
        Adds(mean,mean,1.e-5f,1); v();
        Sqrt(mean,mean,1);
        if constexpr (!Deferred) hc_iterations(comb);
        fence<HardEvent::S_MTE3>();
        DataCopyPad(gm((FP)op[11]+r*4),post,DataCopyExtParams{1,16,0,0,0});
        DataCopy(gm((FP)op[12]+r*16),comb,16);
        float inv2=1.f/scalar(mean);
        Muls(x,x,inv2,H); v();
        Mul(x,x,gamma,H); v();
        store((Ptr)op[9]+r*H,x,H);
        wait();
    }
}

FUNC void mhc(Op op, U rows, U id) {
    if (op[0]==29) {
        if (op[26]) {
            rows-=U(op[27]);
            if (rows>op[26]) rows=op[26];
        }
        if (op[15]) hc_cube_pre<true>(op,rows,id);
        else hc_cube_pre<false>(op,rows,id);
        return;
    }
    if (op[0]==28 && rows>=op[30]) {
        for (U r=id;r<rows;r+=AIV) hc_post(op,r);
        return;
    }
    bool split=op[13] && (rows<=8 || (rows<=16 && op[17]==16));
    bool single=split && rows==1;
    if (split) {
        if (op[27]) hc_column_dots(op,rows,id);
        else hc_parallel(op,rows,id);
        if (id>=rows) {
            // Slots [0, rows) produce pre and post. The next rows workers
            // consume the same projection dots and normalize comb in parallel.
            if (id<2*rows) {
                auto comb=f(33232);
                hc_projection(op,f(33216),comb,true,id-rows,false,true);
                hc_sinkhorn(comb);
                fence<HardEvent::S_MTE3>();
                DataCopy(gm((FP)op[12]+(id-rows)*16),comb,16);
                wait();
            }
            return;
        }
    }
    for (U r = id; r < rows; r += AIV) {
        if (!split) hc_post(op,r);
        auto gates = f(33216), post = f(33224), comb = f(33232);
        hc_projection(op, gates, comb, split, r, single, false);
        if (!split) hc_sinkhorn(comb);
        for (U j = 0; j < 4; ++j) post.SetValue(j, 2.f*gates.GetValue(j+4));
        fence<HardEvent::S_MTE3>();
        DataCopyPad(gm((FP)op[11] + r*4), post, DataCopyExtParams{1,16,0,0,0});
        if (!split) DataCopy(gm((FP)op[12] + r*16), comb, 16);

        auto x = f(), y = f(4*H), tmp = f(5*H), norm = f(6*H);
        for (U j = 0; j < 4; ++j) {
            Muls(tmp, x[j*H], gates.GetValue(j) + 1.e-6f, H); v();
            if (j == 0) Muls(y, tmp, 1.f, H);
            else Add(y, y, tmp, H);
            v();
        }
        round_bf(y, H);
        Mul(tmp, y, y, H); v();
        auto mean = f(33312);
        ReduceSum(mean, tmp, f(46080), H); v();
        float inv = hc_inv_rms(mean, 1.f/H);
        load(norm, (Ptr)op[8], H);
        Muls(y, y, inv, H); v();
        Mul(y, y, norm, H); v();
        store((Ptr)op[9] + r*H, y, H);
        wait();
    }
}
}
