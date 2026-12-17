#pragma once
#include "dense.h"

namespace glm {
// Retain the top nine scores so a tie straddling the cutoff is observable.
DEV void route_top8(F score, LocalTensor<U> payload, LocalTensor<I> ids) {
    auto groups=f(1664), merged=f(2240), winners=f(2752);
    Sort32(groups,score,payload,9); v();
    uint16_t lens[4] = {32,32,32,32};
    MrgSort4Info first(lens,false,15,2);
    first.repeatTimes=2;
    MrgSort(merged,MrgSortSrcList<float>(groups,groups[64],groups[128],groups[192]),first);
    v();
    // The first eight groups now form two lists of 128 pairs. Merge their
    // first 32 pairs with the ninth group, which contains IDs 256..287.
    uint16_t tail[4] = {32,32,32,0};
    MrgSort4Info last(tail,false,7,1);
    last.repeatTimes=1;
    MrgSort(winners,MrgSortSrcList<float>(merged,merged[256],groups[512],merged),last);
    wait();

    U keep=8;
    float cut=winners.GetValue(14);
    if (cut==winners.GetValue(16)) {
        // The sort need not be stable. Recover cutoff ties from all keys,
        // including experts discarded by either partial list.
        do { --keep; } while (keep && winners.GetValue(2*keep-2)==cut);
        U out=keep;
        for (U e=0; e<288 && out<8; ++e)
            if (score.GetValue(e)==cut) ids.SetValue(out++,I(e));
    }
    // Each remaining equal-score run is complete. Order only that run by ID.
    auto labels=winners.ReinterpretCast<I>();
    U begin=0;
    float previous=0.f;
    for (U j=0; j<keep; ++j) {
        float key=winners.GetValue(2*j);
        I expert=labels.GetValue(2*j+1);
        if (key!=previous) begin=j;
        previous=key;
        U k=j;
        while (k>begin) {
            I before=ids.GetValue(k-1);
            if (before<expert) break;
            ids.SetValue(k,before);
            --k;
        }
        ids.SetValue(k,expert);
    }
}

template<bool Single> DEV void route_rows(Op op, U rows, U id) {
    if (id>=rows) return;
    auto logits=f(), bias=f(320), prob=f(640), score=f(960);
    auto ids=f(1280).ReinterpretCast<I>();
    auto weights=f(1296);
    auto payload=f(1344).ReinterpretCast<I>();
    auto hits=f(3072).ReinterpretCast<I>(), tasks=f(3104).ReinterpretCast<I>();
    auto x=f(4096).ReinterpretCast<int8_t>();
    auto scale=f(5120);
    DataCopy(bias,gm((FP)op[2]),288);
    CreateVecIndex(payload,I(0),288);
    if constexpr (Single) {
        DataCopy(x,gm((__gm__ int8_t*)op[8]),H);
        DataCopy(scale,gm((FP)op[9]),8);
        Duplicate(tasks,I(0),640);
    }
    for (U r=id; r<rows; r+=AIV) {
        DataCopy(logits,gm((FP)op[1]+r*288),288); wait();
        sigmoid(prob,logits,288);
        Add(score,prob,bias,288); v();
        route_top8(score,payload.ReinterpretCast<U>(),ids);
        float total = 0.f;
        for (U j=0; j<8; ++j) {
            float p=prob.GetValue(ids.GetValue(j));
            weights.SetValue(j,p);
            total += p;
        }
        for (U j=0; j<8; ++j)
            weights.SetValue(j,2.5f*(weights.GetValue(j)/total));
        if constexpr (Single) {
            const U base=U(op[7])*72;
            U count=0;
            for (U j=0; j<8; ++j) {
                const U e=U(ids.GetValue(j))-base;
                I hit=-1;
                if (e<72) {
                    // Every expert occurs at most once. Unsigned offsets
                    // of remote experts exceed every local expert index.
                    U h=0;
                    for (U k=0; k<8; ++k)
                        h += (U(ids.GetValue(k))-base < e);
                    tasks.SetValue(h+1,I(h | (e<<23)));
                    hit=I(h);
                    ++count;
                }
                hits.SetValue(j,hit);
            }
            tasks.SetValue(0,I(count));
            tasks.SetValue(608,I(count));
            wait();
            DataCopy(gm((IP)op[5]),hits,8);
            DataCopy(gm((IP)op[6]),tasks,640);
            for (U h=0; h<count; ++h) {
                DataCopy(gm((__gm__ int8_t*)op[10]+h*H),x,H);
                DataCopy(gm((FP)op[11]+h*8),scale,8);
            }
        } else wait();
        DataCopy(gm((IP)op[3]+8*r),ids,8);
        DataCopy(gm((FP)op[4]+8*r),weights,8);
        wait();
    }
}

FUNC void route(Op op, U rows, U id) {
    route_rows<false>(op,rows,id);
}

// Every active worker computes the same expert starts, but only the
// ordinal and DMA destinations of its own row. One table has one writer.
FUNC void route_small(Op op,U rows,U id) {
    route_rows<false>(op,rows,id);
    SyncAll<true>();
    if (id>=rows) return;
    auto ids=f().ReinterpretCast<I>(), counts=f(64).ReinterpretCast<I>();
    auto table=f(144).ReinterpretCast<I>(), hits=f(800).ReinterpretCast<I>();
    auto x=f(1024).ReinterpretCast<int8_t>(); auto scale=f(2048);
    DataCopy(ids,gm((IP)op[3]),rows*8);
    DataCopy(x,gm((__gm__ int8_t*)op[8]+id*H),H);
    DataCopy(scale,gm((FP)op[9]+8*id),8);
    Duplicate(counts,I(0),72);
    if (!id) Duplicate(table,I(0),640);
    wait();
    U base=U(op[7])*72;
    // High bits denote low IDs so only nonempty experts need a prefix.
    L mask[2]={0,0};
    for (U k=0;k<8*rows;++k) {
        U e=U(ids.GetValue(k))-base;
        I h=-1;
        if (e<72) {
            mask[e/64]|=(1ULL<<63)>>(e%64);
            h=counts.GetValue(e);
            counts.SetValue(e,h+1);
        }
        if (k/8==id) hits.SetValue(k%8,h);
    }
    U start=0,tiles=0;
    for (U block=0;block<2;++block) {
        L bits=mask[block];
        while (bits) {
            U bit=__builtin_clzll(bits);
            bits^=(1ULL<<63)>>bit;
            U e=64*block+bit;
            U count=counts.GetValue(e);
            counts.SetValue(e,I(start));
            if (!id && count) table.SetValue(++tiles,I(start|((count-1)<<16)|(e<<23)));
            start+=count;
        }
    }
    if (!id) {
        table.SetValue(0,tiles);
        table.SetValue(608,start);
        fence<HardEvent::S_MTE3>();
        DataCopy(gm((IP)op[6]),table,640);
    }
    for (U j=0;j<8;++j) {
        I h=hits.GetValue(j);
        if (h<0) continue;
        h+=counts.GetValue(U(ids.GetValue(id*8+j))-base);
        hits.SetValue(j,h);
        DataCopy(gm((__gm__ int8_t*)op[10]+h*H),x,H);
        DataCopy(gm((FP)op[11]+h*8),scale,8);
    }
    fence<HardEvent::S_MTE3>();
    DataCopy(gm((IP)op[5]+8*id),hits,8);
    wait();
}

// D1 only. [1..4] logits, bias, IDs, probabilities, [5..7] hits, table, rank,
// [8..11] quantized input and scale followed by their compact destinations.
FUNC void route_one(Op op, U rows, U id) {
    if (rows==1) route_rows<true>(op,rows,id);
    else if (rows<=8) route_small(op,rows,id);
}

// Consecutive partitions preserve row order within each expert. op[5] holds
// one 72-entry histogram per AIV, separate from the task descriptors.
DEV void grouping_parallel(Op op, U rows, U id) {
    constexpr U E = 72;
    U parts = (rows+15)/16;
    if (parts>AIV) parts=AIV;
    U first = rows*id/parts, n = (rows*(id+1)/parts-first)*8;
    I base = op[4]*E;
    auto ids = f().ReinterpretCast<I>();
    auto cursor = f(1664).ReinterpretCast<I>();
    auto total = f(1792).ReinterpretCast<I>();
    auto tasks = f(1920).ReinterpretCast<I>();
    auto hist = f(2560).ReinterpretCast<I>();
    if (id<parts) {
        DataCopy(ids,gm((IP)op[1]+8*first),n);
        Duplicate(cursor,I(0),E); wait();
        for (U j=0; j<n; ++j) {
            U e = U(ids.GetValue(j)-base);
            if (e<E) cursor.SetValue(e,cursor.GetValue(e)+1);
        }
        wait();
        DataCopy(gm((IP)op[5]+id*E),cursor,E); wait();
    }
    SyncAll<true>();
    if (id>=parts) return;
    DataCopy(hist,gm((IP)op[5]),parts*E);
    Duplicate(cursor,I(0),E);
    Duplicate(total,I(0),E);
    if (!id) Duplicate(tasks,I(0),640);
    wait();
    for (U part=0; part<parts; ++part) {
        if (part<id) Add(cursor,cursor,hist[part*E],E);
        else Add(total,total,hist[part*E],E);
        v();
    }
    Add(total,total,cursor,E); wait();
    U start=0, tiles=0;
    for (U e=0; e<E; ++e) {
        U hits=total.GetValue(e);
        cursor.SetValue(e,I(start)+cursor.GetValue(e));
        if (!id) {
            for (U j=0; j<hits; j+=128) {
                U m=hits-j<128 ? hits-j : 128;
                tasks.SetValue(++tiles,I((start+j)|((m-1)<<16)|(e<<23)));
            }
        }
        start+=hits;
    }
    if (!id) {
        tasks.SetValue(0,tiles);
        tasks.SetValue(608,start); wait();
        DataCopy(gm((IP)op[3]),tasks,640);
    }
    for (U j=0; j<n; ++j) {
        U e=U(ids.GetValue(j)-base);
        I hit=-1;
        if (e<E) {
            hit=cursor.GetValue(e);
            cursor.SetValue(e,hit+1);
        }
        ids.SetValue(j,hit);
    }
    wait();
    DataCopy(gm((IP)op[2]+8*first),ids,n); wait();
}

// ids -> compact local expert rows. A remote entry is always -1.
FUNC void grouping(Op op, U rows, U id) {
    if (rows>=64 && op[5]) {
        grouping_parallel(op,rows,id);
        return;
    }
    if (id) return;
    auto ids=f().ReinterpretCast<I>();
    auto counts=f(4096).ReinterpretCast<I>();
    auto tasks=f(4224).ReinterpretCast<I>();
    I base=op[4]*72;
    Duplicate(counts,I(0),72);
    Duplicate(tasks,I(0),640); wait();
    for (U pass=0; pass<2; ++pass) {
        for (U i=0; i<rows; i+=512) {
            U n = (rows-i < 512 ? rows-i : 512)*8;
            DataCopy(ids,gm((IP)op[1]+i*8),n); wait();
            for (U j=0; j<n; ++j) {
                U expert=U(ids.GetValue(j)-base);
                I hit=-1;
                if (expert<72) {
                    hit=counts.GetValue(expert);
                    counts.SetValue(expert,hit+1);
                }
                if (pass) ids.SetValue(j,hit);
            }
            wait();
            if (pass) {
                DataCopy(gm((IP)op[2]+i*8),ids,n); wait();
            }
        }
        if (pass) break;
        U start=0, tiles=0;
        for (U e=0; e<72; ++e) {
            U hits=counts.GetValue(e);
            counts.SetValue(e,start);
            for (U j=0; j<hits; j+=128) {
                U m=hits-j<128 ? hits-j : 128;
                tasks.SetValue(++tiles,I((start+j)|((m-1)<<16)|(e<<23)));
            }
            start+=hits;
        }
        tasks.SetValue(0,tiles);
        tasks.SetValue(608,start); wait();
        DataCopy(gm((IP)op[3]),tasks,640); wait();
    }
}

FUNC void gather(Op op, U rows, U id) {
    auto hits=f().ReinterpretCast<I>();
    auto x=f(16).ReinterpretCast<int8_t>();
    auto s=f(1040);
    for (U i=id; i<rows; i+=AIV) {
        DataCopy(hits,gm((IP)op[1]+i*8),8);
        DataCopy(x,gm((__gm__ int8_t*)op[2]+i*H),H);
        DataCopy(s,gm((FP)op[3]+i*8),8); wait();
        for (U j=0; j<8; ++j) {
            I h=hits.GetValue(j);
            if (h<0) continue;
            DataCopy(gm((__gm__ int8_t*)op[4]+h*H),x,H);
            DataCopy(gm((FP)op[5]+h*8),s,8);
        }
        wait();
    }
}

DEV void activate_expert_row(Op op, U h, U e) {
    constexpr U W=2048;
    activate_pair((IP)op[4]+h*2*W,(FP)op[5]+e*2*W,(FP)op[6]+8*h,W);
    quant(f(),(__gm__ int8_t*)op[7]+h*W,(FP)op[8]+8*h,W);
}

DEV U expert_tile_end(U desc) {
    return (desc & 65535) + ((desc >> 16) & 127) + 1;
}

FUNC void expert_act(Op op, U rows, U id) {
    if (op[9]) {
        const U stage=op[10];
        if (stage==1) {
            CrossCoreWaitFlag(8);
            // Full rows are valid after all 20 producers have published.
            SyncAll<true>();
        }
        if (id >= 8*rows) return;
        // op 23 published contiguous blocks, in expert order. For at most
        // 128 input rows each of the 72 experts has at most one block.
        auto table=f(30000).ReinterpretCast<I>();
        U words=rows<=8 ? 8*rows+8 : (rows<=128 ? 80 : 584);
        DataCopy(table,gm((IP)op[9]),words); wait();
        U tiles=table.GetValue(0);
        if (!tiles) return;
        U first=0, total=expert_tile_end(table.GetValue(tiles));
        if (stage) {
            const U prefix=expert_prefix(tiles);
            const U cut=prefix ? expert_tile_end(table.GetValue(prefix)) : 0;
            if (stage==1) total=cut;
            else { first=cut; total-=cut; }
        }
        if (id>=total) return;
        U each=total/AIV, extra=total%AIV;
        U h=first+id*each + (id<extra ? id : extra);
        U stop=h+each+(id<extra);
        U lo=1, hi=tiles;
        while (lo<hi) {
            U mid=(lo+hi+1)/2;
            if ((table.GetValue(mid)&65535)<=h) lo=mid;
            else hi=mid-1;
        }
        // Both token scales may share memory. Each h has a single owner.
        while (h<stop) {
            U desc=table.GetValue(lo++);
            U end=expert_tile_end(desc);
            if (end>stop) end=stop;
            for (; h<end; ++h) activate_expert_row(op,h,desc>>23);
        }
        return;
    }
    // Existing standalone commands without a table still own source rows.
    auto ids=f(30000).ReinterpretCast<I>(), hits=f(30008).ReinterpretCast<I>();
    for (U i=id; i<rows; i+=AIV) {
        DataCopy(ids,gm((IP)op[1]+8*i),8);
        DataCopy(hits,gm((IP)op[2]+8*i),8); wait();
        for (U j=0; j<8; ++j) {
            I h=hits.GetValue(j);
            if (h<0) continue;
            U e=ids.GetValue(j)-72*op[3];
            activate_expert_row(op,h,e);
        }
    }
}

// Four or eight workers own disjoint column slices. Stage all active
// INT32 sums, channel scales and token scales before the ordered sum.
// Preserve each expert's BF16 rounding and original Top-8 slot order.
template<U W> FUNC void combine_columns(Op op, U rows, U id) {
    constexpr U LANES=H/W;
    U i=id/LANES, col=(id%LANES)*W;
    if (i>=rows) return;
    auto ids=f(30000).ReinterpretCast<I>(), hits=f(30008).ReinterpretCast<I>();
    auto alpha=f(30016), y=f(), x=f(4096);
    auto acc=f(24576-16*W).ReinterpretCast<I>();
    auto channels=f(24576-8*W), scales=f(24576);
    DataCopy(ids,gm((IP)op[1]+8*i),8);
    DataCopy(hits,gm((IP)op[2]+8*i),8);
    DataCopy(alpha,gm((FP)op[4]+8*i),8);
    load(y,(Ptr)op[8]+i*H+col,W);
    wait();
    for (U j=0; j<8; ++j) {
        I h=hits.GetValue(j);
        if (h<0) continue;
        U e=U(ids.GetValue(j))-72*U(op[3]);
        DataCopy(acc[j*W],gm((IP)op[5]+h*H+col),W);
        DataCopy(channels[j*W],gm((FP)op[6]+e*H+col),W);
        DataCopy(scales[j*8],gm((FP)op[7]+8*h),8);
    }
    wait();
    for (U j=0; j<8; ++j) {
        if (hits.GetValue(j)<0) continue;
        Cast(x,acc[j*W],RoundMode::CAST_NONE,W); v();
        Mul(x,x,channels[j*W],W); v();
        Muls(x,x,scales.GetValue(j*8),W); v();
        round_bf(x,W);
        Muls(x,x,alpha.GetValue(j),W); v();
        Add(y,y,x,W); v();
    }
    store((Ptr)op[9]+i*H+col,y,W);
}

FUNC void combine_rows(Op op,U rows,U id) {
    auto ids=f(30000).ReinterpretCast<I>(), hits=f(30008).ReinterpretCast<I>();
    auto alpha=f(30016), y=f(), x=f(4096);
    for (U i=id; i<rows; i+=AIV) {
        DataCopy(ids,gm((IP)op[1]+8*i),8);
        DataCopy(hits,gm((IP)op[2]+8*i),8);
        DataCopy(alpha,gm((FP)op[4]+8*i),8);
        load(y,(Ptr)op[8]+i*H,H); wait();
        for (U j=0; j<8; ++j) {
            I h=hits.GetValue(j);
            if (h<0) continue;
            U e=ids.GetValue(j)-72*op[3];
            dequant(x,(IP)op[5]+h*H,(FP)op[6]+e*H,(FP)op[7]+8*h,H);
            Muls(x,x,alpha.GetValue(j),H); v();
            Add(y,y,x,H); v();
        }
        store((Ptr)op[9]+i*H,y,H);
    }
}


// Short PP1 decode. The expert-down Cube command is in flight. All
// workers, including those with no columns, consume its publication once.
FUNC void combine_live(Op op,U rows,U id) {
    constexpr U W=512;
    U row=id/8,col=id%8*W,n=0;
    auto y=f(),x=f(4096);
    auto acc=f(8192).ReinterpretCast<I>(), hits=f(30008).ReinterpretCast<I>();
    auto ids=f(30000).ReinterpretCast<I>();
    auto alpha=f(30016),channels=f(12288),scales=f(24576);
    if (row<rows) {
        DataCopy(ids,gm((IP)op[1]+8*row),8);
        DataCopy(hits,gm((IP)op[2]+8*row),8);
        DataCopy(alpha,gm((FP)op[4]+8*row),8);
        dequant(y,(IP)op[10]+row*H+col,(FP)op[11]+col,(FP)op[12]+8*row,W);
        // Compact only active slots, retaining their original Top-8 order.
        for (U j=0;j<8;++j) {
            I h=hits.GetValue(j);
            if (h<0) continue;
            U e=U(ids.GetValue(j))-72*U(op[3]);
            DataCopy(channels[n*W],gm((FP)op[6]+e*H+col),W);
            DataCopy(scales[n*8],gm((FP)op[7]+8*h),8);
            hits.SetValue(n,h);
            alpha.SetValue(n,alpha.GetValue(j));
            ++n;
        }
    }
    CrossCoreWaitFlag(7);
    if (row>=rows) return;
    for (U j=0;j<n;++j)
        DataCopy(acc[j*W],gm((IP)op[5]+U(hits.GetValue(j))*H+col),W);
    if (n) {
        wait();
        Cast(x,acc,RoundMode::CAST_NONE,n*W); v();
        Mul(x,x,channels,n*W); v();
        for (U j=0;j<n;++j) Muls(x[j*W],x[j*W],scales.GetValue(j*8),W);
        v();
        round_bf(x,n*W);
        for (U j=0;j<n;++j) Muls(x[j*W],x[j*W],alpha.GetValue(j),W);
        v();
        for (U j=0;j<n;++j) { Add(y,y,x[j*W],W); v(); }
    }
    store((Ptr)op[9]+row*H+col,y,W);
}

DEV void combine(Op op, U rows, U id) {
    if (rows<=4) combine_columns<512>(op,rows,id);
    else if (rows<=8) combine_columns<1024>(op,rows,id);
    else combine_rows(op,rows,id);
}
}
