#pragma once
#include "vector.h"

namespace glm {
// op[1..5]: BF16 K, gate, IQ, IW, KV. [6..8]: FP32 gamma, bias, APE.
// [9,10]: BF16 KV[page,128,512], pools[page,32,128].
// [11]: FP32 tail[slot,3,2,128]. [12,13]: validated page table and stride.
// [14]: INT32 indices[N,2056]. [15]: scratch [AIV,1024] 32-bit words.
constexpr U IX_TOP = 512, IX_TILE = 4096, IX_OUT = 2056;

DEV U ix_page(Op op, U slot, U group) {
    IP table = (IP)op[12];
    return table[slot*op[13] + group/32];
}

DEV void ix_norm(F x) {
    auto tmp = f(2048), total = f(2176);
    float mean = sum(x, 128) * (1.f/128.f);
    Adds(x, x, -mean, 128); v();
    Mul(tmp, x, x, 128); v();
    ReduceSum(total, tmp, f(46080), 128); v();
    Muls(total, total, 1.f/128.f, 1); v();
    Adds(total, total, 1.e-6f, 1); v();
    Sqrt(total, total, 1); v();
    Muls(x, x, 1.f/scalar(total), 128); v();
    Mul(x, x, f(1024), 128); v();
    Add(x, x, f(1152), 128); v();
}

DEV void ix_compress(F keys, F gates, Ptr dst) {
    auto peak = f(2048), denom = f(2176);
    Add(gates, gates, f(1280), 512); v();
    Max(peak, gates, gates[128], 128); v();
    for (U i=2; i<4; ++i) { Max(peak, peak, gates[i*128], 128); v(); }
    for (U i=0; i<4; ++i) Sub(gates[i*128], gates[i*128], peak, 128);
    v();
    Exp(gates, gates, 512); v();
    Add(denom, gates, gates[128], 128); v();
    for (U i=2; i<4; ++i) { Add(denom, denom, gates[i*128], 128); v(); }
    for (U i=0; i<4; ++i) Div(gates[i*128], gates[i*128], denom, 128);
    v();
    Mul(keys, keys, gates, 512); v();
    for (U i=1; i<4; ++i) { Add(keys, keys, keys[i*128], 128); v(); }
    store(dst, keys, 128);
}

// A group begins at logical position 4*g. The old part, if any, is already
// normalized. The last (possibly empty) group only updates the raw tail.
DEV void ix_group(Op op, IP req, U g, U size) {
    U slot = req[3], history = req[2], old = g == history/4 ? history%4 : 0;
    U n = size-old;
    auto keys = f(), gates = f(512);
    FP tail = (FP)op[11]+slot*768;
    if (size < 4) {
        Duplicate(keys, 0.f, 1024);
        fence<HardEvent::V_MTE2>();
    }
    if (old) {
        DataCopy(keys, gm(tail), DataCopyParams{uint16_t(old),16,16,0});
        DataCopy(gates, gm(tail+128), DataCopyParams{uint16_t(old),16,16,0});
    }
    if (n) {
        U row = req[0] + g*4 + old - history;
        U page = ix_page(op, slot, g);
        auto kv = bf(44032);
        DataCopy(kv, gm((Ptr)op[5] + row*512), n*512);
        load(keys[old*128], (Ptr)op[1] + row*128, n*128);
        load(gates[old*128], (Ptr)op[2] + row*128, n*128);
        auto dst = gm((Ptr)op[9] + (L(page)*128 + (g%32)*4 + old)*512);
        fence<HardEvent::MTE2_MTE3>();
        DataCopy(dst, kv, n*512);
        for (U i=old; i<size; ++i) ix_norm(keys[i*128]);
        if (size == 4) {
            ix_compress(keys, gates, (Ptr)op[10] + (L(page)*32 + g%32)*128);
            wait();
            return;
        }
    }
    // At exactly 1M positions an empty tail has no following physical page.
    wait();
    auto kdst = gm(tail), gdst = gm(tail+128);
    DataCopy(kdst, keys, DataCopyParams{3,16,0,16});
    DataCopy(gdst, gates, DataCopyParams{3,16,0,16});
    wait();
}

DEV bool ix_prepare(Op op, U id, IP requests, U count, U lanes) {
    U cursor=0;
    bool loaded=false, parallel=false;
    for (U r=0; r<count; ++r) {
        IP req = requests+r*8;
        U first = req[2]/4, end = req[2]+req[1];
        U full = end/4-first;
        U j = (id + AIV - cursor%AIV)%AIV;
        cursor += full ? full : 1;
        if (lanes > 1 && end/4 >= 4096) parallel=true;
        if (j && j>=full) continue;
        if (!loaded) {
            DataCopy(f(1024), gm((FP)op[6]), 128);
            DataCopy(f(1152), gm((FP)op[7]), 128);
            DataCopy(f(1280), gm((FP)op[8]), 512);
            wait();
            loaded=true;
        }
        for (U i=j; i<full; i+=AIV) ix_group(op, req, first+i, 4);
        // Only this worker consumes the old tail and may replace it.
        if (!j) ix_group(op, req, end/4, end%4);
    }
    return parallel;
}

DEV void ix_query(Op op, U row) {
    auto q = f(8192), w = f(12288);
    load(q, (Ptr)op[3]+row*4096, 4096);
    load(w, (Ptr)op[4]+row*32, 32);
    Muls(w, w, 1.f/64.f, 32); v();
    round_bf(w, 32);
    fence<HardEvent::V_S>();
    for (U h=0; h<32; ++h) Muls(q[h*128], q[h*128], w.GetValue(h), 128);
    v();
    for (U span=16; span; span/=2) { Add(q, q, q[span*128], span*128); v(); }
    fence<HardEvent::S_V>();
}

// Up to four logical pages per iteration. A partial last page reads exactly
// the visible complete pools, even when a later query has filled more.
DEV void ix_scores(Op op, U slot, U first, U n, F scores) {
    auto keys = f(12288), q = f(8192);
    auto raw = bf();
    for (U i=0; i<n; i+=128) {
        U m = n-i < 128 ? n-i : 128;
        for (U j=0; j<m; j+=32) {
            U page = ix_page(op, slot, first+i+j);
            U len = m-j < 32 ? m-j : 32;
            DataCopy(raw[j*128], gm((Ptr)op[10]+L(page)*4096), len*128);
        }
        fence<HardEvent::MTE2_V>();
        Cast(keys, raw, RoundMode::CAST_NONE, m*128); v();
        fence<HardEvent::V_MTE2>();
        for (U d=0; d<128; d+=64)
            Mul(keys[d], keys[d], q[d], 64, m, {1,1,1,16,16,0});
        v();
        Add(keys[64], keys, keys[64], 64, m, {1,1,1,16,16,16}); v();
        WholeReduceSum(scores[i], keys[64], 64, m, 1, 1, 16); v();
    }
}

// Sort by FP32 key, retaining the associated 32-bit payload.
DEV F ix_sort(F keys, LocalTensor<U> payload, U width) {
    auto x = f(20480), y = f(28672);
    Sort32(x, keys, payload, width/32); v();
    bool in_x = true;
    for (U len=32; len<width; len*=4) {
        U lists = width/len;
        uint16_t k = len, lens[4] = {k,k,k,k};
        U repeats = lists == 2 ? 1 : lists/4;
        MrgSort4Info info(lens, false, lists==2 ? 3 : 15, repeats);
        info.repeatTimes = repeats;
        auto src = in_x ? x : y;
        MrgSort(in_x ? y : x, MrgSortSrcList<float>(src,src[2*len],src[4*len],src[6*len]), info);
        v();
        in_x = !in_x;
    }
    return in_x ? x : y;
}

DEV void ix_publish_sorted(F pairs, FP dst) {
    fence<HardEvent::V_MTE3>();
    DataCopy(gm(dst),pairs,1024);
    wait();
}

DEV void ix_chronological(F pairs, U base) {
    auto scores=f(base);
    auto ids=f(base+4096).ReinterpretCast<U>();
    Extract(scores, ids, pairs, IX_TOP/32); v();
    // IDs are unique 18-bit integers. A second sort by -ID restores the
    // chronological order and carries the scores unchanged as payload bits.
    auto order = f(16384);
    Cast(order, ids.ReinterpretCast<I>(), RoundMode::CAST_NONE, IX_TOP); v();
    Muls(order, order, -1.f, IX_TOP); v();
    auto chronological = ix_sort(order, scores.ReinterpretCast<U>(), IX_TOP);
    Extract(order, scores.ReinterpretCast<U>(), chronological, IX_TOP/32); v();
    Muls(order, order, -1.f, IX_TOP); v();
    Cast(ids.ReinterpretCast<I>(), order, RoundMode::CAST_RINT, IX_TOP); v();
}

// Input and output lists are in ascending logical ID order. The score sort
// only identifies the threshold. A tie at the boundary uses the input order.
DEV void ix_keep(U n, U base=0, FP dst=nullptr) {
    auto scores = f(base);
    auto ids = f(base+4096).ReinterpretCast<U>();
    U width = 1024;
    while (width<n) width*=2;
    U aligned = (n+7)/8*8;
    if (aligned < width) { Duplicate(scores[aligned], -3.4e38f, width-aligned); v(); }
    if (n < aligned) {
        fence<HardEvent::V_S>();
        for (U j=n; j<aligned; ++j) scores.SetValue(j, -3.4e38f);
        fence<HardEvent::S_V>();
    }
    auto pairs = ix_sort(scores, ids, width);
    fence<HardEvent::V_S>();
    float cut = pairs.GetValue(2*IX_TOP-2);
    if (cut == pairs.GetValue(2*IX_TOP)) {
        U greater = IX_TOP;
        while (greater && pairs.GetValue(2*greater-2) == cut) --greater;
        U ties = IX_TOP-greater, out = 0;
        for (U j=0; j<n && out<IX_TOP; ++j) {
            float score = scores.GetValue(j);
            if (score>cut || (score==cut && ties)) {
                if (score==cut) --ties;
                scores.SetValue(out, score);
                ids.SetValue(out, ids.GetValue(j));
                ++out;
            }
        }
        wait();
        if (dst) ix_publish_sorted(ix_sort(scores,ids,IX_TOP),dst);
        return;
    }
    fence<HardEvent::S_V>();
    if (dst) ix_publish_sorted(pairs,dst);
    else ix_chronological(pairs,base);
}

// Eight 512-pair runs, or five real runs plus three sentinels. They are
// already descending in score. Keep both merge passes inside the sort UB.
DEV void ix_merge_sorted(FP src, U parts, FP dst) {
    auto x=f(20480), y=f(28672);
    if (parts==8) DataCopy(x,gm(src),8192);
    else {
        DataCopy(x,gm(src),DataCopyParams{5,128,896,0});
        Duplicate(x[5120],-3.4e38f,3072);
    }
    fence<HardEvent::MTE2_V>();
    uint16_t r[4]={512,512,512,512};
    MrgSort4Info first(r,false,15,2);
    first.repeatTimes=2;
    MrgSort(y,MrgSortSrcList<float>(x,x[1024],x[2048],x[3072]),first); v();
    uint16_t t[4]={2048,2048,2048,2048};
    MrgSort4Info last(t,false,3,1);
    last.repeatTimes=1;
    MrgSort(x,MrgSortSrcList<float>(y,y[4096],y,y),last); v();
    fence<HardEvent::V_S>();
    bool tie=x.GetValue(1022)==x.GetValue(1024);
    fence<HardEvent::S_V>();
    if (tie) {
        // Recover the input in logical position order. The old stable
        // selection can then resolve ties spanning any number of runs.
        auto scores=f();
        auto ids=f(4096).ReinterpretCast<U>();
        U n=parts*512;
        Extract(scores,ids,x,n/32); v();
        auto order=f(16384);
        Cast(order,ids.ReinterpretCast<I>(),RoundMode::CAST_NONE,n); v();
        Muls(order,order,-1.f,n);
        if (n<4096) Duplicate(order[n],-3.4e38f,4096-n);
        v();
        auto chronological=ix_sort(order,scores.ReinterpretCast<U>(),4096);
        Extract(order,scores.ReinterpretCast<U>(),chronological,n/32); v();
        Muls(order,order,-1.f,n); v();
        Cast(ids.ReinterpretCast<I>(),order,RoundMode::CAST_RINT,n); v();
        ix_keep(n,0,dst);
    } else if (dst) ix_publish_sorted(x,dst);
    else ix_chronological(x,0);
}

DEV void ix_scan(Op op, U slot, U row, U first, U stop, FP dst=nullptr) {
    ix_query(op, row);
    U keep = 0;
    while (first < stop) {
        U n = stop-first < IX_TILE-keep ? stop-first : IX_TILE-keep;
        auto ids = f(4096+keep).ReinterpretCast<I>();
        CreateVecIndex(ids, I(first), IX_TILE-keep); v();
        ix_scores(op, slot, first, n, f(keep));
        ix_keep(keep+n,0,first+n==stop ? dst : nullptr);
        first += n;
        keep = IX_TOP;
    }
}

DEV void ix_merge(Op op, U worker, U parts) {
    FP src = (FP)op[15] + worker*1024;
    U keep=0;
    for (U first=0; first<parts;) {
        U n = parts-first < 8-keep ? parts-first : 8-keep;
        auto tile = gm(src+first*1024);
        DataCopy(f(keep*512), tile, DataCopyParams{uint16_t(n),64,64,0});
        DataCopy(f(4096+keep*512), gm(src+first*1024+512), DataCopyParams{uint16_t(n),64,64,0});
        fence<HardEvent::MTE2_V>();
        ix_keep((keep+n)*512);
        fence<HardEvent::V_MTE2>();
        keep=1;
        first+=n;
    }
}

DEV void ix_emit(Op op, U row, U visible, U base=0) {
    U groups = visible/4;
    auto out = f(13312).ReinterpretCast<I>();
    Duplicate(out, I(-1), IX_OUT); v();
    if (groups <= IX_TOP) {
        CreateVecIndex(out, I(0), visible); v();
    } else {
        // Lane j addresses the ID at byte offset 4*floor(j/4). Add the
        // remaining 0..3 to the corresponding first token of that group.
        auto offsets = f(16384).ReinterpretCast<U>();
        auto lanes = f(18432).ReinterpretCast<I>();
        CreateVecIndex(lanes, I(0), 2048); v();
        ShiftRight(offsets, lanes.ReinterpretCast<U>(), 2U, 2048); v();
        Muls(offsets.ReinterpretCast<I>(), offsets.ReinterpretCast<I>(), I(4), 2048); v();
        Sub(lanes, lanes, offsets.ReinterpretCast<I>(), 2048); v();
        Gather(out.ReinterpretCast<float>(), f(base+4096), offsets, 0U, 2048); v();
        Muls(out, out, I(4), 2048); v();
        Add(out, out, lanes, 2048); v();
        if (visible%4) { CreateVecIndex(out[2048], I(groups*4), visible%4); v(); }
    }
    auto dst = gm((IP)op[14]+row*IX_OUT);
    fence<HardEvent::V_MTE3>();
    DataCopy(dst, out, IX_OUT);
    wait();
}

// Equal complete pools but distinct causal tails. Each row keeps its
// own scores and stable top set. The second list begins after both queries.
DEV void ix_pair(Op op, U slot, U row, U visible) {
    constexpr U second=8448;
    auto q0=f(8192), q1=f(8320);
    ix_query(op,row+1);
    Muls(f(13056),q0,1.f,128); v();
    ix_query(op,row);
    Muls(q1,f(13056),1.f,128); v();
    U keep=0, stop=visible/4;
    for (U first=0;first<stop;) {
        U n=stop-first<IX_TILE-keep ? stop-first : IX_TILE-keep;
        for (U i=0;i<n;i+=128) {
            U m=n-i<128 ? n-i : 128;
            for (U j=0;j<m;j+=32) {
                U page=ix_page(op,slot,first+i+j);
                U len=m-j<32 ? m-j : 32;
                DataCopy(bf()[j*128],gm((Ptr)op[10]+L(page)*4096),len*128);
            }
            auto keys=f(13312);
            fence<HardEvent::MTE2_V>();
            Cast(keys,bf(),RoundMode::CAST_NONE,m*128); v();
            // The first product can reuse BF16 staging once the cast has
            // retired. The second consumes the last live copy of the keys.
            for (U h=0;h<2;++h) {
                auto prod=h ? keys : f(29696);
                auto q=h ? q1 : q0;
                for (U d=0;d<128;d+=64)
                    Mul(prod[d],keys[d],q[d],64,m,{1,1,1,16,16,0});
                v();
                Add(prod[64],prod,prod[64],64,m,{1,1,1,16,16,16}); v();
                WholeReduceSum(f(h*second+keep+i),prod[64],64,m,1,1,16); v();
            }
            fence<HardEvent::V_MTE2>();
        }
        for (U base=0;base<=second;base+=second) {
            CreateVecIndex(f(base+4096+keep).ReinterpretCast<I>(),I(first),IX_TILE-keep); v();
            ix_keep(keep+n,base);
        }
        first+=n;
        keep=IX_TOP;
    }
    ix_emit(op,row,visible);
    ix_emit(op,row+1,visible+1,second);
}

FUNC void ix_pairs(Op op, U rows, U id, IP req) {
    U start=(req[2]+1)%2;
    for (U r=start+2*id;r+1<rows;r+=2*AIV)
        ix_pair(op,req[3],r,req[2]+r+1);
    if ((start && id==AIV-1) || ((rows-start)%2 && id==AIV-2)) {
        U r=id==AIV-1 ? 0 : rows-1;
        U visible=req[2]+r+1;
        ix_scan(op,req[3],r,0,visible/4);
        ix_emit(op,r,visible);
    }
}

DEV U ix_parts(U lanes, U groups) {
    U parts = groups/2048;
    return !parts ? 1 : parts < lanes ? parts : lanes;
}

// Each worker writes a page-aligned interval of FP32 scores. Only the
// last writer of each row may round up to the DMA block boundary.
DEV bool ix_short(U rows, IP requests, U count) {
    if (rows!=count || rows>4) return false;
    for (U row=0; row<rows; ++row) {
        IP r=requests+8*row;
        U g=(r[2]+1)/4;
        if (!r[4] || g<=IX_TOP || g>2048) return false;
    }
    return true;
}

FUNC void ix_parallel_scores(Op op,U rows,U id,IP requests,U lanes) {
    const U parts=lanes<8?lanes:8;
    U row=id/parts, lane=id%parts;
    if (row<rows) {
        IP r=requests+8*row;
        U groups=(r[2]+1)/4;
        U first=(groups/32*lane/parts)*32;
        U stop=lane+1==parts ? groups : (groups/32*(lane+1)/parts)*32;
        ix_query(op,row);
        ix_scores(op,r[3],first,stop-first,f());
        fence<HardEvent::V_MTE3>();
        DataCopy(gm((FP)op[15]+row*2048+first),f(),(stop-first+7)/8*8);
        wait();
    }
    SyncAll<true>();
    if (id<rows) {
        IP r=requests+8*id;
        U visible=r[2]+1, groups=visible/4, rounded=(groups+7)/8*8;
        DataCopy(f(),gm((FP)op[15]+id*2048),rounded);
        CreateVecIndex(f(4096).ReinterpretCast<I>(),I(0),rounded);
        fence<HardEvent::MTE2_V>(); v();
        ix_keep(groups);
        ix_emit(op,id,visible);
    }
}

FUNC void indexer(Op op, U rows, U id, IP requests, U count) {
    U lanes = rows < AIV ? AIV/rows : 1;
    const bool small=ix_short(rows,requests,count);
    const bool wide=op[16] && rows==1 && requests[4] &&
                    ix_parts(lanes,(requests[2]+1)/4)==AIV;
    // An incomplete final pool only changes KV and the raw tail. The
    // current scores still read the previous set of complete pools.
    bool partial=op[16] && (small || wide);
    for (U r=0;partial && r<count;++r) partial=(requests[8*r+2]+1)%4!=0;
    bool parallel=false;
    if (!partial) {
        parallel=ix_prepare(op,id,requests,count,lanes);
        SyncAll<true>();
    }
    if (count==1 && rows>=4096 && requests[2]>=8192) {
        ix_pairs(op,rows,id,requests);
        return;
    }
    if (small) {
        // At most 32 score workers, followed by a score publication barrier.
        if (partial && id>=AIV-rows) ix_prepare(op,id+rows-AIV,requests,count,lanes);
        ix_parallel_scores(op,rows,id,requests,lanes);
        return;
    }
    if (wide) {
        static_assert(AIV==40);
        U groups=(requests[2]+1)/4;
        U first=groups/32*id/AIV*32;
        U stop=id+1==AIV ? groups : groups/32*(id+1)/AIV*32;
        FP src=(FP)op[15];
        ix_scan(op,requests[3],0,first,stop,src+id*1024);
        SyncAll<true>();
        if (id<5) ix_merge_sorted(src+id*8192,8,src+id*8192);
        if (partial && id==5) ix_prepare(op,0,requests,count,lanes);
        SyncAll<true>();
        if (!id) {
            ix_merge_sorted(src,5,nullptr);
            ix_emit(op,0,requests[2]+1);
        }
        return;
    }
    U request = 0;
    for (U row=id/lanes; row<rows; row+=AIV) {
        while (request+1<count && U(requests[(request+1)*8])<=row) ++request;
        IP req = requests+request*8;
        U visible = req[2]+row-req[0]+1;
        U groups = visible/4, part = id%lanes, parts = ix_parts(lanes, groups);
        if (part >= parts) continue;
        if (groups > IX_TOP) {
            U first = (groups/32*part/parts)*32;
            U stop = part+1==parts ? groups : (groups/32*(part+1)/parts)*32;
            ix_scan(op, req[3], row, first, stop);
        }
        if (parts == 1) {
            ix_emit(op, row, visible);
        } else {
            auto dst = gm((FP)op[15]+id*1024);
            fence<HardEvent::V_MTE3>();
            DataCopy(dst, f(), DataCopyParams{2,64,448,0});
            wait();
        }
    }
    if (parallel) {
        SyncAll<true>();
        if (id>=rows) return;
        request=0;
        while (request+1<count && U(requests[(request+1)*8])<=id) ++request;
        IP req = requests+request*8;
        U visible = req[2]+id-req[0]+1;
        U parts = ix_parts(lanes, visible/4);
        if (parts>1) {
            ix_merge(op, id*lanes, parts);
            ix_emit(op, id, visible);
        }
    }
}
}
