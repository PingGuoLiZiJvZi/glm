#pragma once
#include "vector.h"
#include "boundary.h"

namespace glm {
// Local projection has joined. The caller synchronizes all stores before TP.
FUNC void stage_copy(Op op, U rows, U id) {
    U start = rows*id/AIV, end = rows*(id+1)/AIV;
    if (end > start)
        boundary_bulk((Ptr)op[1]+start*H, (Ptr)op[2]+start*H, (end-start)*H);
}

FUNC void embed(Op op, U rows, U id) {
    IP ids = (IP)op[1];
    auto tmp = bf();
    for (U i=id; i<rows*16; i+=AIV) {
        U r=i/16, col=i%16*256;
        flush(ids+r);
        U token = ids[r];
        if (token < 154880) {
            DataCopy(tmp, gm((Ptr)op[2]+token*H+col), 256);
        } else {
            Duplicate(tmp.ReinterpretCast<uint16_t>(), uint16_t(0), 256);
            ((IP)op[4])[0] = 1;
            flush((IP)op[4]);
        }
        wait();
        DataCopy(gm((Ptr)op[3]+i*256), tmp, 256);
        wait();
    }
}

// One writer per control line. A later epoch implies consumption of the
// preceding buffer. Two alternating slots per channel are sufficient.
DEV void barrier(Op op, U id, U channel) {
    if (!id) {
        U rank = op[1];
        IP local = (IP)op[2+rank]+channel*32;
        auto line = f().ReinterpretCast<I>();
        DataCopy(line, gm(local), 8); wait();
        I epoch = line.GetValue(0)+1;
        if (!line.GetValue(1)) {
            line.SetValue(0,epoch); wait();
            DataCopy(gm(local),line,8); wait();
            L start = GetSystemCycle();
            U pending=15^(1U<<rank);
            while (pending) {
                for (U peer=0; peer<4; ++peer) if (pending&(1U<<peer))
                    DataCopy(line[peer*8],gm((IP)op[2+peer]+channel*32),8);
                wait();
                bool error=false;
                for (U peer=0; peer<4; ++peer) if (pending&(1U<<peer)) {
                    if (line.GetValue(peer*8+1)) error=true;
                    if (line.GetValue(peer*8)>=epoch) pending^=1U<<peer;
                }
                if (error || (pending && GetSystemCycle()-start>100000000ULL)) {
                    line.SetValue(0,epoch);
                    line.SetValue(1,1); wait();
                    DataCopy(gm(local),line,8); wait();
                    break;
                }
            }
        }
    }
    SyncAll<true>();
}

// The independent TP reduction can split the few rows crossing peers.
// Streamed projections retain the original full-hidden fallback.
DEV bool inline_post(U rows, bool split=false) {
    return rows>=65 && (rows<4096 || rows%4==0 || split);
}

// post_args[0:4] = previous residual, post, comb, new residual.
// The hidden row exists solely in local storage, never written to op[14].
FUNC void gather_post(Op op,U rows,U id,U start,Op post_args) {
    auto x=f(), old=f(4*H), hidden=f(8*H), tmp=f(9*H);
    auto post=f(43008), comb=f(43016);
    // Ten AIVs per peer. Assign each row to the peer holding its
    // first H/4 block. Only the last row can require another peer.
    const U peer=id%4;
    const U first=(peer*rows+3)/4, end=((peer+1)*rows+3)/4;
    const U begin=rows>=4096 ? first+id/4 : id;
    const U limit=rows>=4096 ? end : rows;
    const U step=rows>=4096 ? AIV/4 : AIV;
    for (U r=begin; r<limit; r+=step) {
        if (rows>=4096) {
            U off=4*r-peer*rows;
            U count=rows-off<4 ? (rows-off)*(H/4) : H;
            DataCopy(bf(),gm((Ptr)op[10+peer]+(start+off)*(H/4)),count);
            if (count<H)
                DataCopy(bf()[count],gm((Ptr)op[11+peer]+start*(H/4)),H-count);
        } else {
            for (U j=0;j<4;++j) {
                U col=(id+j)%4;
                DataCopy(bf()[col*(H/4)],gm((Ptr)op[10+col]+(start+r)*(H/4)),H/4);
            }
        }
        DataCopy(bf(0),gm((Ptr)post_args[0]+(start+r)*4*H),4*H);
        DataCopyPad(post,gm((FP)post_args[1]+(start+r)*4),DataCopyExtParams{1,16,0,0,0},
                    DataCopyPadExtParams<float>{false,0,0,0.f});
        DataCopy(comb,gm((FP)post_args[2]+(start+r)*16),16);
        wait();
        Cast(hidden,bf(),RoundMode::CAST_NONE,H);
        Cast(old,bf(0),RoundMode::CAST_NONE,4*H); v();
        // Four independent lanes share the retired hidden tile. Each
        // output still accumulates the four residuals in original order.
        if (rows<=256 || rows==8192) {
            float coeff[16];
            #pragma unroll
            for (U i=0;i<16;++i) coeff[i]=comb.GetValue(i);
            for (U k=0;k<4;++k) Muls(x[k*H],hidden,post.GetValue(k),H);
            fence<HardEvent::S_V>(); v();
            for (U j=0;j<4;++j) {
                #pragma unroll
                for (U k=0;k<4;++k)
                    Muls(hidden[k*H],old[j*H],coeff[j*4+k],H);
                v();
                Add(x,x,hidden,4*H); v();
            }
        } else {
            for (U k=0;k<4;++k) {
                Muls(x[k*H],hidden,post.GetValue(k),H); v();
                for (U j=0;j<4;++j) {
                    Muls(tmp,old[j*H],comb.GetValue(j*4+k),H); v();
                    Add(x[k*H],x[k*H],tmp,H); v();
                }
            }
        }
        fence<HardEvent::S_V>();
        store((Ptr)post_args[3]+(start+r)*4*H,x,4*H);
        wait();
    }
}

DEV void tp4_contiguous(Op op, U rows, U id, U rank, Ptr y, U start, Op post) {
    // A contiguous quarter ends on a multiple of 1024 BF16, even for
    // partial buckets. The two phases never access any padded rows.
    const U quarter = rows*(H/4);
    const U tile = H;
    const U elements = quarter;
    for (U i=id*tile; i<elements; i+=AIV*tile) {
        U chunk = elements-i < tile ? elements-i : tile;
        U offset = start*H+rank*quarter+i;
        auto x = f();
        for (U r=0; r<4; ++r)
            DataCopy(bf()[r*chunk],gm((Ptr)op[6+r]+offset),chunk);
        fence<HardEvent::MTE2_V>();
        Cast(x,bf(),RoundMode::CAST_NONE,4*chunk); v();
        for (U r=1; r<4; ++r) {
            Add(x,x,x[r*chunk],chunk); v();
        }
        store((Ptr)op[10+rank]+start*(H/4)+i,x,chunk);
    }
    SyncAll<true>();
    barrier(op, id, 1);
    if (post) { gather_post(op,rows,id,start,post); return; }
    const U peer=id%4;
    for (U i=id/4*H; i<quarter; i+=AIV/4*H) {
        U chunk = quarter-i < H ? quarter-i : H;
        DataCopy(bf(),gm((Ptr)op[10+peer]+start*(H/4)+i),chunk); wait();
        DataCopy(gm(y+peer*quarter+i),bf(),chunk); wait();
    }
}

FUNC void tp4(Op op, U rows, U id, U start=0, bool large=false, Op post=nullptr) {
    U rank = op[1];
    Ptr y = (Ptr)op[14]+start*H;
    barrier(op, id, start ? 1 : 0);
    if (rows>=4096) {
        tp4_contiguous(op,rows,id,rank,y,start,post);
        return;
    }
    bool scatter = large || rows>=128 || post;
    U chunk = scatter ? H/4 : 256;
    U end = scatter ? rows : rows*16;
    for (U i=id; i<end; i+=AIV) {
        U offset = scatter ? (start+i)*H+rank*(H/4) : i*chunk;
        auto x = f();
        for (U r=0; r<4; ++r)
            DataCopy(bf()[r*chunk],gm((Ptr)op[6+r]+offset),chunk);
        fence<HardEvent::MTE2_V>();
        Cast(x,bf(),RoundMode::CAST_NONE,4*chunk); v();
        for (U r=1; r<4; ++r) {
            Add(x,x,x[r*chunk],chunk); v();
        }
        store(scatter ? (Ptr)op[10+rank]+(start+i)*chunk : y+offset,x,chunk);
    }
    if (scatter) {
        SyncAll<true>();
        barrier(op, id, 1);
        if (post) { gather_post(op,rows,id,start,post); return; }
        if (rows!=128) {
            for (U i=id;i<rows*4;i+=AIV) {
                DataCopy(bf(),gm((Ptr)op[10+i%4]+(start+i/4)*chunk),chunk); wait();
                DataCopy(gm(y+i*chunk),bf(),chunk); wait();
            }
            return;
        }
        // Read consecutive rows of one packed shard into 32 KiB of UB.
        // Scatter back into that shard's columns with a 32-byte block stride.
        constexpr U tile = 16, width = H/4;
        U jobs = ((rows+tile-1)/tile)*4;
        for (U i=id; i<jobs; i+=AIV) {
            U peer = i%4, first = i/4*tile;
            U n = rows-first < tile ? rows-first : tile;
            DataCopy(bf(),gm((Ptr)op[10+peer]+(start+first)*width),n*width); wait();
            auto dst = gm(y+first*H+peer*width);
            DataCopy(dst,bf(),DataCopyParams{uint16_t(n),width/16,0,(H-width)/16});
            wait();
        }
    }
}

// op[12] is local GM. op[13..26] mirror the 14 TP arguments.
DEV void publish_projection(Op op, U start, U rows, U id, Op post) {
    U lo=start+rows*id/AIV, hi=start+rows*(id+1)/AIV;
    if (hi>lo) boundary_bulk((Ptr)op[12]+lo*H,(Ptr)op[3]+lo*H,(hi-lo)*H);
    SyncAll<true>();
    tp4(op+12,rows,id,start,true,post);
}

FUNC void consume_projection(Op op, U rows, U id) {
    Op post=op[8] && inline_post(rows) ? op+8 : nullptr;
    U prefix=tp_prefix(rows);
    if (prefix) {
        CrossCoreWaitFlag(8);
        // The pair flag covers two panels. Gather all 20 producers
        // before repartitioning the full-width rows across 40 AIVs.
        SyncAll<true>();
        publish_projection(op,0,prefix,id,post);
        CrossCoreWaitFlag(7);
        publish_projection(op,prefix,rows-prefix,id,post);
    } else {
        CrossCoreWaitFlag(7);
        tp4(op+12,rows,id,0,true,post);
    }
    SyncAll<true>();
}
}

namespace glm {
// Verify peer visibility before accepting requests. All of these allocations
// must have been initialized to zero, including pages used only by large graphs.
FUNC void check_links(Op op,U id) {
    auto line=f().ReinterpretCast<I>();
    I error=0;
    for (U peer=0;peer<4;++peer) {
        if (peer==op[0]) continue;
        for (U group=0;group<5;++group) {
            U bytes=group==0 ? 256 : U(op[21])*(group<3 ? 8192 : 2048);
            L base=op[1+group*4+peer];
            U pages=(U(base&4095)+bytes+4095)/4096;
            for (U page=id;page<pages;page+=AIV) {
                L address=page ? (base&~4095ULL)+page*4096 : base;
                DataCopy(line,gm((IP)address),8);
                wait();
                error |= line.GetValue(0);
            }
        }
    }
    ((IP)op[22])[id*32]=error;
    flush((IP)op[22]+id*32);
    SyncAll<true>();
}
}
