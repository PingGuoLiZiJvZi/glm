#include "prefetch.h"
#include "router_prefetch.h"
#include "compact.h"
#include "cube.h"
#include "mhc.h"
#include "kda.h"
#include "kda_chunk.h"
#include "dense.h"
#include "exchange.h"
#include "moe.h"
#include "indexer.h"
#include "sparse.h"
#include "boundary.h"
#include "control.h"
#include "back.h"
#include "joint.h"
#include "pv.h"
#include "qk.h"
#include "transpose.h"
#include "causal.h"
#include "masked.h"
#include "decoded_cube.h"
#include "decoded_vec.h"

namespace glm {
// The queues used in isolation are immutable, populated before launch.
// Each item contains an ordered request list, never padded token work.
DEV U bucket(U rows, U decode) {
    constexpr U sizes[17]={1,2,4,8,12,16,24,32,48,64,128,256,512,1024,2048,4096,8192};
    U end = decode ? 10 : 17;
    for (U i=decode ? 0 : 10; i<end; ++i)
        if (rows<=sizes[i]) return i;
    return 17;
}

// Reuse the decode workspaces for successive groups of queries in one
// existing prompt. op[8..10] are raw/probabilities, V_NZ, and output.
DEV bool panel_prompt(Op op, IP req, U count, U split) {
    if (!op[8] || count!=split+1) return false;
    IP p=req+split*8;
    return !p[4] && p[0]==I(split) && p[1]>=40 && p[2]>=2047;
}

DEV void panel_publish() {
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0, PIPE_FIX>(6);
    CrossCoreWaitFlag(6);
    CrossCoreSetFlag<2, PIPE_MTE3>(7);
}

// The graph builder guarantees five adjacent pairs. Each Cube publication
// is consumed once, even when this rank has no local expert hits.
DEV void short_issue(__gm__ L* trace,U id,U offset) {
    CrossCoreSetFlag<2, PIPE_MTE3>(5);
    if (trace && !id) trace[offset]=GetSystemCycle();
}
DEV void short_join(__gm__ L* trace,U id,U offset) {
    SyncAll<true>();
    CrossCoreWaitFlag(7);
    if (trace && !id) trace[offset]=GetSystemCycle();
}
FUNC void short_moe(Op op,U rows,U id,__gm__ L* trace) {
    if ASCEND_IS_AIC {
        project_router(op,rows);
        panel_publish();
        project_router(op+2*32,rows);
        panel_publish();
        CrossCoreWaitFlag(5);
        project_typed<int8_t,I,true>(op+4*32,rows);
        panel_publish();
        CrossCoreWaitFlag(5);
        project_typed<int8_t,I>(op+6*32,rows);
        panel_publish();
        CrossCoreWaitFlag(5);
        project_typed<int8_t,I,true>(op+8*32,rows);
        panel_publish();
    }
    if ASCEND_IS_AIV {
        short_issue(trace,id,0);
        quant_input(op+32,rows,id);
        short_join(trace,id,1);
        short_issue(trace,id,2);
        route_one(op+3*32,rows,id);
        short_join(trace,id,3);
        short_issue(trace,id,4);
        swiglu(op+5*32,rows,id);
        short_join(trace,id,5);
        short_issue(trace,id,6);
        expert_act(op+7*32,rows,id);
        short_join(trace,id,7);
        short_issue(trace,id,8);
        combine_live(op+9*32,rows,id);
        SyncAll<true>();
        if (trace && !id) trace[9]=GetSystemCycle();
    }
}

// The upper 256 KiB is disjoint from all four PV slots (0..192 KiB).
// Each participating AIC retains a complete value head across the PV.
FUNC void pv_values(Op op,U rows,U id) {
    Op val=op+32;
    constexpr U K=512,N=256,T=128,M=16,AE=M*K,BE=T*T;
    LocalTensor<BF> w(TPosition::B1,256*1024,N*K);
    if (id<16) DataCopy(w,gm((Ptr)val[2]+id*N*K),N*K);
    CrossCoreWaitFlag(5);
    decoded_pv(op,rows);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0, PIPE_FIX>(6);
    CrossCoreWaitFlag(6);
    if (id>=16) return;
    LocalTensor<BF> a(TPosition::A1,0,AE);
    LocalTensor<BF> a0(TPosition::A2,0,AE);
    LocalTensor<BF> b0(TPosition::B2,0,2*BE);
    LocalTensor<float> c0(TPosition::CO1,0,M*T);
    Nd2NzParams nd{};
    nd.ndNum=nd.dstNzNStride=nd.dstNzMatrixStride=1;
    nd.nValue=rows;
    nd.dValue=K;
    nd.srcDValue=16*K;
    nd.dstNzC0Stride=M;
    DataCopy(a,gm((Ptr)val[1]+id*K),nd);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadData2DParams ap{},bp{};
    ap.repeatTimes=K/16;
    bp.repeatTimes=BE/256;
    ap.srcStride=bp.srcStride=1;
    LoadData(a0,a,ap);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    MmadParams mm{};
    mm.m=M;
    mm.n=T;
    mm.k=T;
    for (U panel=0;panel<2;++panel) {
        for (U k=0;k<4;++k) {
            U bank=k%2;
            WaitFlag<HardEvent::M_MTE1>(bank);
            LoadData(b0[bank*BE],w[(panel*4+k)*BE],bp);
            SetFlag<HardEvent::MTE1_M>(bank);
            mm.cmatrixInitVal=k==0;
            WaitFlag<HardEvent::MTE1_M>(bank);
            if (!k) WaitFlag<HardEvent::FIX_M>(0);
            Mmad(c0,a0[k*M*T],b0[bank*BE],mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(bank);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 fix(T,rows,M,16*N,false);
        fix.quantPre=QuantMode_t::F322BF16;
        auto y=gm((Ptr)val[3]+id*N+panel*T);
        Fixpipe<BF,float,CFG_ROW_MAJOR>(y,c0,fix);
        SetFlag<HardEvent::FIX_M>(0);
    }
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}

FUNC void panel_attention(Op op,U rows,U id,IP prompt,U first) {
    // Alternate V windows [0,10) and [4,14). The four outer rows of
    // the next window are disjoint from the entire current window.
    constexpr U group=10,pitch=2064*512;
    constexpr U outside=4, inside=group-outside;
    const bool individual=op[0]==48;
    FP vt=(FP)op[9];
    if ASCEND_IS_AIV {
        // Pages stay mapped throughout this attention command.
        // Refresh each AIV before loading any slot.
        dcci((IP)op[4],cache_line_t::ENTIRE_DATA_CACHE,dcci_dst_t::CACHELINE_OUT);
        decoded_vt<true>(op+1,outside,id,prompt,first,vt,individual);
    }
    for (U start=first, bank=0;start<rows;start+=group,bank=outside-bank) {
        U n=rows-start<group?rows-start:group;
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(5);
            decoded_qk(op,n,prompt,start,(FP)op[8]);
            panel_publish();
            CrossCoreWaitFlag(5);
            decoded_pv(op+7,n,start,bank);
            panel_publish();
        }
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<2, PIPE_MTE3>(5);
            U at=start+outside-bank;
            if (at<rows) {
                U live=rows-at<inside?rows-at:inside;
                decoded_vt<true>(op+1,live,id,prompt,at,vt+outside*pitch,individual);
            }
            CrossCoreWaitFlag(7);
            if (individual) decoded_softmax(op+7,n,id,prompt+start*8);
            else decoded_softmax(op+7,n,id,prompt,start-prompt[0]+1);
            SyncAll<true>();
            CrossCoreSetFlag<2, PIPE_MTE3>(5);
            at=start+group+(bank ? 0 : inside);
            if (at<rows) {
                U live=rows-at<outside?rows-at:outside;
                decoded_vt<true>(op+1,live,id,prompt,at,vt+(bank ? 0 : group*pitch),individual);
            }
            CrossCoreWaitFlag(7);
        }
    }
}

// Use the current request rows, including when the same graph just ran a
// pure prompt or a shorter batch. The slot IDs need not match this order.
DEV bool mixed_attention(IP req, U count, U rows) {
    if (count!=33 || rows<128 || rows>8192 || (rows&(rows-1))) return false;
    IP prompt=req+32*8;
    if (prompt[0]!=32 || U(prompt[1])!=rows-32 || prompt[2] || prompt[4]) return false;
    for (U i=0; i<32; ++i) {
        IP r=req+i*8;
        if (U(r[0])!=i || r[1]!=1 || r[2]<2047 || !r[4]) return false;
    }
    return true;
}

// Nonuniform prompts stay in their original rows. The leading decode
// requests share the same padded panel geometry as a pure decode graph.
DEV U decode_prefix(IP req, U count) {
    if (count<=32 || count>64) return 0;
    U n=0;
    for (;n<count && req[n*8+4];++n) {
        IP r=req+n*8;
        if (U(r[0])!=n || r[1]!=1 || r[2]<2047) return 0;
    }
    if (n<32 || n==count || U(req[n*8])!=n) return 0;
    for (U i=n+1;i<count;++i)
        if (req[i*8+4]) return 0;
    return n;
}

// Static descriptors are used for individual operator checks. A resident
// launch has rounds=0, and remains on the same stream for every command.
DEV void complete(Op session,U slot,U seq,IP status,__gm__ L* trace,U length) {
    trace[length+3]=GetSystemCycle();
    sync_cache(status);
    auto tag=f().ReinterpretCast<I>();
    Duplicate(tag,I(seq),8);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm((IP)session[10]+slot*32),tag,8);
    wait();
}

DEV void execute(Op plan, Op queue, U rounds) {
    SetMaskNorm();
    U id=GetBlockIdx();
    if ASCEND_IS_AIV { if (!rounds && queue[17]) check_links((Op)queue[17],id); }
    for (U step=0; !rounds || step<rounds; ++step) {
        U slot=rounds ? step : step%queue[1];
        Op item = (rounds ? queue : (Op)queue[0])+slot*16;
        auto trace = rounds ? (__gm__ L*)item[2] : (__gm__ L*)queue[13]+slot*queue[15];
        IP req = rounds ? (IP)item[0] : (IP)queue[14]+slot*512;
        IP status=rounds ? nullptr : (IP)queue[12]+slot*32;
        U count=0, rows=0, decode=1;
        if (!rounds) {
            if ASCEND_IS_AIV {
                if (!id) {
                    auto tag=f().ReinterpretCast<I>();
                    L begin=GetSystemCycle();
                    bool ready=false;
                    do {
                        DataCopy(tag,gm((IP)item),8);
                        if (queue[18]) DataCopy(tag[8],gm((IP)queue[18]+slot*32),8);
                        wait();
                        ready=U(tag.GetValue(0))==step+1 ||
                              (queue[18] && U(tag.GetValue(8))==step+1);
                    } while (!ready && (!queue[16] || GetSystemCycle()-begin<queue[16]));
                    sync_cache(status);
                    trace[0]=GetSystemCycle();
                    // Only rank 0 has destinations. Forward a released
                    // group ticket once. Local commands (clock probes)
                    // must never advance another rank's ring.
                    if (ready && queue[19] && U(tag.GetValue(8))==step+1) {
                        fence<HardEvent::MTE2_MTE3>();
                        for (U peer=19;peer<22;++peer)
                            DataCopy(gm((IP)queue[peer]+slot*32),tag[8],8);
                        wait();
                    }
                    if (ready && queue[22]) { status[0]=IDLE; sync_cache(status); }
                    else if (ready) {
                        dispatch(queue,item,status,req,step+1);
                        if (status[0]==RUN && item[13]) {
                            if (!accepts_shards(queue,item,status,req)) status[0]=INVALID;
                            sync_cache(status);
                        }
                    }
                    else { status[0]=INVALID; status[10]=1; sync_cache(status); }
                }
                SyncAll<true>();
                if (queue[22]) wire::begin(queue,item,status,req,step+1,id,trace);
                CrossCoreSetFlag<2, PIPE_MTE3>(4);
            }
            if ASCEND_IS_AIC { CrossCoreWaitFlag(4); }
            sync_cache(status);
            U action=status[0];
            if (action!=RUN) {
                if ASCEND_IS_AIV {
                    if (!id) complete(queue,slot,step+1,status,trace,0);
                }
                if (action==EXIT || action==INVALID) return;
                continue;
            }
            count=status[1]; rows=status[2]; decode=rows==U(status[3]);
            if ASCEND_IS_AIV {
                if (!item[13]) copy_tokens(queue,req,count,id);
                SyncAll<true>();
            }
        } else {
            if ASCEND_IS_AIV { if (trace && !id) trace[0]=GetSystemCycle(); }
            count=item[1];
            for (U i=0;i<count;++i) {
                rows+=req[i*8+1];
                decode&=req[i*8+4];
            }
        }
        U which = bucket(rows, decode);
        if (!rows || which==17 || count>64) return;
        Op graph = plan+which*4;
        Op ops = (Op)graph[0];
        U length=graph[1];
        if (!length || rows>graph[2]) return;
        const bool back=ops[0]==42;
        // The standalone sender retains its original mixed arithmetic.
        const bool sender=ops[0]==10;
        const bool joint_sender=sender && ops[5];
        const bool post_ok=!sender || rows>=128;
        if (back && (rounds || !item[13] || !item[14])) return;
        U samples=back ? U(status[5]) : 0;
        if ASCEND_IS_AIV {
            if (trace && !id) { trace[1]=which; trace[2]=rows; }
        }
        const U prefix=mixed_attention(req,count,rows) ? 32 : 0;
        const U leading=((sender && !joint_sender) || decode || prefix) ? 0 : decode_prefix(req,count);
        // Dense prompts and the leading requests use disjoint state. Keep
        // the sender's decode owners on their existing online reduction.
        const bool online=joint_sender && leading && count==leading+1 && rows-leading>=4096;
        const U split=sender && !online ? 0 : leading;
        const bool panels=!sender && split;
        // A fresh prompt can use the masked Cube path up to a 32-row
        // boundary. The scalar tail retains its original causal offsets.
        const U bulk = split && count==split+1 && rows>=split+4096 &&
                       !req[split*8+2] ? (rows-split)/32*32 : 0;
        const U attn_start=bulk ? split : prefix;
        const U prompt_rows=bulk ? bulk : rows-prefix;
        const U decoded_rows=prefix ? prefix : (split ? split : rows);
        const bool dense=bulk || prefix || (count==1 && rows>=128 && rows<=8192 && (rows&(rows-1))==0 && !req[2]);
        const U decodes=prefix+split;
        const U kda_rows=rows-decodes;
        const bool irregular=(!sender || online) && count==decodes+1 && kda_rows>=4096;
        const bool regular=(count==1 || prefix) && kda_rows>=128 && kda_rows%16==0;
        // A newly admitted short row must not move a full decode batch
        // back to the online reduction. Amortize the fixed 2064-wide
        // panels over the actual number of selected keys in the batch.
        bool selected=prefix!=0;
        if (decode && rows==count) {
            U keys=0;
            for (U owner=0;owner<count;++owner) {
                U end=req[owner*8+2]+1;
                keys+=end<2048 ? end : 2048;
            }
            selected=keys>=rows*(rows>=3 ? 1024 : 2048);
        }
        U join=length;
        for (U i=0; i<length; ++i) {
            Op op = ops+i*32;
            if (i+1<length) DataCachePreload(gm((__gm__ L*)(op+32)), int64_t(0));
            U code=op[0];
            if (((code==44 || code==45) && !samples) ||
                ((code==2 || code==29 || code==38) && rows<op[30]) ||
                (code==28 && op[16] && post_ok && inline_post(rows,op[16]==2)) ||
                (code==21 && op[28] && !online && (dense || selected) && (!bulk || rows==split+bulk)) ||
                (code>=30 && code<=37 && op[28] &&
                 (code<=33 ? (!dense || (op[27] && (prompt_rows<=2048 || op[27]>=prompt_rows))) : !(selected || panels)))) {
                if ASCEND_IS_AIV {
                    // The last PV may have been paired with an absent
                    // following softmax when this bucket is only partly full.
                    if (i==join) CrossCoreWaitFlag(7);
                    if (trace && !id) trace[3+i]=GetSystemCycle();
                }
                continue;
            }
            if (code==1 && op[25] && selected && decode) {
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag(5);
                    project_typed<BF,float,false,16>(op,rows);
                    PipeBarrier<PIPE_ALL>();
                    CrossCoreSetFlag<0, PIPE_FIX>(6);
                    CrossCoreWaitFlag(6);
                    decoded_qk(op+2*32,rows,req);
                    panel_publish();
                }
                if ASCEND_IS_AIV {
                    CrossCoreSetFlag<2, PIPE_MTE3>(5);
                    Op vt=op+3*32;
                    if (op[25]==2) {
                        dcci((IP)vt[3],cache_line_t::ENTIRE_DATA_CACHE,dcci_dst_t::CACHELINE_OUT);
                        decoded_vt<true>(vt,rows,id,req,0,(FP)vt[5],true);
                    } else decoded_vt(vt,rows,id,req);
                    CrossCoreWaitFlag(7);
                    if (trace && !id) {
                        L done=GetSystemCycle();
                        for (U j=0;j<4;++j) trace[3+i+j]=done;
                    }
                }
                i+=3;
                continue;
            }
            if (code==35 && op[25] && selected && decode) {
                if ASCEND_IS_AIC {
                    pv_values(op,rows,id);
                    panel_publish();
                }
                if ASCEND_IS_AIV {
                    CrossCoreSetFlag<2, PIPE_MTE3>(5);
                    CrossCoreWaitFlag(7);
                    if (trace && !id) {
                        L done=GetSystemCycle();
                        trace[3+i]=done;
                        trace[4+i]=done;
                    }
                }
                i+=1;
                continue;
            }
            if (code==2 && op[25]) {
                short_moe(op,rows,id,trace ? trace+3+i : nullptr);
                i+=9;
                continue;
            }
            if (code==48) {
                if (!op[28] || selected || panels) panel_attention(op,decoded_rows,id,req,0);
                if ASCEND_IS_AIV { if (trace && !id) trace[3+i]=GetSystemCycle(); }
                continue;
            }
            if (code==21 && online && op[28]) {
                if ASCEND_IS_AIV {
                    sparse(op,split,id,req,split,0,0);
                }
            }
            if (code==21 && panel_prompt(op,req,count,split)) {
                panel_attention(op,rows,id,req+split*8,split);
                if ASCEND_IS_AIV { if (trace && !id) trace[3+i]=GetSystemCycle(); }
                continue;
            }
            if (code==12 && op[12] && (regular || irregular ||
                    (!sender && op[17] && count==1 && req[2] && rows>=96))) {
                // A pairwise handshake per coefficient bank replaces the
                // one-projection join for this mixed Cube/Vector command.
                if ASCEND_IS_AIC { chunk::consume(op,kda_rows/16*16,req+decodes*8); }
                if ASCEND_IS_AIV {
                    chunk::produce(op,kda_rows/16*16,req,count,id);
                    SyncAll<true>();
                    if (trace && !id) trace[3+i]=GetSystemCycle();
                }
                continue;
            }
            bool cube = (code>=1 && code<=3) || code==30 || code==31 || code==34 || code==35 || code==40 || code==44;
            if ASCEND_IS_AIC {
                if (!cube) continue;
                if (decode && (code==1 || code==3) && op[24]) {
                    if (code==3) compact_projection<true>(op,rows);
                    else compact_projection<false>(op,rows);
                } else if (decode && rows<=8 && (code==2 || code==3) && op[13]) {
                    project_router(op,rows);
                } else if (code==44 && decode && samples<=16 && op[4]==4096 && op[5]==38720) {
                    // The first 20 vocabulary panels each own 128 columns.
                    // Warm the first wave while TP4 and final norm finish.
                    LocalTensor<BF> hot(TPosition::B1,0,128*1024);
                    auto w=gm((Ptr)op[2]+id*128*4096);
                    for (U j=0;j<4;++j) DataCopy(hot,w[j*128*1024],128*1024);
                    // All scratch writes must retire before the projection
                    // reuses the same L1 bytes for both A and B.
                    PipeBarrier<PIPE_MTE2>();
                    CrossCoreWaitFlag(5);
                    project_typed<BF,float>(op,samples);
                } else if (decode && code==1 && prefetch_kda(op,rows)) {
                    project_prefetch(op,rows);
                } else {
                    CrossCoreWaitFlag(5);
                    if (code==44) project_typed<BF,float>(op,samples);
                    else if (code==40 && rows>=256) qkv_pairs<true>(op,rows);
                    else if (code==40) project_typed<BF,float,false,1,true>(op,rows);
                    else if (code==34) decoded_qk(op,decoded_rows,req);
                    else if (code==35) decoded_pv(op,decoded_rows);
                    else if (code==31) qk(op,prompt_rows,req+attn_start*8,attn_start);
                    else if (code==30) pv(op,prompt_rows,attn_start);
                    else project(op,rows);
                }
                PipeBarrier<PIPE_ALL>();
                CrossCoreSetFlag<0, PIPE_FIX>(6);
                CrossCoreWaitFlag(6);
                CrossCoreSetFlag<2, PIPE_MTE3>(7);
            }
            if ASCEND_IS_AIV {
                if (cube) {
                    CrossCoreSetFlag<2, PIPE_MTE3>(5);
                    if (code==1 && op[16]) kda_inputs(op+32,req,count,id);
                    // A single outstanding projection. The immutable plan
                    // may schedule independent vector work before its join.
                    if (code==40) {
                        consume_projection(op,rows,id);
                        join=length;
                    } else join=i+U(op[29]);
                } else {
                    switch(code) {
                        case 10: embed(op,rows,id); break;
                        case 28: case 29: case 11:
                            if (op[19]) {
                                if (op[27]) hc_weight_slice(op,rows,id);
                                else if (rows>=3 && rows<=8) hc_early_weight(op,rows,id);
                                barrier(op+17,id,0);
                            }
                            mhc(op,rows,id);
                            break;
                        case 12: kda(op,rows,id,req,count,prefix+split); break;
                        case 14: quant_input(op,rows,id); break;
                        case 15: swiglu(op,rows,id); break;
                        case 16: output_bf(op,rows,id); break;
                        case 17: tp4(op,rows,id,0,op[31]>128,op[15] && post_ok && inline_post(rows,op[19]==1) ? op+15 : nullptr); break;
                        case 19: latent(op,rows,id); break;
                        case 20: indexer(op,rows,id,req,count); break;
                        case 21:
                            sparse(op,rows,id,req,count,op[28] ? split : 0,op[28] ? bulk : 0);
                            break;
                        case 22: route(op,rows,id); break;
                        case 23: grouping(op,rows,id); break;
                        case 24: gather(op,rows,id); break;
                        case 25: expert_act(op,rows,id); break;
                        case 26: combine(op,rows,id); break;
                        case 47: combine_live(op,rows,id); join=length; break;
                        case 27: publish(op,rows,id,rounds ? 0 : U(status[11])); break;
                        case 32: transpose_kv(op,prompt_rows,id,req+attn_start*8); break;
                        case 33:
                            if (prompt_rows>2048) masked_softmax(op,prompt_rows,id,attn_start);
                            else causal(op,prompt_rows,id);
                            break;
                        case 36: decoded_vt(op,decoded_rows,id,req); break;
                        case 37: decoded_softmax(op,decoded_rows,id,req); break;
                        case 38: stage_copy(op,rows,id); break;
                        case 39: route_one(op,rows,id); break;
                        case 41: finish_comb(op,rows,id); break;
                        case 42: unpack_shards(op,rows,id,U(status[18])); break;
                        case 43: final_hidden(op,rows,id,req,count); break;
                        case 45: local_top(op,samples,id); break;
                        case 46: feedback_top(op,samples,id,req,count,queue,item,status); break;
                        case 49: wire::isolated(op,id); break;
                        default: return;
                    }
                    SyncAll<true>();
                }
                if (i==join) CrossCoreWaitFlag(7);
                if (trace && !id) trace[3+i]=GetSystemCycle();
            }
        }
        if (!rounds && queue[22]) {
            // A late transport rejection must also release the Cube workers.
            // Otherwise they enter the next command and wait for a new ticket.
            if ASCEND_IS_AIV {
                wire::end(queue,item,status,req,id);
                CrossCoreSetFlag<2, PIPE_MTE3>(4);
            }
            if ASCEND_IS_AIC { CrossCoreWaitFlag(4); }
            sync_cache(status);
            if (status[0]==INVALID) {
                if ASCEND_IS_AIV { if (!id) complete(queue,slot,step+1,status,trace,0); }
                return;
            }
        }
        if ASCEND_IS_AIV { if (!rounds && !id) complete(queue,slot,step+1,status,trace,length); }
    }
}
}

extern "C" __global__ __aicore__ void glm_mega(GM_ADDR plan, GM_ADDR queue, uint32_t rounds) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        glm::execute((glm::Op)plan,(glm::Op)queue,rounds);
    } else {
        glm::execute((glm::Op)plan,(glm::Op)queue,rounds);
    }
}
