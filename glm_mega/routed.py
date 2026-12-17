"""PP0 descriptors for sparse attention, shared and expert-parallel FFNs."""
import torch

from .cube import pack, pack_kv
from .front import Front, BF, FP, H

I8, I32 = torch.int8, torch.int32


def overlap_moe(ops, labels, *, pipeline=False):
    """Delay the AIV wait only across the named, independent operations."""
    expected=(2,22,23,14,3,15,3,16,24,3,25,3,26)
    if tuple(op[0] for op in ops)!=expected or any(op[29] for op in ops):
        raise ValueError("unexpected MoE dependencies")
    # Each multi-op group starts with a Cube command. Slot 29 counts
    # vector commands before the AIV waits for that projection.
    if pipeline:
        # Gather before expert up. Shared down runs during expert activation,
        # which must finish before expert down can reuse the up buffer.
        groups=((0,3),(4,1,2,8),(9,5),(6,10),(11,7),(12,))
    else:
        groups=((0,3),(4,1,2),(5,),(6,8),(9,7),(10,),(11,),(12,))
    reordered, names=[],[]
    for group in groups:
        for j in group:
            op=ops[j].copy()
            if j==group[0]:
                op[29]=len(group)-1
            reordered.append(op)
            tag=labels[j]
            if len(group)>1:
                tag=tag+"."+labels[group[0]].rsplit(".",1)[-1]+"_overlap"
            names.append(tag)
    return reordered,names


class Routed(Front):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grouped = {}
        self.caches = {}

    def expert_weights(self):
        # A full expert resides on one and only one rank. The HBM allocations
        # are [expert, packed row panel] and [expert, output channel].
        meta = []
        for names,k in ((("gate","up"),H), (("down",),2048)):
            weights = self.dev.alloc(72*H*k)
            scales = []
            for e in range(72*self.r, 72*(self.r+1)):
                keys = [f"mlp.experts.{e}.{n}_proj.weight" for n in names]
                values = [self.w(key) for key in keys]
                m = values[0] if len(values)==1 else torch.cat(values)
                self.dev.put(pack(m), weights+(e%72)*H*k)
                scales.extend(self.w(key+"_scale") for key in keys)
            meta.extend([weights,self.dev.put(torch.cat(scales))])
        return meta

    def moe(self,x,*,overlap=True,pipeline=True):
        start=len(self.ops)
        logits=self.linear("router",x,self.w("mlp.gate.weight"),fp32=True)
        def buf(name,width,dtype):
            return self.watch(name,self.scratch(name,width,dtype),width,dtype)
        ids,prob,hits=buf("ids",8,I32),buf("prob",8,FP),buf("hits",8,I32)
        table=self.scratch("table",640,I32,rows=1)
        self.add(f"{self.layer}.top8",22,logits,self.dev.put(self.w("mlp.gate.e_score_correction_bias")),ids,prob)
        self.add(f"{self.layer}.group",23,ids,hits,table,self.r,
                 self.scratch("group_counts",72,I32,rows=40))
        shared,q,s=self.dense(x,"mlp.shared_experts.")
        up,up_scale,down,down_scale=self.expert_weights()
        grouped={}
        def expert(name,width,dtype):
            addr=self.scratch("group"+str(dtype),width,dtype,rows=self.size*8)
            grouped["expert_"+name]=(addr,width,dtype)
            return addr
        gq,gs=expert("q",H,I8),expert("scale",8,FP)
        a,t=expert("activation",2048,I8),expert("down_scale",8,FP)
        ab,z=expert("up",H,I32),expert("down",H,I32)
        self.add(f"{self.layer}.gather",24,hits,q,s,gq,gs)
        self.add(f"{self.layer}.expert_up",3,gq,up,ab,H,H,H,H,table)
        self.add(f"{self.layer}.expert_act",25,ids,hits,self.r,ab,up_scale,gs,a,t,table)
        self.add(f"{self.layer}.expert_down",3,a,down,z,2048,H,H,2048,table)
        y=self.local("ffn")
        self.add(f"{self.layer}.combine",26,ids,hits,self.r,prob,z,down_scale,t,shared,y)
        if overlap:
            self.ops[start:],self.labels[start:]=overlap_moe(
                self.ops[start:],self.labels[start:],pipeline=pipeline)
        if self.capture:
            self.grouped[self.layer]=(table,grouped)
        return self.watch("merged",y,H)

    def paged(self,batch,initial):
        table=torch.full((self.slots,8192),-1,dtype=I32)
        sizes=[(r.end+127)//128 for r in batch.requests]
        pages=sum(sizes)
        # Keep each prefix contiguous, place the requests in reverse order.
        kv=self.dev.alloc(pages*128*1024)
        pools=self.dev.alloc(pages*32*256)
        tails=self.dev.alloc(self.slots*3072,zero=True)
        cursor=pages
        for slot,(r,count) in enumerate(zip(batch.requests,sizes)):
            cursor-=count
            table[slot,:count]=torch.arange(cursor,cursor+count,dtype=I32)
            if r.history:
                saved=initial[slot]
                keys,idx,tail=(saved[key] for key in ("kv","pools","tail"))
                if (keys.shape!=(r.history,512) or idx.shape!=(r.history//4,128) or
                    tail.shape!=(r.history%4,2,128) or (keys.dtype,idx.dtype,tail.dtype)!=(BF,BF,FP)):
                    raise ValueError("DSA prefix geometry")
                self.dev.put(keys,kv+cursor*128*1024)
                if len(idx):
                    self.dev.put(idx,pools+cursor*32*256)
                if len(tail):
                    self.dev.put(tail,tails+slot*3072)
        self.caches[self.layer]=batch,table,kv,pools,tails
        return kv,pools,tails,self.dev.put(table),table.size(1)

    def dsa(self,x,batch,initial=None):
        def w(name):
            return self.w("self_attn."+name)
        def idx(name):
            return self.dev.put(w("indexer."+name))
        def buf(key,width,dtype=BF):
            return self.watch(key,self.scratch(key,width,dtype),width,dtype)
        def project(label,src,width,keys):
            a=self.scratch("aq",width,I8)
            s=self.scratch("as",8,FP)
            self.add(f"{self.layer}.{label}.quant",14,src,a,s,width)
            matrices=[w(n+".weight") for n in keys]
            scales=torch.cat([w(n+".weight_scale") for n in keys])
            return self.linear(label,a,torch.cat(matrices)),self.dev.put(scales),s
        def heads(label,src,value=False):
            k,n=(512,256) if value else (256,512)
            dst=buf(label,16*n)
            packed=self.dev.put(pack_kv(w("kv_b_proj.weight"),value))
            self.add(f"{self.layer}.{label}",1,src,packed,dst,k,n,16*n,16*k,0,16)
            return dst
        latent=project("latent",x,H,("q_a_proj","kv_a_proj_with_mqa"))
        qc,kv=buf("qc",1536),buf("kv",512)
        self.add(f"{self.layer}.latent_norm",19,*latent,self.dev.put(w("q_a_layernorm.weight")),
                 self.dev.put(w("kv_a_layernorm.weight")),qc,kv)
        qb=project("q_b",qc,1536,("q_b_proj",))
        q=buf("q",4096)
        self.add(f"{self.layer}.q_dequant",16,*qb,q,4096)
        qa=heads("qa",q)
        ik,ig,iw=self.projections(x,[("ik",w("indexer.wk.weight")),
                                    ("ig",w("indexer.index_kpool_compress_gate")),
                                    ("iw",w("indexer.weights_proj.weight"))],ldx=H)
        iq=self.linear("iq",qc,w("indexer.wq_b.weight"))
        pages=self.paged(batch,initial)
        selected=buf("selected",2056,I32)
        tmp=self.scratch("topk",1024,FP,rows=40)
        paired=getattr(self,"joint_front",False)
        self.add(f"{self.layer}.indexer",20,ik,ig,iq,iw,kv,idx("k_norm.weight"),idx("k_norm.bias"),
                 idx("index_kpool_compress_ape"),*pages,selected,tmp,int(paired or self.layer>=24))
        att=buf("attention",8192)
        # Joint and PP1 continuations share V across the heads of each query.
        self.add(f"{self.layer}.sparse",21,qa,pages[0],selected,pages[3],pages[4],att,
                 2 if paired else int(self.layer>=24))
        first=len(self.ops)-1
        # The prompt uses the larger buffer for logits, decode for the
        # transposed V. In a mixed batch prompt PV joins before decode QK.
        from .decoded import emit as decode_attention,DEPTH
        cap=min(self.size,64)
        big=self.scratch("attn_big",DEPTH,FP,rows=cap*512)
        small=self.scratch("attn_small",max(cap*16*DEPTH,512*self.size),FP,rows=1)
        if (paired or self.layer>=24) and self.size>=128:
            # The prompt releases both buffers before the leading decodes.
            self.ops[first][8:11]=[small,big,att]
        if self.size>=128:
            from .causal import emit
            emit(self,self.layer,qa,pages[0],pages[3],pages[4],big,small,att,selected=selected,limit=self.size)
        decode_attention(self,self.layer,qa,pages[0],selected,pages[3],pages[4],small,big,att)
        for op in self.ops[first:]:
            op[28]=1
        v=heads("values",att,True)
        z=project("out_acc",v,4096,("o_proj",))
        y=self.local("attn")
        self.add(f"{self.layer}.o_dequant",16,*z,y,H)
        return self.watch("o_proj",y,H)

    def read(self,n):
        out=super().read(n)
        for layer,(ptr,group) in self.grouped.items():
            table=self.dev.get(ptr,(1,640),I32)
            out[f"{layer}.table"]=table
            h=int(table[0,608])
            if not 0<=h<=8*n:
                raise ValueError("invalid hit count")
            for name,(addr,width,dtype) in group.items():
                out[f"{layer}.{name}"]=self.dev.get(addr,(h,width),dtype) if h else torch.empty(0,width,dtype=dtype)
        for layer,(batch,table,kv,pools,tails) in self.caches.items():
            for slot,r in enumerate(batch.requests):
                for name,addr,width,dtype,size,unit in (("kv",kv,512,BF,r.end,128),
                                                      ("pools",pools,128,BF,r.end//4,32)):
                    blocks=[]
                    for j in range((size+unit-1)//unit):
                        start=int(table[slot,j])*unit*width*dtype.itemsize
                        blocks.append(self.dev.get(addr+start,(min(unit,size-j*unit),width),dtype))
                    out[f"{layer}.{name}.{slot}"]=torch.cat(blocks) if blocks else torch.empty(0,width,dtype=dtype)
                tail=self.dev.get(tails+slot*3072,(3,2,128),FP)
                out[f"{layer}.tail.{slot}"]=tail[:r.end%4].clone()
        return out

    def publish(self, boundary, *, double=False):
        from .protocol import ROW_BYTES
        self.shards = tuple(self.dev.alloc(self.size*(ROW_BYTES//4))
                            for _ in range(2 if double else 1))
        self.shard = self.shards[0]  # Single-bank static probes.
        self.add("boundary",27,*boundary,self.shard,self.r,*self.shards[1:])

    def restore(self, batch, ids, initial):
        """Restore an independent input snapshot into the existing slot layout."""
        if (len(batch.requests) != self.slots or batch.graph>self.size or
                ids.numel()!=batch.n or ids.min()<0 or ids.max()>=154880):
            raise ValueError("incompatible replay batch")
        self.dev.put(ids.int(), self.ids)
        for key,(ptr,shape,dtype) in self.state.items():
            layer,field=key.split(".")
            x=torch.zeros(shape,dtype=dtype)
            for j,saved in enumerate(initial[int(layer)]):
                if saved:
                    x[j]=saved[field].chunk(4,-2 if field=="conv" else -3)[self.r]
            self.dev.put(x,ptr)
        for layer,(_,table,kv,pools,tails) in self.caches.items():
            for j,r in enumerate(batch.requests):
                pages=(r.end+127)//128
                off=int(table[j,0])
                if off<0 or not torch.equal(table[j,:pages],torch.arange(off,off+pages,dtype=I32)):
                    raise ValueError("snapshot exceeds reserved pages")
                if r.history:
                    saved=initial[layer][j]
                    self.dev.put(saved["kv"],kv+off*128*1024)
                    if r.history>=4:
                        self.dev.put(saved["pools"],pools+off*32*256)
                    if r.history%4:
                        self.dev.put(saved["tail"],tails+j*3072)
            self.caches[layer]=batch,table,kv,pools,tails
