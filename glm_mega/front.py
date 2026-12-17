"""PP0 descriptor construction. All tensor addresses are bound at load time."""
import torch

from .cube import pack, pack_hc, emit_hc
from .runtime import Program
from .weights import EMBED, PREFIX

BF = torch.bfloat16
FP = torch.float32
H = 4096


class Exchange:
    def __init__(self, ranks, size, *, buffers=2):
        if len(ranks) != 4:
            raise ValueError("TP4 requires four ranks")
        self.control = [d.alloc(256, peer=True, zero=True) for d in ranks]
        self.values = [[d.alloc(2*size*H, peer=True, zero=True) for d in ranks] for _ in range(buffers)]
        self.parts = [[d.alloc(2*size*H//4, peer=True, zero=True) for d in ranks] for _ in range(2)]

    def registration(self, dev, size):
        if len(self.values)!=2:
            raise ValueError("resident exchange requires two slots")
        self_test=dev.put(torch.full((40,32),-1,dtype=torch.int32))
        table=dev.put(torch.tensor([dev.rank,*self.control,*self.values[0],*self.values[1],
                                    *self.parts[0],*self.parts[1],size,self_test],dtype=torch.int64))
        return table,self_test

    def check(self, ranks, count):
        for d, addr in zip(ranks, self.control):
            status = d.get(addr, (2,32), torch.int32)
            if status[0,0] != count or status[:,1].any():
                raise RuntimeError(f"rank {d.rank} TP status {status[:, :2]}")


class Front(Program):
    def __init__(self, dev, weights, size, slots, exchange=None, *, capture=False):
        super().__init__(dev)
        self.weights, self.size, self.slots = weights, size, slots
        self.exchange, self.capture = exchange, capture
        self.r = dev.rank
        self.depth = 0
        self.buffers = {}
        self.watches = {}
        self.state = {}
        self.layer = 0

    def w(self, key):
        return self.weights.get(f"{PREFIX}layers.{self.layer}.{key}", self.r, runtime=True)

    def scratch(self, name, width, dtype=BF, rows=None):
        shape = (rows or self.size, width)
        key = (name, shape, dtype)
        if key not in self.buffers or self.capture:
            self.buffers[key] = self.dev.alloc(shape[0]*width*dtype.itemsize)
        return self.buffers[key]

    def watch(self, name, ptr, width, dtype=BF):
        if self.capture:
            self.watches[f"{self.layer}.{name}"] = (ptr, width, dtype)
        return ptr

    def read(self, n):
        return {name:self.dev.get(ptr, (n,width), dtype)
                for name,(ptr,width,dtype) in self.watches.items()}

    def linear(self, name, x, w, *, y=None, ldx=None, ldy=None, fp32=False):
        n,k = w.shape
        code = 3 if w.dtype == torch.int8 else 2 if fp32 else 1
        dtype = {1:BF, 2:FP, 3:torch.int32}[code]
        if y is None:
            y = self.scratch(name, n, dtype)
        addr = self.dev.put(pack(w))
        self.add(f"{self.layer}.{name}", code, x, addr, y, k, n, ldy or n, ldx or k)
        return self.watch(name, y, n, dtype)

    def projections(self,x,items,*,ldx):
        """Two independent KDA inputs or three DSA projections of one input."""
        names,mats=zip(*items)
        widths=tuple(w.size(0) for w in mats)
        k=mats[0].size(1)
        if (widths,k,ldx) not in (((2048,2048),128,6416),((128,128,32),4096,4096)):
            raise ValueError("invalid projection group")
        if any(w.dtype!=BF or w.shape[1]!=k for w in mats):
            raise ValueError("inconsistent projection group")
        dst=[self.watch(key,self.scratch(key,n),n) for key,n in zip(names,widths)]
        n=2048 if len(items)==2 else 288
        packed=self.dev.put(torch.cat([pack(w) for w in mats]))
        self.add(f"{self.layer}."+"_".join(names),1,x,packed,dst[0],k,n,n,ldx,0,len(items),*dst[1:])
        return dst

    def embed(self, ids):
        if ids.min() < 0 or ids.max() >= 154880 or ids.numel()>self.size:
            raise ValueError("invalid tokens")
        self.ids = self.dev.alloc(4*self.size)
        self.dev.put(ids.int(), self.ids)
        self.error = self.dev.alloc(32, zero=True)
        y = self.scratch("embedding", H)
        self.add("embedding", 10, self.ids, self.dev.put(self.weights[EMBED]), y, self.error)
        return self.watch("embedding", y, H), 0, 0, 0

    def mhc(self, state, kind):
        prefix = kind+"_hc."
        norm = "input_layernorm" if kind == "attn" else "post_attention_layernorm"
        params = [self.dev.put(self.w(key)) for key in
                  (prefix+"fn", prefix+"scale", prefix+"base", norm+".weight")]
        out = []
        for field, width, dtype in (("pre",H,BF), ("residual",4*H,BF), ("post",4,FP), ("comb",16,FP)):
            ptr = self.scratch(field, width, dtype)
            out.append(self.watch(kind+"."+field, ptr, width, dtype))
        if getattr(self,"joint",False) and self.ops and self.ops[-1][0]==17:
            if not hasattr(self,"hc_columns"):
                self.hc_columns={}
                self.hc_terms=self.scratch("hc_terms",3200,FP,rows=4)
                order=torch.arange(3200,dtype=torch.int32).view(16,25,2,4)
                self.hc_order=self.dev.put(order.permute(2,1,0,3).contiguous()*4)
            # First reduce across the two halves, then within a 64-wide lane.
            w=self.w(prefix+"fn").reshape(24,2,2,16,256)
            self.hc_columns[params[0]]=self.dev.put(w.permute(3,1,0,2,4).contiguous())
        self.add(f"{self.layer}.{kind}.mhc", 11, *state, *params, *out, self.scratch("dots",200,FP,rows=16))
        self.ops[-1][17]=16  # Number of rows reserved for independent dot products.
        if self.size>=128:
            matrix=self.dev.put(pack_hc(self.w(prefix+"fn").bfloat16()))
            partial=self.scratch("hc_parts",512,FP)
            emit_hc(self,len(self.ops)-1,out,matrix,partial,128)
        return tuple(out)

    def local(self, name):
        if self.exchange is None:
            return self.scratch(name, H)
        return self.exchange.values[self.depth%len(self.exchange.values)][self.r]

    def reduce(self, name, y):
        if self.exchange is None:
            raise ValueError("incomplete group")
        e, i = self.exchange, self.depth%len(self.exchange.values)
        if y != e.values[i][self.r]:
            raise ValueError("wrong peer slot")
        z = self.scratch("tp_output", H)
        self.add(f"{self.layer}.{name}.tp", 17, self.r, *e.control, *e.values[i], *e.parts[i%2], z)
        self.depth += 1
        return self.watch(name+".output", z, H)

    def kda(self, x, initial=None):
        def w(key):
            return self.w("self_attn."+key)
        names = ["q","k","v","b","forget_gate.f_a","g_a"]
        combined = torch.cat([w(c+"_proj.weight") for c in names])
        qkv = self.linear("qkvbfg", x, combined)
        a,g=self.projections(qkv+2*6160,[("forget",w("forget_gate.f_b_proj.weight")),
                                         ("gate",w("g_b_proj.weight"))],ldx=6416)
        conv = torch.stack([w(c+"_conv1d.weight") for c in "qkv"]).view(3,16,128,4)
        filters = self.dev.put(conv.permute(3,0,1,2))
        params = [self.dev.put(w(key)) for key in
                  ("forget_gate.A_log","forget_gate.dt_bias","o_norm.weight")]
        history = []
        for name, shape, dtype in (("conv",(3,3,16,128),BF), ("vk",(16,128,128),FP)):
            t = torch.zeros((self.slots,*shape),dtype=dtype)
            if initial is not None:
                for slot, data in enumerate(initial):
                    if data is not None:
                        t[slot] = data[name].chunk(4,-2 if name == "conv" else -3)[self.r]
            ptr = self.dev.put(t)
            history.append(ptr)
            self.state[f"{self.layer}.{name}"] = (ptr,t.shape,dtype)
        y = self.scratch("kda",2048)
        self.add(f"{self.layer}.kda",12,qkv,a,g,filters,*params,*history,y)
        self.watch("kda",y,2048)
        peer = self.linear("o_proj", y, w("o_proj.weight"), y=self.local("attn"))
        if self.exchange is not None and self.size >= 1024:
            local = self.scratch("o_stage", H)
            self.ops[-1][12] = local
            self.ops[-1][30] = 1024
            self.add(f"{self.layer}.stage_copy", 38, local, peer)
            self.ops[-1][30] = 1024
        return peer

    def dense(self, x, prefix="mlp."):
        width = 3072 if self.layer<3 else 512
        q = self.scratch("q", H, torch.int8)
        s = self.scratch("scale", 8, FP)
        self.add(f"{self.layer}.quant",14,x,q,s,H)
        self.watch("quant",q,H,torch.int8)
        self.watch("scale",s,8,FP)
        def pair(name):
            return torch.cat([self.w(prefix+c+"_proj."+name) for c in ("gate","up")])
        gu = self.linear("gate_up",q,pair("weight"))
        down = self.scratch("activation",width,torch.int8)
        t = self.scratch("down_scale",8,FP)
        self.add(f"{self.layer}.swiglu",15,gu,self.dev.put(pair("weight_scale")),s,down,t,width)
        self.watch("activation",down,width,torch.int8)
        self.watch("down_scale",t,8,FP)
        acc = self.linear("down",down,self.w(prefix+"down_proj.weight"))
        y = self.local("ffn") if self.layer<3 else self.scratch("shared",H)
        self.add(f"{self.layer}.dequant",16,acc,self.dev.put(self.w(prefix+"down_proj.weight_scale")),t,y,H)
        if self.layer < 3:
            return self.watch("dense",y,H)
        return self.watch("shared",y,H), q, s

    def layers(self, ids, depth, initial=None, *, batch=None):
        if not 1 <= depth <= 24 or (depth>3 and batch is None):
            raise ValueError("invalid PP0 layer range or missing batch")
        return self.transform(self.embed(ids), range(depth), initial, batch)

    def transform(self, x, layers, initial, batch):
        for i in layers:
            self.layer = i
            h, *carry = self.mhc(x,"attn")
            prev = initial[i] if initial else None
            partial = self.dsa(h,batch,prev) if i%4==3 else self.kda(h,prev)
            a = self.reduce("attn", partial)
            h, *carry = self.mhc((a,*carry),"ffn")
            f = self.reduce("ffn", self.dense(h) if i<3 else self.moe(h))
            x = f, *carry
        return x
