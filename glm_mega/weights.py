"""Strict CPU loader for the GLM-5.3-Flash W8A8 text snapshot.

python -m glm_mega.weights audits the checkpoint and prints a capacity ledger.
The two rotation files document an offline transform. Neither is a text input.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path

import torch
import yaml
from safetensors import safe_open

from .budget import OWNERS

MODEL = Path("GLM-5.3-Flash-w8a8")
PREFIX = "model.language_model."
EMBED = PREFIX + "embed_tokens.weight"
NORM = PREFIX + "norm.weight"
HEAD = "lm_head.weight"
H = 4096
KDA_STATE = 4 * 16 * 128**2 + 2 * 3 * 3 * 2048
DTYPE = {"I8": torch.int8, "BF16": torch.bfloat16, "F32": torch.float32}


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Spec:
    stage: int
    shape: tuple[int, ...]
    dtype: str = "BF16"
    axis: int | None = None       # TP split, in checkpoint [output, input] order
    owner: int | None = None      # EP, a complete expert on exactly one rank
    promote: bool = False         # BF16 on disk, FP32 in the resident model

    @property
    def local_shape(self):
        shape = list(self.shape)
        if self.axis is not None:
            shape[self.axis] //= 4
        return tuple(shape)

    @property
    def runtime_dtype(self):
        return "F32" if self.promote else self.dtype

    @property
    def resident_bytes(self):
        return prod(self.local_shape) * DTYPE[self.runtime_dtype].itemsize


def _schema():
    """Expected text tensors. The offset tensors are checked before omission."""
    specs = {EMBED: Spec(0, (154880, H)), NORM: Spec(1, (H,)),
             HEAD: Spec(1, (154880, H), axis=0)}

    for layer in range(45):
        base = f"{PREFIX}layers.{layer}."
        stage = int(layer >= 24)

        def add(name, *shape, dtype="BF16", axis=None, owner=None, promote=False):
            specs[base + name] = Spec(stage, shape, dtype, axis, owner, promote)

        def quant(name, out_dim, in_dim, axis=None, owner=None):
            add(name + ".weight", out_dim, in_dim, dtype="I8", axis=axis, owner=owner)
            for suffix in ("_scale", "_offset"):
                add(name + ".weight" + suffix, out_dim, 1, dtype="F32",
                    axis=0 if axis == 0 else None, owner=owner)

        for part in ("attn_hc.", "ffn_hc."):
            add(part + "fn", 24, 4 * H, promote=True)
            add(part + "base", 24, promote=True)
            add(part + "scale", 3, promote=True)
        add("input_layernorm.weight", H)
        add("post_attention_layernorm.weight", H)
        a = "self_attn."
        if layer % 4 == 3:
            quant(a + "q_a_proj", 1536, H)
            quant(a + "kv_a_proj_with_mqa", 512, H)
            quant(a + "q_b_proj", 16384, 1536, axis=0)
            quant(a + "o_proj", H, 16384, axis=1)
            add(a + "q_a_layernorm.weight", 1536)
            add(a + "kv_a_layernorm.weight", 512)
            add(a + "kv_b_proj.weight", 32768, 512, axis=0)
            ix = a + "indexer."
            add(ix + "wq_b.weight", 4096, 1536)
            add(ix + "wk.weight", 128, H)
            add(ix + "weights_proj.weight", 32, H)
            add(ix + "index_kpool_compress_gate", 128, H)
            add(ix + "index_kpool_compress_ape", 4, 128, promote=True)
            add(ix + "k_norm.weight", 128, promote=True)
            add(ix + "k_norm.bias", 128, promote=True)
        else:
            for p in "qkv":
                add(a + p + "_proj.weight", 8192, H, axis=0)
                add(a + p + "_conv1d.weight", 8192, 1, 4, axis=0)
            add(a + "b_proj.weight", 64, H, axis=0)
            add(a + "o_norm.weight", 128)
            add(a + "o_proj.weight", H, 8192, axis=1)
            add(a + "forget_gate.A_log", 64, axis=0, promote=True)
            add(a + "forget_gate.dt_bias", 8192, axis=0, promote=True)
            for p in ("forget_gate.f", "g"):
                add(a + p + "_a_proj.weight", 128, H)
                add(a + p + "_b_proj.weight", 8192, 128, axis=0)

        def mlp(prefix, width, owner=None):
            for proj in ("gate", "up"):
                quant(prefix + proj + "_proj", width, H,
                      0 if owner is None else None, owner)
            quant(prefix + "down_proj", H, width,
                  1 if owner is None else None, owner)

        if layer < 3:
            mlp("mlp.", 12288)
        else:
            add("mlp.gate.weight", 288, H)
            add("mlp.gate.e_score_correction_bias", 288, dtype="F32")
            mlp("mlp.shared_experts.", 2048)
            for expert, rank in enumerate(OWNERS):
                mlp(f"mlp.experts.{expert}.", 2048, rank)
    return specs


def _validate_config(text, recipe, desc):
    kda = [i for i in range(45) if i % 4 != 3]
    dsa = [i for i in range(45) if i % 4 == 3]
    expected = dict(
        model_type="glm5_next_text", dtype="bfloat16", num_hidden_layers=45,
        hidden_size=H, vocab_size=154880, tie_word_embeddings=False,
        intermediate_size=12288, moe_intermediate_size=2048, first_k_dense_replace=3,
        n_routed_experts=288, n_shared_experts=1, num_experts_per_tok=8,
        scoring_func="sigmoid", norm_topk_prob=True, routed_scaling_factor=2.5,
        moe_router_dtype="float32", topk_method="noaux_tc", n_group=1,
        num_attention_heads=64, q_lora_rank=1536, kv_lora_rank=512,
        qk_nope_head_dim=256, qk_rope_head_dim=0, v_head_dim=256,
        index_head_dim=128, index_kpool=4, index_n_heads=32, index_topk=2048,
        index_kpool_compress=True, index_kpool_always_select_tail=True,
        mhc=True, hc_mult=4, hc_sinkhorn_iters=20, max_position_embeddings=2**20,
        mlp_layer_types=["dense"] * 3 + ["sparse"] * 42,
        layer_types=["linear_attention" if i in kda else "deepseek_sparse_attention"
                     for i in range(45)],
    )
    for key, value in expected.items():
        _check(text[key] == value, f"text_config.{key} != {value}")
    linear = text["linear_attn_config"]
    for key, value in dict(kda_layers=kda, full_attn_layers=dsa, num_heads=64,
                           head_dim=128, short_conv_kernel_size=4).items():
        _check(linear[key] == value, f"linear_attn_config.{key} != {value}")
    rotation, smooth, quant = recipe["spec"]["process"]
    _check(rotation["type"] == "quarot" and rotation["online"] is False
           and not rotation["down_proj_online_layers"] and rotation["max_tp_size"] >= 4
           and smooth["type"] == "flex_smooth_quant" and quant["type"] == "linear_quant"
           and desc["is_rot_used"] and desc["model_quant_type"] == "W8A8_DYNAMIC"
           and desc["group_size"] == 0, "unsupported rotation or quantization")
    for part, scope in (("act", "per_token"), ("weight", "per_channel")):
        _check(quant["qconfig"][part] == dict(dtype="int8", scope=scope,
                                               symmetric=True, method="minmax"), part)


def _verify_channel_params(name, scale, offset):
    low, high = torch.aminmax(scale)
    _check(0 < low.item() <= high.item() < float("inf"), f"{name}: invalid scale")
    _check(not torch.count_nonzero(offset).item(), f"{name}: nonzero offset")


class Weights:
    """Memory-mapped read-only views. Use runtime=True for device storage dtype.

    TP inputs to down_proj and DSA o_proj are local slices. Their output
    channel scales are replicated. Routed experts never take a TP slice.
    """

    def __init__(self, root=MODEL):
        self.root = Path(root)
        _check(not any(self.root.rglob("*.part")), "unfinished download")
        self.config = json.loads((self.root / "config.json").read_bytes())["text_config"]
        desc = json.loads((self.root / "quant_model_description.json").read_bytes())
        recipe = yaml.safe_load((self.root / "GLM-5.3-Flash_best_practice.yaml").read_bytes())
        _validate_config(self.config, recipe, desc)
        self.specs = _schema()
        index = json.loads((self.root / "quant_model_weights.safetensors.index.json").read_bytes())
        self._map = index["weight_map"]
        files = {f"quant_model_weights-{i:05d}-of-00084.safetensors" for i in range(1, 85)}
        _check(set(self._map.values()) == files | {"rot.safetensors"}, "incomplete shard list")
        self._files = {}
        counts = Counter()
        data_bytes = 0
        params = []
        seen = set()
        self._layers = [[] for _ in range(45)]
        for fn in sorted(files | {"rot.safetensors"}):
            # safe_open validates header offsets and exact data extent before mmap.
            reader = safe_open(self.root / fn, framework="pt", device="cpu")
            self._files[fn] = reader
            for key in reader.keys():
                _check(self._map.get(key) == fn and key not in seen, f"bad index: {key}")
                seen.add(key)
                meta = reader.get_slice(key)
                shape, dtype = tuple(meta.get_shape()), meta.get_dtype()
                if key == "rot.weight":
                    _check(shape == (H, H) and dtype == "BF16" and fn == "rot.safetensors", key)
                    continue
                data_bytes += prod(shape) * DTYPE[dtype].itemsize
                dynamic = dtype == "I8" or key.endswith((".weight_scale", ".weight_offset"))
                _check(desc[key] == ("W8A8_DYNAMIC" if dynamic else "FLOAT"), key)
                if key.startswith(("model.visual.", PREFIX + "layers.45.")):
                    continue
                spec = self.specs[key]
                _check((shape, dtype) == (spec.shape, spec.dtype),
                       f"{key}: {shape} {dtype} vs {spec}")
                counts[dtype] += 1
                if key.startswith(PREFIX + "layers."):
                    self._layers[int(key.split(".")[3])].append(key)
                if dtype == "I8":
                    params.append(key)
        _check(seen == self._map.keys() and self.specs.keys() <= seen,
               "missing tensors in checkpoint")
        _check(data_bytes == index["metadata"]["total_size"], "checkpoint size mismatch")
        for name in params:
            _verify_channel_params(name, self[name + "_scale"], self[name + "_offset"])
        self.dtypes = counts
        self.quantized = len(params)

    def __getitem__(self, name):
        return self.get(name)

    def get(self, name, rank=None, *, runtime=False):
        spec = self.specs[name]
        if rank is not None:
            _check(rank in range(4) and spec.owner in (None, rank), f"rank {rank}: {name}")
        if runtime and name.endswith(".weight_offset"):
            raise KeyError(f"verified zero offsets are omitted: {name}")
        tensor = self._files[self._map[name]].get_tensor(name)
        if rank is not None and spec.axis is not None:
            size = spec.local_shape[spec.axis]
            tensor = tensor.narrow(spec.axis, rank * size, size)
        if runtime and spec.promote:
            tensor = tensor.float()
        return tensor

    def layer(self, index, rank=None, *, runtime=False):
        _check(index in range(45), f"invalid text layer {index}")
        prefix = f"{PREFIX}layers.{index}."
        return {k[len(prefix):]: self.get(k, rank, runtime=runtime)
                for k in self._layers[index]
                if (rank is None or self.specs[k].owner in (None, rank))
                and not (runtime and k.endswith(".weight_offset"))}

    def resident(self, stage, rank):
        """Iterate in the same order used by the capacity ledger."""
        _check(stage in (0, 1) and rank in range(4), "invalid stage or rank")
        for key, spec in self.specs.items():
            if (spec.stage == stage and spec.owner in (None, rank)
                    and not key.endswith(".weight_offset")):
                yield key, spec

    def manifest(self):
        """One record per resident tensor. A null owner means all four ranks."""
        for name, spec in self.specs.items():
            if not name.endswith(".weight_offset"):
                yield dict(name=name, source=self._map[name], stage=spec.stage,
                           owner=spec.owner, tp_axis=spec.axis, shape=spec.shape,
                           local_shape=spec.local_shape, dtype=spec.dtype,
                           runtime_dtype=spec.runtime_dtype, bytes=spec.resident_bytes)

    def audit(self):
        """Touch one loaded view for each text tensor and both rotation files."""
        for name, spec in self.specs.items():
            tensor = self[name]
            _check(tuple(tensor.shape) == spec.shape and tensor.dtype == DTYPE[spec.dtype], name)
        _check(torch.all(self[NORM] == 1).item(), "offline final norm not folded")
        with safe_open(self.root / "optional/quarot.safetensors", framework="pt") as f:
            q = f.get_tensor("global_rotation")
            _check(q.shape == (H, H) and q.dtype == torch.float32
                   and torch.all(q.abs() == 1 / 64).item(), "global_rotation")
            _check(torch.equal(q.T @ q, torch.eye(H)), "non-orthogonal rotation")
        rot = self._files["rot.safetensors"].get_tensor("rot.weight")
        _check(torch.isfinite(rot).all().item(), "rot.weight")
        return {"text_tensors": len(self.specs), "on_disk_dtypes": self.dtypes,
                "quantized_matrices": self.quantized, "nonzero_offsets": 0,
                "rotation": "offline", "experts_per_rank": Counter(OWNERS)}


def capacity(weights, stage, rank, lengths, *, page_tokens=128, alignment=512,
             graph_bytes=None, slot_bytes=None, workspace_bytes=None,
             available_bytes=None):
    """Per-rank bytes, including reservations in lengths. Never infer free HBM.

    One int32 page ID per layer per physical page. Reserve 3 FP32 K/gate pairs
    per request/DSA layer in addition to a BF16 pool slot per four KV entries.
    Inputs for graphs, communication slots and workspace are allocator totals.
    """
    _check(len(lengths) <= 128 and all(0 <= n <= 2**20 for n in lengths), "request size")
    _check(page_tokens > 0 and page_tokens % 4 == 0 and alignment > 0, "page or alignment")

    def align(n):
        return (n + alignment - 1) // alignment * alignment

    experts = others = padding = 0
    for _, spec in weights.resident(stage, rank):
        size = spec.resident_bytes
        padding += align(size) - size
        if spec.owner is None:
            others += size
        else:
            experts += size
    kda, dsa = ((18, 6), (16, 5))[stage]
    layers = len(lengths) * dsa
    pages = sum((n + page_tokens - 1) // page_tokens for n in lengths) * dsa
    kv, pool = 1024 * page_tokens, 256 * (page_tokens // 4)
    counts = dict(experts=experts, other_weights=others, weights_padding=padding,
                  kda=kda * len(lengths) * align(KDA_STATE),
                  kv=pages * align(kv), index_pool=pages * align(pool),
                  tail=layers * align(3 * 1024), page_table=align(4 * pages),
                  graphs=graph_bytes, slots=slot_bytes, workspace=workspace_bytes)
    _check(all(n is None or n >= 0 for n in (*counts.values(), available_bytes)), "bytes")
    known = sum(n for n in counts.values() if n is not None)
    total = None if None in counts.values() else known
    admitted = None if None in (available_bytes, total) else total <= available_bytes
    return dict(stage=stage, rank=rank, bytes=counts, known_bytes=known, total_bytes=total,
                available_bytes=available_bytes, admitted=admitted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=MODEL)
    parser.add_argument("--manifest", type=Path, help="write resident tensor layout as JSONL")
    args = parser.parse_args()
    w = Weights(args.root)
    audit = w.audit()
    if args.manifest:
        with args.manifest.open("w") as stream:
            for item in w.manifest():
                print(json.dumps(item, separators=(",", ":")), file=stream)
    print(json.dumps(dict(audit=audit,
                          capacity={case: [capacity(w, s, r, lengths)
                                           for s in range(2) for r in range(4)]
                                    for case, lengths in (("1x1M", [2**20]),
                                                          ("128x4096", [4096]*128))}),
                     indent=2))
