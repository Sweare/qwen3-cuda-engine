"""Every op the model uses: a PyTorch reference plus an optional CUDA backend.

    set_ops("all=torch")               # reference everywhere (default)
    set_ops("rmsnorm=cuda,rope=cuda")  # these two on CUDA, rest torch
    set_ops("all=cuda")                # every op that has a kernel; others fall back to torch

The reference functions are the spec: CUDA kernels are tested against them
(tests/test_ops.py), and the reference model is tested against transformers
(tests/test_model.py). They mirror transformers' Qwen3 op by op, including where
casts to fp32 / bf16 happen.

Shapes (B batch, T tokens this step, S cache length, H hidden, hd head_dim):
    embedding(ids[B,T], table[V,H])                     -> [B,T,H]
    rmsnorm(x[...,D], w[D], eps)                        -> [...,D]   (also QK-norm, D=hd)
    linear(x[...,K], w[N,K])                            -> [...,N]   (y = x @ w.T)
    rope(q[B,T,nh,hd], k[B,T,nkv,hd], cos[T,hd], sin[T,hd]) -> q, k
    kv_write(k[B,T,nkv,hd], v, k_cache[B,nkv,S,hd], v_cache, pos)   in place
    attention(q[B,T,nh,hd], k_cache, v_cache, pos)      -> [B,T,nh*hd]
        pos: a Python int, or (decode in a CUDA graph, engine/graph.py) an int64 GPU tensor [1]
    silu_mul(gate[...,I], up[...,I])                    -> [...,I]
    add(a, b)                                           -> a + b
    add_rmsnorm(x, r, w, eps)                           -> (x + r, rmsnorm(x + r))
    linear with a QWeight (engine/quant.py)             -> linear_w8 / linear_w4
    linear(x, w_fused, split=(n1, n2, ...))             -> [x @ w1.T, x @ w2.T, ...] in one GEMV
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from engine import cuda_ext
from engine.quant import QWeight, dequant_w4, dequant_w8


# ---------- PyTorch reference ----------

def embedding_torch(ids, table):
    return F.embedding(ids, table)


def rmsnorm_torch(x, w, eps):
    # transformers Qwen3RMSNorm: normalize in fp32, cast back, then scale in bf16
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def linear_torch(x, w):
    return F.linear(x, w)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope_torch(q, k, cos, sin):
    # rotate_half convention: dim i pairs with dim i + hd/2
    cos, sin = cos[:, None, :], sin[:, None, :]          # broadcast over heads
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def kv_write_torch(k, v, k_cache, v_cache, pos):
    T = k.shape[1]
    if isinstance(pos, torch.Tensor):      # CUDA graph: pos [1] int64 on the GPU, T == 1
        k_cache.index_copy_(2, pos, k.transpose(1, 2))
        v_cache.index_copy_(2, pos, v.transpose(1, 2))
        return
    k_cache[:, :, pos:pos + T] = k.transpose(1, 2)
    v_cache[:, :, pos:pos + T] = v.transpose(1, 2)


def attention_torch(q, k_cache, v_cache, pos):
    B, T, nh, hd = q.shape
    if isinstance(pos, torch.Tensor):
        # CUDA graph: shapes are frozen at capture, so attend over the WHOLE cache and mask the
        # positions after pos. Same result, but it reads all S cached positions every step:
        # the price plain PyTorch pays for static shapes (our kernel skips them instead).
        # Masked slots get weight 0, so they must hold finite values (0 * NaN = NaN): true here,
        # alloc_cache zero-fills and kv_write only writes real k/v.
        assert T == 1, "a GPU-tensor pos is for decode steps"
        S = k_cache.shape[2]
        mask = torch.arange(S, device=q.device) <= pos          # [S] bool
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k_cache, v_cache, attn_mask=mask,
                                             scale=hd ** -0.5, enable_gqa=True)
        return out.transpose(1, 2).reshape(B, T, nh * hd)
    # prefill only from an empty cache (is_causal aligns the mask top-left)
    assert T == 1 or pos == 0, "chunked prefill not supported by the reference"
    k = k_cache[:, :, :pos + T]
    v = v_cache[:, :, :pos + T]
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, is_causal=T > 1,
                                         scale=hd ** -0.5, enable_gqa=True)
    return out.transpose(1, 2).reshape(B, T, nh * hd)


def silu_mul_torch(gate, up):
    return F.silu(gate) * up


def add_torch(a, b):
    return a + b


def add_rmsnorm_torch(x, r, w, eps):
    s = add_torch(x, r)
    return s, rmsnorm_torch(s, w, eps)


def linear_w8_torch(x, q, scale):
    return F.linear(x, dequant_w8(q, scale))


def linear_w4_torch(x, packed, scale):
    return F.linear(x, dequant_w4(packed, scale))


REFERENCE = {
    "embedding": embedding_torch,
    "rmsnorm": rmsnorm_torch,
    "linear": linear_torch,
    "rope": rope_torch,
    "kv_write": kv_write_torch,
    "attention": attention_torch,
    "silu_mul": silu_mul_torch,
    "add": add_torch,
    "add_rmsnorm": add_rmsnorm_torch,
    "linear_w8": linear_w8_torch,
    "linear_w4": linear_w4_torch,
}


# ---------- dispatch ----------

BACKEND = {name: "torch" for name in REFERENCE}
PROFILE = False   # wrap each op in a profiler range named "op::<name>" (bench/profile_step.py)


def set_ops(spec: str = "all=torch") -> dict:
    """Parse '--ops' specs like 'all=cuda,attention=torch'. Later entries win."""
    for item in filter(None, (s.strip() for s in spec.split(","))):
        name, _, backend = item.partition("=")
        if backend not in ("torch", "cuda"):
            raise ValueError(f"bad backend in {item!r}")
        names = list(REFERENCE) if name == "all" else [name]
        for n in names:
            if n not in REFERENCE:
                raise ValueError(f"unknown op {n!r}; have {list(REFERENCE)}")
            BACKEND[n] = backend
    return active()


def active() -> dict:
    """What actually runs for each op (an op set to cuda without a kernel runs torch)."""
    return {n: "cuda" if b == "cuda" and cuda_ext.get(n) else "torch" for n, b in BACKEND.items()}


# Kernels written for decode only. Outside these shapes the call goes to the reference, i.e.
# cuBLAS / SDPA, which are already near peak for prefill's big matrix-matrix work.
# Note: quantized linears (w8/w4) keep our kernel up to M <= 64 (covers batch_sweep b1..b32)
# because their PyTorch fallback dequantizes the full weight matrix into bf16 every decode step.
CUDA_WHEN = {
    "linear": lambda x, w: x.numel() // x.shape[-1] <= 8,      # GEMV: at most 8 rows of x
    "attention": lambda q, k_cache, v_cache, pos: q.shape[1] == 1,   # one new token per sequence
    "linear_w8": lambda x, q, scale: x.numel() // x.shape[-1] <= 64,
    "linear_w4": lambda x, q, scale: x.numel() // x.shape[-1] <= 64,
}


def _call(name, *args, tag="", split=None):
    """tag only labels the profiler range (op::linear[gate]); kernels never see it.
    split (linears only): return the output as len(split) parts of these widths, for fused
    weights. The CUDA side has a `<name>_split` kernel that writes each part contiguously in the
    same launch; the reference splits the output into views (no copy)."""
    impl = cuda_ext.get(name) if BACKEND[name] == "cuda" else None
    if impl and name in CUDA_WHEN and not CUDA_WHEN[name](*args):
        impl = None
    if split is not None:
        split = list(split)
        impl = cuda_ext.get(f"{name}_split") if impl else None
        fn = (lambda: impl(*args, split)) if impl else (lambda: list(REFERENCE[name](*args).split(split, -1)))
    else:
        fn = lambda: (impl or REFERENCE[name])(*args)
    if not PROFILE:
        return fn()
    with torch.profiler.record_function(f"op::{name}[{tag}]" if tag else f"op::{name}"):
        return fn()


def embedding(ids, table): return _call("embedding", ids, table)
def rmsnorm(x, w, eps, tag=""): return _call("rmsnorm", x, w, eps, tag=tag)
def linear(x, w, tag="", split=None):
    """split: widths of the output parts for a fused weight, e.g. w_qkv -> (q, k, v)."""
    if isinstance(w, QWeight):      # quantized: the op name carries the format
        return _call(f"linear_w{w.bits}", x, w.q, w.scale, tag=tag, split=split)
    return _call("linear", x, w, tag=tag, split=split)
def rope(q, k, cos, sin): return _call("rope", q, k, cos, sin)
def kv_write(k, v, k_cache, v_cache, pos): return _call("kv_write", k, v, k_cache, v_cache, pos)
def attention(q, k_cache, v_cache, pos): return _call("attention", q, k_cache, v_cache, pos)
def silu_mul(gate, up): return _call("silu_mul", gate, up)
def add(a, b): return _call("add", a, b)
def add_rmsnorm(x, r, w, eps, tag=""):
    """Fused kernel if add_rmsnorm=cuda, else add then rmsnorm through the dispatcher, so
    `add=cuda` / `rmsnorm=cuda` still apply (and profiles show them as before)."""
    if BACKEND["add_rmsnorm"] == "cuda" and cuda_ext.get("add_rmsnorm"):
        return _call("add_rmsnorm", x, r, w, eps, tag=tag)
    s = add(x, r)
    return s, rmsnorm(s, w, eps, tag=tag)
