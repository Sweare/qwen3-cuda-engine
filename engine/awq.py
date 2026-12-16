"""AWQ-style int4: activation-aware scaling + clipping search, then the SAME w4 format and kernel.

    model = Qwen3Model.from_pretrained("Qwen/Qwen3-4B", quant="w4awq")    # ~1-3 min the first time,
                                                                         # then cached on disk

THE IDEA (Lin et al., "AWQ: Activation-aware Weight Quantization", MLSys 2024)
Round-to-nearest int4 gives every weight the same relative rounding error. But the error a
weight causes in the OUTPUT is (weight error) x (the activation it multiplies), and LLM
activations are very uneven: a few input channels k carry values 10-100x larger than the rest.
Errors in those columns of W dominate.

AWQ protects them without any extra storage, by an exact rewrite:

    y = x @ W.T = (x / s) @ (W * s).T          for any per-input-channel s > 0

Scale the important columns UP (s_k > 1) before rounding: their weights then use more of the
int4 range, so their relative rounding error shrinks. Undo it by dividing the activation by s,
and fold that division into the op that PRODUCES the activation, so it costs nothing at run time:

    linear group           its input comes from            where 1/s is folded
    w_qkv (q, k, v)        input RMSNorm                   input_norm weight /= s
    w_gate_up (gate, up)   post-attention RMSNorm          post_norm weight /= s
    w_down                 silu(gate) * up                 up rows /= s      (silu(g) * u/s = (silu(g) * u)/s)
    wo                     attention output                (not scaled, see below)

How s is chosen: s_k = mean|x_k|^alpha over calibration tokens, and alpha in {0, 0.05, ..., 0.95}
is picked per group by grid search: the one whose quantized linears reproduce the bf16 outputs
best (mean squared error on calibration activations). alpha = 0 is plain RTN, so the search can
never do worse than RTN on the calibration data.

Why wo is not scaled: its input is the attention output, i.e. weighted sums of v rows. Folding
1/s into v would need one s per v channel, but with GQA one v head serves 4 query heads, which
means 4 different input channels of wo. AutoAWQ skips this case for GQA models too.

CLIPPING (AWQ's second part). absmax scaling lets a single outlier weight stretch the step size of
its whole 128-weight group. For each (row, group) we try clipping the range to (1 - i/20) of the
max, i = 0..9, and keep the one whose quantized group output is closest to the original. Not done
for q and k rows (attention scores are too sensitive), as in AutoAWQ.

WHAT STAYS THE SAME: the stored format (uint8 nibbles + fp16 group scales), the kernel
(linear_w4.cu), the bytes per weight. Only which numbers are stored changes. That is the thesis
point: better compression quality through offline compute, zero run-time cost.

DIFFERENCES FROM AutoAWQ (state them when comparing numbers):
  - symmetric int4 (no zero point), because that's our kernel's format; AutoAWQ uses zero points;
  - the scale search loss is the output of the scaled linears, not the whole attention / MLP block;
  - calibration: 64 windows x 512 tokens of WikiText-2 TRAIN (AutoAWQ uses the Pile). Same domain
    as the WikiText-2 TEST evaluation, so check the gain also holds elsewhere before claiming it.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from engine import ops
from engine.quant import GROUP

AWQ_VERSION = 1                          # bump when the algorithm changes: invalidates the cache
CACHE = Path.home() / ".cache" / "qwen3-engine" / "awq"
N_GRID = 20                              # alpha steps and clip steps (AutoAWQ's defaults)
MAX_SHRINK = 0.5                         # clip at most to 50% of the group max
LOSS_TOKENS = 8192                       # calibration tokens used in the alpha-search loss
CLIP_TOKENS = 1024                       # ... and in the clip search


# ---------- calibration data ----------

def calibration_ids(model_folder, n_samples=64, seqlen=512, seed=0) -> torch.Tensor:
    """[n_samples, seqlen] random windows of WikiText-2 train (disjoint text from the test split)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet",
                           repo_type="dataset")
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    ids = torch.tensor(AutoTokenizer.from_pretrained(model_folder)(text)["input_ids"])
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - seqlen, (n_samples,), generator=g)
    return torch.stack([ids[s:s + seqlen] for s in starts])


# ---------- fake quantization (exactly what quantize_w4 + dequant_w4 do) ----------

def fake_w4(w: torch.Tensor) -> torch.Tensor:
    """[..., G] fp32 groups -> their int4 round trip, with the fp16-rounded scale like the stored one."""
    scale = (w.abs().amax(-1, keepdim=True) / 7).clamp(min=1e-8).half().float()
    return torch.round(w / scale).clamp(-8, 7) * scale


def fake_w4_matrix(w: torch.Tensor) -> torch.Tensor:
    N, K = w.shape
    return fake_w4(w.float().view(N, K // GROUP, GROUP)).view(N, K)


# ---------- one decoder layer in plain PyTorch, recording the inputs of every linear ----------

def layer_forward(lw, x, cos, sin, cfg, feats=None):
    """x [B, T, H] -> [B, T, H] (prefill from position 0, causal). Records linear inputs in feats."""
    B, T, _ = x.shape
    nq, nkv, hd = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim, cfg.head_dim
    h = ops.rmsnorm_torch(x, lw.input_norm, cfg.eps)
    q, k, v = F.linear(h, lw.w_qkv).split([nq, nkv, nkv], -1)
    q = ops.rmsnorm_torch(q.reshape(B, T, cfg.n_heads, hd), lw.q_norm, cfg.eps)
    k = ops.rmsnorm_torch(k.reshape(B, T, cfg.n_kv_heads, hd), lw.k_norm, cfg.eps)
    q, k = ops.rope_torch(q, k, cos, sin)
    a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                       v.reshape(B, T, cfg.n_kv_heads, hd).transpose(1, 2),
                                       is_causal=True, scale=hd ** -0.5, enable_gqa=True)
    a = a.transpose(1, 2).reshape(B, T, nq)
    x = x + F.linear(a, lw.wo)
    h2 = ops.rmsnorm_torch(x, lw.post_norm, cfg.eps)
    gate, up = F.linear(h2, lw.w_gate_up).split([cfg.intermediate] * 2, -1)
    m = F.silu(gate) * up
    if feats is not None:
        for name, t in (("qkv", h), ("o", a), ("gate_up", h2), ("down", m)):
            feats.setdefault(name, []).append(t.reshape(-1, t.shape[-1]))
    return x + F.linear(m, lw.w_down)


# ---------- the two searches ----------

def search_scale(w: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Per-input-channel scale s for weight w [N, K] with input samples x [T, K].
    Returns (s [K] fp32, best alpha)."""
    x_mean = torch.mean(x.abs(), 0, dtype=torch.float32)                  # [K] channel importance
    sub = x[torch.randperm(x.shape[0], device=x.device)[:LOSS_TOKENS]]
    ref = F.linear(sub, w).float()                                         # bf16 output to reproduce
    best = (math.inf, None, None)
    for i in range(N_GRID):
        alpha = i / N_GRID
        s = x_mean.pow(alpha).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()                                 # keep the scales centred on 1
        wq = (fake_w4_matrix(w.float() * s) / s).to(w.dtype)              # what the model will compute with
        err = (F.linear(sub, wq).float() - ref).pow(2).mean().item()
        if err < best[0]:
            best = (err, s, alpha)
    return best[1], best[2]


def search_clip(w: torch.Tensor, x: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
    """Per-(row, group) clip value for weight w [N, K] with inputs x [T, K] (divided by the AWQ
    scale s if given, i.e. the inputs the scaled weights will see): [N, K/G, 1] fp32."""
    N, K = w.shape
    ng = K // GROUP
    sub = x[torch.randperm(x.shape[0], device=x.device)[:CLIP_TOKENS]].float()
    if s is not None:
        sub = sub / s
    xg = sub.view(-1, ng, GROUP).transpose(0, 1).contiguous()             # [ng, T, G]
    rows = max(64, (1 << 26) // (ng * xg.shape[1]))                       # bound the [ng, T, rows] outputs
    out = torch.empty(N, ng, 1, device=w.device)
    for r0 in range(0, N, rows):
        wc = w[r0:r0 + rows].float().view(-1, ng, GROUP)                 # [n, ng, G]
        org_max = wc.abs().amax(-1, keepdim=True)                         # [n, ng, 1]
        ref = torch.bmm(xg, wc.permute(1, 2, 0))                          # [ng, T, n] per-group outputs
        best_err = torch.full(org_max.shape, math.inf, device=w.device)
        best_max = org_max.clone()
        for i in range(int(MAX_SHRINK * N_GRID)):
            mv = org_max * (1 - i / N_GRID)
            q = fake_w4(wc.clamp(-mv, mv))
            err = (torch.bmm(xg, q.permute(1, 2, 0)) - ref).pow(2).mean(1)   # [ng, n]
            err = err.t()[..., None]                                       # [n, ng, 1]
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_max = torch.where(better, mv, best_max)
        out[r0:r0 + rows] = best_max
    return out


def apply_clip(w: torch.Tensor, clip: torch.Tensor) -> torch.Tensor:
    N, K = w.shape
    wg = w.float().view(N, K // GROUP, GROUP)
    return torch.max(torch.min(wg, clip), -clip).view(N, K).to(w.dtype)


# ---------- the whole model ----------

@torch.inference_mode()
def compute_awq(model, ids: torch.Tensor, batch: int = 8, log=print) -> list[dict]:
    """Search scales and clips layer by layer on bf16 (fused) weights. Returns per-layer params.
    Inputs of layer i+1 are the outputs of the ORIGINAL bf16 layer i (as AutoAWQ does)."""
    from engine.model import rope_tables
    cfg, w = model.cfg, model.w
    nq, nkv, I = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim, cfg.intermediate
    T = ids.shape[1]
    cos, sin = rope_tables(cfg.head_dim, cfg.rope_theta, T, model.device)
    xs = [F.embedding(ids[b:b + batch].cuda(), w.embed) for b in range(0, ids.shape[0], batch)]
    params = []
    for li, lw in enumerate(w.layers):
        feats = {}
        xs = [layer_forward(lw, x, cos, sin, cfg, feats) for x in xs]    # next layer's inputs
        f = {k: torch.cat(v) for k, v in feats.items()}

        s_qkv, a_qkv = search_scale(lw.w_qkv, f["qkv"])
        s_gu, a_gu = search_scale(lw.w_gate_up, f["gate_up"])
        s_dn, a_dn = search_scale(lw.w_down, f["down"])

        # weights as they will be after folding the scales in, and their (scaled) inputs
        w_qkv = (lw.w_qkv.float() * s_qkv).to(torch.bfloat16)
        w_gu = lw.w_gate_up.float() * s_gu
        w_gu[I:] /= s_dn[:, None]                                          # up rows absorb 1/s_down
        w_gu = w_gu.to(torch.bfloat16)
        w_dn = (lw.w_down.float() * s_dn).to(torch.bfloat16)
        clips = {
            "v": search_clip(w_qkv[nq + nkv:], f["qkv"], s_qkv),
            "o": search_clip(lw.wo, f["o"]),
            "gate_up": search_clip(w_gu, f["gate_up"], s_gu),
            "down": search_clip(w_dn, f["down"], s_dn),
        }
        params.append({"s_qkv": s_qkv.cpu(), "s_gate_up": s_gu.cpu(), "s_down": s_dn.cpu(),
                       "clips": {k: v.half().cpu() for k, v in clips.items()},
                       "alpha": (a_qkv, a_gu, a_dn)})
        log(f"  awq layer {li:2d}: alpha qkv {a_qkv:.2f}  gate_up {a_gu:.2f}  down {a_dn:.2f}")
        del feats, f
    return params


def apply_awq(model, params: list[dict]):
    """Fold the scales into the norms / up rows and clip, in place, on bf16 fused weights."""
    cfg = model.cfg
    nq, nkv, I = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim, cfg.intermediate
    for lw, p in zip(model.w.layers, params):
        s_qkv, s_gu, s_dn = (p[k].to(model.device) for k in ("s_qkv", "s_gate_up", "s_down"))
        c = {k: v.to(model.device).float() for k, v in p["clips"].items()}
        lw.input_norm = (lw.input_norm.float() / s_qkv).to(torch.bfloat16)
        lw.post_norm = (lw.post_norm.float() / s_gu).to(torch.bfloat16)
        w_qkv = (lw.w_qkv.float() * s_qkv).to(torch.bfloat16)
        w_qkv[nq + nkv:] = apply_clip(w_qkv[nq + nkv:], c["v"])           # q, k rows: no clipping
        lw.w_qkv = w_qkv
        lw.wo = apply_clip(lw.wo, c["o"])
        w_gu = lw.w_gate_up.float() * s_gu
        w_gu[I:] /= s_dn[:, None]
        lw.w_gate_up = apply_clip(w_gu.to(torch.bfloat16), c["gate_up"])
        lw.w_down = apply_clip((lw.w_down.float() * s_dn).to(torch.bfloat16), c["down"])


def awq_params(model, model_folder, log=print) -> list[dict]:
    """Cached on disk per (model files, calibration settings, AWQ_VERSION)."""
    key = hashlib.sha1(f"{Path(model_folder).resolve()}|v{AWQ_VERSION}|wikitext2-train|64x512|seed0|"
                       f"{N_GRID}|{MAX_SHRINK}|{LOSS_TOKENS}|{CLIP_TOKENS}".encode()).hexdigest()[:12]
    path = CACHE / f"{Path(model_folder).parent.parent.name}_{key}.pt"
    if path.exists():
        return torch.load(path)
    log(f"AWQ calibration (first time for this model; cached to {path})")
    params = compute_awq(model, calibration_ids(model_folder), log=log)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(params, path)
    return params
