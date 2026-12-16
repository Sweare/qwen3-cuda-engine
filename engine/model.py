"""Qwen3 dense forward pass, written only in terms of engine.ops.

embedding -> layers x (RMSNorm, Q/K/V, QK-norm, RoPE, KV write, attention, O, add,
                       RMSNorm, gate/up, SwiGLU, down, add) -> RMSNorm -> LM head

The KV cache is preallocated per (batch, max_seq) with alloc_cache(); every sequence in a
batch has the same length (true for all benchmark scenarios), so one `pos` serves the batch.
"""
from __future__ import annotations

import torch

from engine import ops
from engine.config import Qwen3Config, model_dir
from engine.quant import quantize
from engine.weights import Weights, load_weights


def rope_tables(head_dim: int, theta: float, max_seq: int, device="cuda"):
    """cos, sin [max_seq, head_dim] in bf16. Same arithmetic as transformers: inv_freq on CPU in
    fp32, angles and cos/sin on the GPU in fp32, then cast. Both halves of each row are identical."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
    pos = torch.arange(max_seq, device=device).float()
    freqs = pos[:, None] * inv_freq.to(device)[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def fuse_layer(lw):
    """Stack wq|wk|wv into w_qkv and w_gate|w_up into w_gate_up (row concatenation).

    y = x @ [wq; wk; wv].T is exactly [x @ wq.T, x @ wk.T, x @ wv.T]: each output is still its own
    dot product with its own weight row. So nothing about the math changes, only the number of
    launches: 5 GEMVs per layer become 2 (-108 launches per token on 4B). Fewer, bigger kernels
    also fill the GPU better: k and v alone (N = 1024) gave only 256 blocks for 56 SMs.
    Fuse BEFORE quantizing: w8 / w4 scales are per row (and per row-group), so quantizing the
    stacked matrix gives exactly the rows that quantizing each part would."""
    lw.w_qkv = torch.cat([lw.wq, lw.wk, lw.wv])
    lw.w_gate_up = torch.cat([lw.w_gate, lw.w_up])
    lw.wq = lw.wk = lw.wv = lw.w_gate = lw.w_up = None


class Qwen3Model:
    def __init__(self, cfg: Qwen3Config, weights: Weights, device="cuda"):
        self.cfg, self.w, self.device = cfg, weights, device
        self.k_cache = self.v_cache = None
        self.cos = self.sin = None

    LINEARS = ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down", "w_qkv", "w_gate_up")

    @classmethod
    def from_pretrained(cls, name: str, device="cuda", quant: str | None = None,
                        fuse: bool = True) -> "Qwen3Model":
        """quant: None (bf16), "w8" / "w4" (round-to-nearest) or "w4awq" (AWQ-style, engine/awq.py):
        weight-only quantization of every layer's linear
        weights (engine/quant.py). Embedding / LM head stay bf16 (the table is also the lookup).
        fuse: stack q/k/v and gate/up weights (fuse_layer). fuse=False keeps transformers' layout
        (tests/test_model.py compares bitwise against it) and is the ablation baseline."""
        folder = model_dir(name)
        cfg = Qwen3Config.from_json(folder / "config.json")
        w = load_weights(folder, cfg, device)
        if fuse:
            for lw in w.layers:
                fuse_layer(lw)
                torch.cuda.empty_cache()
        if quant == "w4awq":
            # AWQ-style: rescale + clip the bf16 weights using calibration data (engine/awq.py),
            # then store them in the ordinary w4 format: same kernel, same bytes
            assert fuse, "w4awq works on the fused w_qkv / w_gate_up layout"
            from engine import awq
            model0 = cls(cfg, w, device)
            awq.apply_awq(model0, awq.awq_params(model0, folder))
            torch.cuda.empty_cache()
        if quant:
            fmt = "w4" if quant == "w4awq" else quant
            for lw in w.layers:
                for name_ in cls.LINEARS:
                    if getattr(lw, name_) is not None:
                        setattr(lw, name_, quantize(getattr(lw, name_), fmt))
            torch.cuda.empty_cache()
        model = cls(cfg, w, device)
        model.quant, model.fused = quant, fuse
        return model

    def alloc_cache(self, batch: int, max_seq: int):
        c = self.cfg
        self.k_cache = self.v_cache = None          # free the old cache before allocating
        torch.cuda.empty_cache()
        shape = (c.layers, batch, c.n_kv_heads, max_seq, c.head_dim)
        self.k_cache = torch.zeros(shape, dtype=torch.bfloat16, device=self.device)
        self.v_cache = torch.zeros(shape, dtype=torch.bfloat16, device=self.device)
        self._rope_tables(max_seq)

    def _rope_tables(self, max_seq: int):
        self.cos, self.sin = rope_tables(self.cfg.head_dim, self.cfg.rope_theta, max_seq, self.device)

    def cache_bytes(self) -> int:
        return 2 * self.k_cache.numel() * self.k_cache.element_size() if self.k_cache is not None else 0

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, pos, all_logits: bool = False) -> torch.Tensor:
        """ids [B, T] at positions pos..pos+T-1 -> logits [B, T or 1, V] (bf16).

        pos is a Python int, or for a decode step captured in a CUDA graph (engine/graph.py) an
        int64 GPU tensor [1]: then nothing on the host depends on its value, and every op that
        needs it (the cos/sin row, kv_write, attention) reads it on the GPU at run time."""
        c, w = self.cfg, self.w
        B, T = ids.shape
        if isinstance(pos, torch.Tensor):
            assert T == 1, "a GPU-tensor pos is for decode steps"
            # index_select reads pos on the GPU; slicing would bake its value into the graph
            cos, sin = self.cos.index_select(0, pos), self.sin.index_select(0, pos)
        else:
            assert pos + T <= self.k_cache.shape[3], "KV cache too small; call alloc_cache"
            cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]

        x = ops.embedding(ids, w.embed)
        h = ops.rmsnorm(x, w.layers[0].input_norm, c.eps, tag="input")
        for i, lw in enumerate(w.layers):
            if lw.w_qkv is not None:        # fused: one GEMV, three contiguous outputs
                q, k, v = ops.linear(h, lw.w_qkv, tag="qkv",
                                     split=(c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim,
                                            c.n_kv_heads * c.head_dim))
            else:
                q, k, v = (ops.linear(h, lw.wq, tag="q"), ops.linear(h, lw.wk, tag="k"),
                           ops.linear(h, lw.wv, tag="v"))
            q = q.view(B, T, c.n_heads, c.head_dim)
            k = k.view(B, T, c.n_kv_heads, c.head_dim)
            v = v.view(B, T, c.n_kv_heads, c.head_dim)
            q = ops.rmsnorm(q, lw.q_norm, c.eps, tag="q_norm")
            k = ops.rmsnorm(k, lw.k_norm, c.eps, tag="k_norm")
            q, k = ops.rope(q, k, cos, sin)
            ops.kv_write(k, v, self.k_cache[i], self.v_cache[i], pos)
            a = ops.attention(q, self.k_cache[i], self.v_cache[i], pos)
            # residual add fused with the norm that always follows it (engine/ops.py add_rmsnorm)
            x, h = ops.add_rmsnorm(x, ops.linear(a, lw.wo, tag="o"), lw.post_norm, c.eps, tag="post")

            if lw.w_gate_up is not None:
                gate, up = ops.linear(h, lw.w_gate_up, tag="gate_up", split=(c.intermediate, c.intermediate))
            else:
                gate, up = ops.linear(h, lw.w_gate, tag="gate"), ops.linear(h, lw.w_up, tag="up")
            m = ops.silu_mul(gate, up)
            last = i + 1 == len(w.layers)
            norm_w = w.final_norm if last else w.layers[i + 1].input_norm
            x, h = ops.add_rmsnorm(x, ops.linear(m, lw.w_down, tag="down"), norm_w, c.eps,
                                   tag="final" if last else "input")

        if not all_logits:
            h = h[:, -1:]       # prefill only needs the last position's logits
        return ops.linear(h, w.lm_head, tag="lm_head")
