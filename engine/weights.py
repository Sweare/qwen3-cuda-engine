"""Load safetensors directly onto the GPU in the layout model.py uses.

Linear weights stay [out_features, in_features] as stored, so y = x @ W.T.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from engine.config import Qwen3Config


@dataclass
class LayerWeights:
    input_norm: torch.Tensor   # [H]
    wq: torch.Tensor           # [n_heads*hd, H]
    wk: torch.Tensor           # [n_kv*hd, H]
    wv: torch.Tensor           # [n_kv*hd, H]
    q_norm: torch.Tensor       # [hd]
    k_norm: torch.Tensor       # [hd]
    wo: torch.Tensor           # [H, n_heads*hd]
    post_norm: torch.Tensor    # [H]
    w_gate: torch.Tensor       # [I, H]
    w_up: torch.Tensor         # [I, H]
    w_down: torch.Tensor       # [H, I]
    # Fused (engine/model.py fuse_layer): rows of wq|wk|wv and of w_gate|w_up stacked, so one
    # GEMV launch computes all of them. When set, the separate fields above are None.
    w_qkv: torch.Tensor | None = None       # [(n_heads + 2*n_kv)*hd, H]
    w_gate_up: torch.Tensor | None = None   # [2*I, H]


@dataclass
class Weights:
    embed: torch.Tensor        # [V, H]
    layers: list[LayerWeights]
    final_norm: torch.Tensor   # [H]
    lm_head: torch.Tensor      # [V, H]; the same tensor as embed when tied

    def nbytes(self) -> int:
        seen, total = set(), 0
        tensors = [self.embed, self.final_norm, self.lm_head,
                   *[t for l in self.layers for t in vars(l).values()]]
        for t in tensors:
            if t is None:                        # unfused fields of a fused layer
                continue
            if hasattr(t, "dequant"):           # engine.quant.QWeight: packed weights + scales
                total += t.nbytes()
            elif t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()
        return total


def load_weights(folder: Path, cfg: Qwen3Config, device="cuda", dtype=torch.bfloat16) -> Weights:
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    if index.exists():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = ["model.safetensors"]

    raw = {}
    for f in files:
        with safe_open(folder / f, framework="pt", device=str(device)) as s:
            for k in s.keys():
                raw[k] = s.get_tensor(k).to(dtype)

    def take(name):
        return raw.pop(name)

    layers = []
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        layers.append(LayerWeights(
            input_norm=take(p + "input_layernorm.weight"),
            wq=take(p + "self_attn.q_proj.weight"),
            wk=take(p + "self_attn.k_proj.weight"),
            wv=take(p + "self_attn.v_proj.weight"),
            q_norm=take(p + "self_attn.q_norm.weight"),
            k_norm=take(p + "self_attn.k_norm.weight"),
            wo=take(p + "self_attn.o_proj.weight"),
            post_norm=take(p + "post_attention_layernorm.weight"),
            w_gate=take(p + "mlp.gate_proj.weight"),
            w_up=take(p + "mlp.up_proj.weight"),
            w_down=take(p + "mlp.down_proj.weight"),
        ))
    embed = take("model.embed_tokens.weight")
    final_norm = take("model.norm.weight")
    # Tied models (0.6B, 1.7B, 4B) use the embedding as LM head, like transformers does.
    # Some tied checkpoints still ship an lm_head.weight; it is ignored.
    file_lm_head = raw.pop("lm_head.weight", None)
    lm_head = embed if cfg.tie_embeddings else file_lm_head
    assert lm_head is not None, "untied model without lm_head.weight"
    assert not raw, f"unused tensors: {sorted(raw)[:5]}"
    return Weights(embed=embed, layers=layers, final_norm=final_norm, lm_head=lm_head)
