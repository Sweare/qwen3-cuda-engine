"""Load a model too big for the GPU in bf16 by quantizing it layer by layer (e.g. Qwen3-8B).

    model = load_streaming("Qwen/Qwen3-8B", quant="w4awq")      # ~6 GB on the GPU

Qwen3-8B is 16.4 GB in bf16: more than the 12 GB card, and more than this machine can spare in
system RAM. from_pretrained loads every bf16 tensor first, so it cannot work. Here the
safetensors files are opened lazily and ONE layer at a time is read, moved to the GPU, fused,
(for w4awq) rescaled and clipped, quantized, and its bf16 copy freed. Peak extra memory is one
bf16 layer (~0.45 GB for 8B) plus temporaries.

w4awq needs a calibration pass first (engine/awq.py): it is also streamed, one bf16 layer on
the GPU at a time, the calibration activations flowing from layer to layer. Its result is cached
under the same key as from_pretrained's, so both loaders give the SAME model for a model that
fits (tests/test_stream.py checks this bitwise on Qwen3-0.6B).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from engine import awq
from engine.config import Qwen3Config, model_dir
from engine.model import Qwen3Model, fuse_layer, rope_tables
from engine.quant import quantize
from engine.weights import LayerWeights, Weights


class LazyTensors:
    """name -> tensor, read from the safetensors files only when asked for."""

    def __init__(self, folder: Path):
        index = folder / "model.safetensors.index.json"
        if index.exists():
            self.where = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(folder / "model.safetensors", framework="pt") as s:
                self.where = {k: "model.safetensors" for k in s.keys()}
        self.files = {f: safe_open(folder / f, framework="pt", device="cpu") for f in set(self.where.values())}

    def get(self, name: str, device: str) -> torch.Tensor:
        return self.files[self.where[name]].get_tensor(name).to(device=device, dtype=torch.bfloat16)

    def has(self, name: str) -> bool:
        return name in self.where


def read_layer(t: LazyTensors, i: int, device: str) -> LayerWeights:
    p = f"model.layers.{i}."
    g = lambda n: t.get(p + n, device)  # noqa: E731
    lw = LayerWeights(
        input_norm=g("input_layernorm.weight"), wq=g("self_attn.q_proj.weight"),
        wk=g("self_attn.k_proj.weight"), wv=g("self_attn.v_proj.weight"),
        q_norm=g("self_attn.q_norm.weight"), k_norm=g("self_attn.k_norm.weight"),
        wo=g("self_attn.o_proj.weight"), post_norm=g("post_attention_layernorm.weight"),
        w_gate=g("mlp.gate_proj.weight"), w_up=g("mlp.up_proj.weight"), w_down=g("mlp.down_proj.weight"))
    fuse_layer(lw)
    return lw


@torch.inference_mode()
def awq_params_streaming(t: LazyTensors, cfg: Qwen3Config, folder: Path, device="cuda", log=print) -> list[dict]:
    """engine/awq.py compute_awq, one bf16 layer on the GPU at a time (same cache as awq_params)."""
    path = awq.cache_path(folder)
    if path.exists():
        return torch.load(path)
    log(f"AWQ calibration, streamed (first time for this model; cached to {path})")
    ids = awq.calibration_ids(folder)
    cos, sin = rope_tables(cfg.head_dim, cfg.rope_theta, ids.shape[1], device)
    embed = t.get("model.embed_tokens.weight", device)
    xs = [F.embedding(ids[b:b + awq.CALIB_BATCH].to(device), embed) for b in range(0, ids.shape[0], awq.CALIB_BATCH)]
    del embed
    params = []
    for i in range(cfg.layers):
        lw = read_layer(t, i, device)
        p, xs = awq.awq_layer(lw, xs, cos, sin, cfg)
        params.append(p)
        log(f"  awq layer {i:2d}: alpha qkv {p['alpha'][0]:.2f}  gate_up {p['alpha'][1]:.2f}  down {p['alpha'][2]:.2f}")
        del lw
        torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(params, path)
    return params


@torch.inference_mode()
def load_streaming(name: str, quant: str, device="cuda", log=print) -> Qwen3Model:
    """Like Qwen3Model.from_pretrained(name, quant=quant) (fused), never holding the bf16 model."""
    assert quant in ("w8", "w4", "w4awq"), "streaming only makes sense with quantized layers"
    folder = model_dir(name)
    cfg = Qwen3Config.from_json(folder / "config.json")
    t = LazyTensors(folder)
    params = awq_params_streaming(t, cfg, folder, device, log) if quant == "w4awq" else None
    fmt = "w4" if quant == "w4awq" else quant
    layers = []
    for i in range(cfg.layers):
        lw = read_layer(t, i, device)
        if params is not None:
            awq.apply_awq_layer(lw, params[i], cfg, device)
        for n in Qwen3Model.LINEARS:
            if getattr(lw, n) is not None:
                setattr(lw, n, quantize(getattr(lw, n), fmt))
        layers.append(lw)
        torch.cuda.empty_cache()
    embed = t.get("model.embed_tokens.weight", device)
    lm_head = embed if cfg.tie_embeddings else t.get("lm_head.weight", device)
    w = Weights(embed=embed, layers=layers, final_norm=t.get("model.norm.weight", device), lm_head=lm_head)
    model = Qwen3Model(cfg, w, device)
    model.quant, model.fused = quant, True
    return model
