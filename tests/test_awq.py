"""AWQ-style int4 (engine/awq.py) on Qwen3-0.6B.

    uv run pytest tests/test_awq.py -q          (from project/; first run calibrates, ~1 min)

The scale part of AWQ is an exact rewrite, y = (x / s) @ (W * s).T, with 1/s folded into the
RMSNorm weights and the up rows. So with clipping switched off and NO quantization, the rescaled
bf16 model must compute the same function as the original: only bf16 rounding of the folded
weights may differ. A scale folded the wrong way (or into the wrong op) breaks this by a lot.
"""
import copy

import pytest
import torch

from engine import awq, ops
from engine.config import model_dir
from engine.model import Qwen3Model

MODEL = "Qwen/Qwen3-0.6B"
IDS = [785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 758, 220, 16, 24, 15, 20,
       11, 54115, 54052, 4652, 3040, 15689, 429, 5497, 21321, 25]


@pytest.fixture(scope="module")
def setup():
    ops.set_ops("all=torch")
    m = Qwen3Model.from_pretrained(MODEL)
    return m, awq.awq_params(m, model_dir(MODEL))


def logits(m):
    m.alloc_cache(1, len(IDS))
    return m.forward(torch.tensor([IDS], device="cuda"), 0, all_logits=True)[0].float()


def test_scales_alone_preserve_the_model(setup):
    m, params = setup
    ref = logits(m)
    saved = copy.copy(m.w.layers)
    m.w.layers = [copy.copy(lw) for lw in saved]          # apply_awq replaces tensors, not in place
    no_clip = [{**p, "clips": {k: torch.full_like(v, 1e4) for k, v in p["clips"].items()}} for p in params]
    awq.apply_awq(m, no_clip)
    got = logits(m)
    m.w.layers = saved
    # Yardstick (measured 2026-12-05, these 26 tokens): rounding W*s to bf16 and dividing s back
    # out in place gives KL 1.6e-3; folding gives 3.1e-3 (it also rounds the folded norm weights
    # and up rows); a missing fold (next test) gives > 0.1.
    assert (ref.argmax(-1) == got.argmax(-1)).float().mean() >= 0.95
    assert kl(ref, got) < 1e-2, f"KL {kl(ref, got):.2e}: the scales don't cancel"


def test_missing_fold_is_caught(setup):
    """Negative control: scale the q/k/v columns but forget input_norm /= s. Must fail loudly."""
    m, params = setup
    ref = logits(m)
    saved = copy.copy(m.w.layers)
    m.w.layers = [copy.copy(lw) for lw in saved]
    for lw, p in zip(m.w.layers, params):
        lw.w_qkv = (lw.w_qkv.float() * p["s_qkv"].cuda()).to(torch.bfloat16)
    got = logits(m)
    m.w.layers = saved
    assert kl(ref, got) > 0.1


def kl(a, b):
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


def test_awq_params_shapes(setup):
    m, params = setup
    c = m.cfg
    assert len(params) == c.layers
    p = params[0]
    assert p["s_qkv"].shape == (c.hidden,) and p["s_down"].shape == (c.intermediate,)
    assert (p["s_qkv"] > 0).all() and (p["s_down"] > 0).all()
    assert p["clips"]["down"].shape == (c.hidden, c.intermediate // 128, 1)
