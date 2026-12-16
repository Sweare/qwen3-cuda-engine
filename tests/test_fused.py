"""Fused q/k/v and gate/up weights (engine/model.py fuse_layer) vs the unfused model, Qwen3-0.6B.

    uv run pytest tests/test_fused.py -q        (from project/)

Every token is fed one at a time (also the "prompt"), so every linear goes through our GEMV
(M = 1) and never through cuBLAS. A fused GEMV computes each output exactly like a separate
one, so with all=cuda the logits must be BIT-IDENTICAL, in bf16, w8 and w4.
"""
import pytest
import torch

from engine import ops
from engine.model import Qwen3Model

MODEL = "Qwen/Qwen3-0.6B"
TOKENS = [785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 758, 220, 16, 24, 15, 20,
          11, 54115, 54052, 4652, 3040, 15689, 429, 5497, 21321, 25]


def step_logits(model):
    ops.set_ops("all=torch"); ops.set_ops("all=cuda")
    model.alloc_cache(1, len(TOKENS))
    out = [model.forward(torch.tensor([[t]], device="cuda"), i)[0, -1].float()
           for i, t in enumerate(TOKENS)]
    ops.set_ops("all=torch")
    return torch.stack(out)


@pytest.mark.parametrize("quant", [None, "w8", "w4"])
def test_fused_equals_unfused(quant):
    a = step_logits(Qwen3Model.from_pretrained(MODEL, quant=quant, fuse=False))
    torch.cuda.empty_cache()
    m = Qwen3Model.from_pretrained(MODEL, quant=quant, fuse=True)
    assert m.w.layers[0].wq is None and m.w.layers[0].w_qkv is not None
    b = step_logits(m)
    assert torch.equal(a, b), f"max logit diff {(a - b).abs().max():.4f}"
