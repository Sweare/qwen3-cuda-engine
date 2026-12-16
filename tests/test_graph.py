"""CUDA-graph decode (engine/graph.py) vs eager decode, whole model, Qwen3-0.6B.

    uv run pytest tests/test_graph.py -q        (from project/)

With our kernels (all=cuda) a replayed step runs the very same kernels on the same data as an
eager step, so greedy generation must be bit-identical: same tokens, same logits.
With the PyTorch reference (all=torch) the graph path uses a different attention (masked SDPA
over the whole cache, ops.attention_torch), so logits may differ by rounding: we require the
same greedy tokens wherever the top-1 / top-2 gap is not a tie, and a small mean difference.
"""
import pytest
import torch

from engine import ops
from engine.generate import generate
from engine.model import Qwen3Model

MODEL = "Qwen/Qwen3-0.6B"
TEXT = ("The quick brown fox jumps over the lazy dog. In 1905, Albert Einstein published four papers "
        "that changed physics: the photoelectric effect, Brownian motion, special relativity, and")
NEW = 40            # crosses no slice boundary; the next test crosses several
TIE_GAP = 0.25


@pytest.fixture(scope="module")
def setup():
    from transformers import AutoTokenizer
    return Qwen3Model.from_pretrained(MODEL), AutoTokenizer.from_pretrained(MODEL)(TEXT).input_ids


def logits_per_step(model, prompt, forced, graph):
    """Teacher-forced: prefill, then feed `forced` tokens; logits [steps, V] in fp32."""
    from engine.graph import DecodeGraph
    model.alloc_cache(1, len(prompt) + len(forced) + 1)
    out = [model.forward(torch.tensor([prompt], device="cuda"), 0)[0, -1].float()]
    runner = DecodeGraph.for_model(model, 1) if graph else None
    for i, t in enumerate(forced):
        tok = torch.tensor([t], device="cuda")
        pos = len(prompt) + i
        lg = runner(tok, pos) if graph else model.forward(tok[:, None], pos)
        out.append(lg[0, -1].float().clone())    # clone: the graph reuses its output buffer
    return torch.stack(out)


@pytest.mark.parametrize("spec", ["all=cuda", "all=torch"])
def test_graph_matches_eager(setup, spec):
    model, prompt = setup
    ops.set_ops("all=torch"); ops.set_ops(spec)
    model.alloc_cache(1, len(prompt) + NEW)
    eager = generate(model, [prompt], NEW).tokens[0]
    graph = generate(model, [prompt], NEW, graph=True).tokens[0]
    if spec == "all=cuda":
        assert graph == eager
    # teacher-forced logits on the eager tokens (300 extra steps: crosses slice boundaries)
    forced = (eager * 8)[:300]
    a = logits_per_step(model, prompt, forced, graph=False)
    b = logits_per_step(model, prompt, forced, graph=True)
    ops.set_ops("all=torch")
    if spec == "all=cuda":
        assert torch.equal(a, b), f"max logit diff {(a - b).abs().max():.4f}"
    else:
        top2 = a.topk(2, dim=-1).values
        real = (a.argmax(-1) != b.argmax(-1)) & (top2[:, 0] - top2[:, 1] > TIE_GAP)
        assert not real.any(), f"{int(real.sum())} real token mismatches"
        # Yardstick (measured 2026-12-05, these 301 steps): graph vs eager reference differ by
        # max 1.47 / mean 0.041 logits, the same as our kernels vs the reference (1.31 / 0.041):
        # ordinary bf16 rounding drift over 28 layers. A real bug (wrong position, stale cache
        # row) moves the mean by whole logits.
        assert (a - b).abs().mean() < 0.1, f"mean logit diff {(a - b).abs().mean():.4f}"
