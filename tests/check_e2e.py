"""My engine with --ops X vs the all-torch reference: 32 teacher-forced steps, token agreement.

    uv run python -m tests.check_e2e --ops rmsnorm=cuda          (from project/)
    uv run pytest tests/check_e2e.py -q                          (every op that has a kernel)

Teacher-forced: both runs see the reference's tokens as input at every step, so one early
difference can't snowball. A step counts as a real mismatch only when the reference's top-1
logit beats its top-2 by more than 2 bf16 steps (0.25 at logits ~20): smaller gaps are ties
that legitimate rounding differences can flip. Any real mismatch fails.
"""
from __future__ import annotations

import argparse

import pytest
import torch

from engine import cuda_ext, ops
from engine.model import Qwen3Model

MODEL = "Qwen/Qwen3-0.6B"
STEPS = 32
TIE_GAP = 0.25
TEXT = ("The quick brown fox jumps over the lazy dog. In 1905, Albert Einstein published four papers "
        "that changed physics: the photoelectric effect, Brownian motion, special relativity, and")


def run(model, prompt, forced, spec):
    """Logits [STEPS, V] for prefill + teacher-forced decode under ops spec."""
    ops.set_ops("all=torch")
    ops.set_ops(spec)
    model.alloc_cache(1, len(prompt) + STEPS)
    out = [model.forward(torch.tensor([prompt], device="cuda"), 0)[0, -1]]
    for i, t in enumerate(forced[:-1]):
        out.append(model.forward(torch.tensor([[t]], device="cuda"), len(prompt) + i)[0, -1])
    ops.set_ops("all=torch")
    return torch.stack(out).float()


def check(spec, model=None, prompt=None):
    if model is None:
        from transformers import AutoTokenizer
        prompt = AutoTokenizer.from_pretrained(MODEL)(TEXT).input_ids
        model = Qwen3Model.from_pretrained(MODEL)
    # reference greedy tokens, then both engines teacher-forced on them
    ops.set_ops("all=torch")
    model.alloc_cache(1, len(prompt) + STEPS)
    toks, ids, pos = [], torch.tensor([prompt], device="cuda"), 0
    for _ in range(STEPS):
        logits = model.forward(ids, pos)[0, -1]
        pos += ids.shape[1]
        toks.append(int(logits.argmax()))
        ids = torch.tensor([[toks[-1]]], device="cuda")
    ref = run(model, prompt, toks, "all=torch")
    got = run(model, prompt, toks, spec)

    top2 = ref.topk(2, dim=-1).values
    gap = top2[:, 0] - top2[:, 1]
    agree = ref.argmax(-1) == got.argmax(-1)
    real = (~agree) & (gap > TIE_GAP)
    return {
        "spec": spec, "active": {n: b for n, b in ops.set_ops(spec).items() if b == "cuda"},
        "agree": int(agree.sum()), "steps": STEPS, "real_mismatches": int(real.sum()),
        "tie_flips": int(((~agree) & ~(gap > TIE_GAP)).sum()),
        "max_abs_logit_diff": float((ref - got).abs().max()),
        "mean_abs_logit_diff": float((ref - got).abs().mean()),
    }


@pytest.fixture(scope="module")
def setup():
    from transformers import AutoTokenizer
    return Qwen3Model.from_pretrained(MODEL), AutoTokenizer.from_pretrained(MODEL)(TEXT).input_ids


@pytest.mark.parametrize("op", list(ops.REFERENCE))
def test_op_end_to_end(setup, op):
    if cuda_ext.get(op) is None:
        pytest.skip(f"no CUDA kernel for {op} yet")
    r = check(f"{op}=cuda", *setup)
    ops.set_ops("all=torch")
    assert r["real_mismatches"] == 0, r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ops", default="all=cuda")
    r = check(p.parse_args().ops)
    print(f"ops on CUDA: {list(r['active']) or 'none'}")
    print(f"token agreement {r['agree']}/{r['steps']} (tie flips {r['tie_flips']}, real mismatches "
          f"{r['real_mismatches']})  |  logit diff max {r['max_abs_logit_diff']:.3f} "
          f"mean {r['mean_abs_logit_diff']:.4f}")
    raise SystemExit(1 if r["real_mismatches"] else 0)


if __name__ == "__main__":
    main()
