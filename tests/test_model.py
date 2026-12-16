"""The PyTorch reference engine vs transformers on Qwen3-0.6B.

    uv run pytest tests/test_model.py -v        (from project/)

The reference mirrors transformers' Qwen3 op by op (same torch kernels, same casts), so the
logits are expected to be bitwise identical, which is stricter than any BF16 tolerance. If a
future torch/transformers version breaks equality, find out which op diverged before
deciding on a tolerance.
"""
import glob

import pytest
import torch
from safetensors import safe_open

from engine import ops
from engine.config import model_dir
from engine.model import Qwen3Model

MODEL = "Qwen/Qwen3-0.6B"
TEXT = ("The quick brown fox jumps over the lazy dog. In 1905, Albert Einstein published four papers "
        "that changed physics: the photoelectric effect, Brownian motion, special relativity, and")


@pytest.fixture(scope="module")
def models():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ops.set_ops("all=torch")
    tok = AutoTokenizer.from_pretrained(MODEL)
    hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
    hf = hf.cuda().eval()
    # transformers' layout: fused weights (one bigger cuBLAS GEMM) are equivalent but not
    # bit-identical, because cuBLAS may pick another kernel / summation order for another N
    mine = Qwen3Model.from_pretrained(MODEL, fuse=False)
    return tok, hf, mine


def long_ids(tok, n):
    ids = tok(TEXT * (n // 30 + 1)).input_ids[:n]
    assert len(ids) == n
    return ids


def test_tied_lm_head_matches_file():
    """0.6B ships an lm_head.weight although it is tied; we use the embedding. They must agree."""
    for f in glob.glob(str(model_dir(MODEL) / "*.safetensors")):
        with safe_open(f, "pt") as s:
            if "lm_head.weight" in s.keys():
                lm = s.get_tensor("lm_head.weight")
                emb = s.get_tensor("model.embed_tokens.weight")
                assert torch.equal(lm, emb)


@pytest.mark.parametrize("batch,length", [(1, 7), (1, 300), (2, 64)])
def test_prefill_logits_bitwise(models, batch, length):
    tok, hf, mine = models
    ids = long_ids(tok, length + batch - 1)
    x = torch.tensor([ids[b:b + length] for b in range(batch)], device="cuda")   # different rows
    mine.alloc_cache(batch, length)
    with torch.inference_mode():
        ref = hf(x).logits
        got = mine.forward(x, 0, all_logits=True)
    assert got.dtype == ref.dtype == torch.bfloat16
    assert torch.equal(got, ref), f"max |diff| {(got.float() - ref.float()).abs().max():.3g}"


def test_incremental_decode_matches_hf_generate(models):
    """32 greedy steps: transformers' own cached decode vs our prefill + one-token steps,
    teacher-forced on transformers' tokens so every step sees the same input."""
    tok, hf, mine = models
    steps = 32
    prompt = tok(TEXT).input_ids
    x = torch.tensor([prompt], device="cuda")
    with torch.inference_mode():
        out = hf.generate(x, max_new_tokens=steps, do_sample=False, temperature=None, top_p=None,
                          top_k=None, output_logits=True, return_dict_in_generate=True)
    hf_tokens = out.sequences[0, len(prompt):].tolist()
    hf_logits = torch.stack(out.logits, 1)                        # [1, steps, V]

    mine.alloc_cache(1, len(prompt) + steps)
    with torch.inference_mode():
        logits = [mine.forward(x, 0)[:, -1]]
        for i, t in enumerate(hf_tokens[:-1]):
            logits.append(mine.forward(torch.tensor([[t]], device="cuda"), len(prompt) + i)[:, -1])
    got = torch.stack(logits, 1)

    assert got.argmax(-1)[0].tolist() == hf_tokens
    assert torch.equal(got.to(hf_logits.dtype), hf_logits), \
        f"max |diff| {(got.float() - hf_logits.float()).abs().max():.3g}"


def test_generate_greedy_text(models):
    """End to end through engine.generate: same greedy text as transformers."""
    from engine.generate import generate
    tok, hf, mine = models
    prompt = tok(TEXT).input_ids
    with torch.inference_mode():
        ref = hf.generate(torch.tensor([prompt], device="cuda"), max_new_tokens=48, do_sample=False,
                          temperature=None, top_p=None, top_k=None)[0, len(prompt):].tolist()
    mine.alloc_cache(1, len(prompt) + 48)
    got = generate(mine, [prompt], 48).tokens[0]
    assert tok.decode(got) == tok.decode(ref)
