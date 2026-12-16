"""Are the kernels right? Numbers for the thesis' method-validation figure.

    uv run python -m bench.accuracy                      (from project/)
    -> results/accuracy.json

Two levels, the same two the test suite checks (tests/test_ops.py, tests/check_e2e.py), but
measured and saved instead of pass/fail:

1. KERNEL: every GEMV / attention kernel at the real Qwen3-4B shapes, against a float64 oracle.
   A sum of thousands of bf16 products cannot be exact in any order, so "correct" means: my
   error vs float64 is no larger than PyTorch's (cuBLAS / SDPA) error vs float64. Reported:
   worst and mean |error| of both, and their ratio (< 1: mine is closer to the exact answer).
   Quantized kernels are checked against the exact answer for the SAME quantized weights: the
   kernel must compute the quantized model correctly; how good the quantization is, is
   bench/quality.py's question.

2. MODEL: every model and weight format, all=cuda vs the all-torch reference on the same
   weights, 32 teacher-forced decode steps (tests/check_e2e.py): steps where both pick the same
   next token, and the largest logit difference. Near-ties (top-1 vs top-2 within 0.25) are
   counted separately: rounding can legitimately flip them.
"""
from __future__ import annotations

import argparse

import torch

from bench.metrics import save_result
from engine import cuda_ext, ops
from engine.quant import quantize_w4, quantize_w8

DEV = "cuda"

# Qwen3-4B decode shapes (K -> N), plus the batch-8 case (largest M the GEMV takes)
LINEAR = [("q", 1, 2560, 4096), ("k/v", 1, 2560, 1024), ("o", 1, 4096, 2560),
          ("gate/up", 1, 2560, 9728), ("down", 1, 9728, 2560), ("lm_head", 1, 2560, 151936),
          ("q, batch 8", 8, 2560, 4096)]
ATTN = [128, 1024, 4096, 8192]        # context lengths, Qwen3-4B heads (32 q, 8 kv, hd 128)


def randn(shape, scale=1.0, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(shape, generator=g, device=DEV).mul(scale).to(torch.bfloat16)


def errors(got, ref, exact) -> dict:
    eg, er = (got.double() - exact).abs(), (ref.double() - exact).abs()
    return {"mine_max": eg.max().item(), "mine_mean": eg.mean().item(),
            "torch_max": er.max().item(), "torch_mean": er.mean().item(),
            "ratio_max": (eg.max() / er.max()).item(), "ratio_mean": (eg.mean() / er.mean()).item(),
            # both accumulate in fp32 and round once to bf16: the fp32 sums differ in the last few
            # bits, which only rarely moves the bf16 result, so most outputs are bit-identical
            "differ_pct": 100 * (got != ref).float().mean().item()}


def w4_values(packed):
    lo = (packed & 0xF).to(torch.int16) - 8
    hi = (packed >> 4).to(torch.int16) - 8
    return torch.stack((lo, hi), dim=2).view(packed.shape[0], -1)


def kernel_rows() -> list[dict]:
    rows = []
    for name, M, K, N in LINEAR:
        x, w = randn((M, 1, K), seed=1), randn((N, K), 0.02, seed=2)
        exact = x.double() @ w.double().T
        rows.append({"kernel": "linear (bf16)", "case": name,
                     **errors(cuda_ext.get("linear")(x, w), ops.linear_torch(x, w), exact)})
        for fmt in ("w8", "w4"):
            qw = (quantize_w8 if fmt == "w8" else quantize_w4)(w)
            if fmt == "w8":
                wq = qw.q.double() * qw.scale.double()[:, None]
            else:
                wq = w4_values(qw.q).double() * qw.scale.double().repeat_interleave(K // qw.scale.shape[1], 1)
            got = cuda_ext.get(f"linear_{fmt}")(x, qw.q, qw.scale)
            ref = getattr(ops, f"linear_{fmt}_torch")(x, qw.q, qw.scale)
            rows.append({"kernel": f"linear ({fmt})", "case": name, **errors(got, ref, x.double() @ wq.T)})
        del w
    for L in ATTN:
        nh, nkv, hd = 32, 8, 128
        q = randn((1, 1, nh, hd), seed=1)
        kc, vc = randn((1, nkv, L, hd), seed=2), randn((1, nkv, L, hd), seed=3)
        pos = L - 1
        k = kc.double().repeat_interleave(nh // nkv, dim=1)
        v = vc.double().repeat_interleave(nh // nkv, dim=1)
        s = torch.einsum("bhd,bhld->bhl", q[:, 0].double(), k) * hd ** -0.5
        exact = torch.einsum("bhl,bhld->bhd", s.softmax(-1), v).reshape(1, 1, nh * hd)
        rows.append({"kernel": "attention", "case": f"L = {L}",
                     **errors(cuda_ext.get("attention")(q, kc, vc, pos),
                              ops.attention_torch(q, kc, vc, pos), exact)})
    for r in rows:
        print(f"{r['kernel']:15s} {r['case']:12s} mean err mine/torch {r['ratio_mean']:.2f}  "
              f"max {r['ratio_max']:.2f}  outputs differing {r['differ_pct']:.1f}%")
    return rows


def model_rows(models: list[str], quants: list[str]) -> list[dict]:
    from transformers import AutoTokenizer
    from engine.config import model_dir
    from engine.model import Qwen3Model
    from tests.check_e2e import TEXT, check

    rows = []
    for name in models:
        prompt = AutoTokenizer.from_pretrained(model_dir(name))(TEXT).input_ids
        for q in quants:
            # the reference runs the SAME (quantized) weights through PyTorch ops: this checks the
            # kernels, not the quantization
            model = Qwen3Model.from_pretrained(name, quant=None if q == "none" else q)
            r = check("all=cuda", model, prompt)
            rows.append({"model": name, "format": q, **{k: v for k, v in r.items() if k != "active"}})
            print(name, q, {k: r[k] for k in ("agree", "steps", "real_mismatches", "tie_flips", "max_abs_logit_diff")})
            del model
            torch.cuda.empty_cache()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B,Qwen/Qwen3-4B")
    p.add_argument("--quants", default="none,w8,w4")
    args = p.parse_args()
    with torch.inference_mode():
        rec = {"engine": "mine", "kernels": kernel_rows(),
               "models": model_rows(args.models.split(","), args.quants.split(","))}
    save_result("accuracy", rec)


if __name__ == "__main__":
    main()
