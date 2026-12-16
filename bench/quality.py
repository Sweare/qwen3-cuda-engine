"""Model quality under weight compression: perplexity on WikiText-2 (test) + divergence from bf16.

    uv run python -m bench.quality --model Qwen/Qwen3-0.6B --quants none,w8,w4

Kernel tests prove a kernel computes the quantized model correctly. This answers the other
question: is the quantized model still good? Per format:
  ppl          perplexity over non-overlapping windows of --ctx tokens (lower is better)
  kl           mean KL(bf16 || quantized) of next-token distributions, first --kl-chunks windows
  top1         % of positions where quantized and bf16 pick the same next token
  weights_gb   bytes the model actually stores (what decode must read)
Same tokens, same windows for every format. Result: results/quality_<model>.json
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from bench.metrics import save_result
from engine import ops
from engine.config import model_dir
from engine.model import Qwen3Model


def wikitext2_ids(model: str) -> torch.Tensor:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                           repo_type="dataset")
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    tok = AutoTokenizer.from_pretrained(model_dir(model))
    return torch.tensor(tok(text)["input_ids"])


ROWS = 256   # positions per log-softmax chunk: a full [2048, 152K] fp32 copy would be 1.2 GB


@torch.inference_mode()
def evaluate(model: Qwen3Model, windows: list[torch.Tensor], ref_logp: list | None, kl_chunks: int) -> dict:
    nll, n, kl, agree, n_kl = 0.0, 0, 0.0, 0, 0
    logps = []
    model.alloc_cache(1, windows[0].numel())
    for i, w in enumerate(windows):
        ids = w.cuda()
        T = ids.numel()
        logits = model.forward(ids[None], 0, all_logits=True)[0]            # [T, V] bf16
        keep = []
        for s in range(0, T, ROWS):
            e = min(s + ROWS, T)
            logp = F.log_softmax(logits[s:e].float(), dim=-1)               # [rows, V]
            # position t predicts token t+1; the window's last position has no target
            tgt = min(e, T - 1)
            if tgt > s:
                nll -= logp[: tgt - s].gather(1, ids[s + 1: tgt + 1, None]).sum().item()
            if i < kl_chunks:
                if ref_logp is None:
                    keep.append(logp.half().cpu())                          # this IS the reference
                else:
                    r = ref_logp[i][s:e].cuda().float()
                    kl += (r.exp() * (r - logp)).sum().item()
                    agree += (r.argmax(-1) == logp.argmax(-1)).sum().item()
                    n_kl += e - s
        n += T - 1
        if keep:
            logps.append(torch.cat(keep))
        del logits
    out = {"ppl": float(torch.exp(torch.tensor(nll / n))), "tokens": n}
    if ref_logp is not None:
        out |= {"kl": kl / n_kl, "top1_agree_pct": 100 * agree / n_kl}
    return out, logps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--quants", default="none,w8,w4")
    p.add_argument("--ops", default="all=torch", help="kernels used for the forward passes")
    p.add_argument("--ctx", type=int, default=2048, help="tokens per window (2048: what GPTQ / AWQ report)")
    p.add_argument("--max-windows", type=int, default=0, help="0 = the whole test set")
    p.add_argument("--kl-chunks", type=int, default=4, help="windows used for KL / top-1 (bf16 log-probs kept on CPU: ~0.6 GB per 2048-token window)")
    args = p.parse_args()
    ops.set_ops(args.ops)

    ids = wikitext2_ids(args.model)
    windows = list(ids[: len(ids) // args.ctx * args.ctx].view(-1, args.ctx))
    if args.max_windows:
        windows = windows[: args.max_windows]
    rows, ref_logp = [], None
    assert args.quants.split(",")[0] == "none", "--quants must start with none (the bf16 reference)"
    for q in args.quants.split(","):
        quant = None if q == "none" else q
        model = Qwen3Model.from_pretrained(args.model, quant=quant)
        res, logps = evaluate(model, windows, ref_logp, args.kl_chunks)
        if quant is None:
            ref_logp = logps
        res |= {"format": q, "weights_gb": model.w.nbytes() / 1e9}
        rows.append(res)
        extra = f"  KL {res['kl']:.4f}  top-1 agree {res['top1_agree_pct']:.1f}%" if "kl" in res else ""
        print(f"{args.model} {q:5s} weights {res['weights_gb']:.2f} GB  ppl {res['ppl']:.3f}{extra}")
        del model
        torch.cuda.empty_cache()
    save_result(f"quality_{args.model.split('/')[-1]}", {"engine": "mine", "model": args.model, "ops": args.ops,
                                                          "ctx": args.ctx, "windows": len(windows),
                                                          "kl_tokens": min(args.kl_chunks, len(windows)) * args.ctx,
                                                          "fused_weights": True, "rows": rows})


if __name__ == "__main__":
    main()
