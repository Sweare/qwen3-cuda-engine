"""Prefill + decode loop with greedy or sampled decoding and per-token timestamps.

    uv run python -m engine.generate --model Qwen/Qwen3-0.6B --prompt "Explain the KV cache" --max-new 64
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field

import torch

from engine import ops
from engine.graph import DecodeGraph
from engine.model import Qwen3Model


@dataclass
class Sampling:
    temperature: float = 0.0        # 0 -> greedy
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 0


@dataclass
class Generation:
    tokens: list[list[int]]          # [B][n_new]
    t_start: float                   # perf_counter() at request start
    token_times: list[float] = field(default_factory=list)   # arrival of each decode step's tokens


def sample(logits: torch.Tensor, s: Sampling, gen: torch.Generator | None) -> torch.Tensor:
    """logits [B, V] -> token ids [B]."""
    if s.temperature == 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / s.temperature, dim=-1)
    if s.top_k:
        kth = probs.topk(s.top_k, dim=-1).values[:, -1:]
        probs = probs.masked_fill(probs < kth, 0)
    if s.top_p < 1.0:
        sorted_p, idx = probs.sort(dim=-1, descending=True)
        drop = sorted_p.cumsum(-1) - sorted_p > s.top_p      # keep the smallest set with mass >= top_p
        probs = probs.scatter(-1, idx, sorted_p.masked_fill(drop, 0))
    return torch.multinomial(probs, 1, generator=gen).squeeze(-1)


@torch.inference_mode()
def generate(model: Qwen3Model, prompts: list[list[int]], max_new: int, sampling: Sampling = Sampling(),
             eos_ids: tuple[int, ...] = (), on_tokens=None, graph: bool = False) -> Generation:
    """All prompts must have the same length. The KV cache must hold len(prompt) + max_new.
    graph=True replays each decode step as one CUDA graph (engine/graph.py); prefill stays eager.

    Like a streaming server, every step's tokens are copied to the host as soon as they
    exist (that copy is also the sync point the timestamps rely on).
    """
    B, T = len(prompts), len(prompts[0])
    assert all(len(p) == T for p in prompts), "equal-length prompts only"
    gen = None
    if sampling.temperature:
        gen = torch.Generator(device=model.device).manual_seed(sampling.seed)

    runner = None
    if graph and max_new > 1:
        runner = DecodeGraph.for_model(model, B)
        runner.prepare(T)                                # capture (once) before the clock starts
    out = Generation(tokens=[[] for _ in range(B)], t_start=time.perf_counter())
    ids = torch.tensor(prompts, dtype=torch.long, device=model.device)
    logits = model.forward(ids, 0)                       # prefill
    pos = T
    for step in range(max_new):
        tok = sample(logits[:, -1], sampling, gen)
        host = tok.tolist()                              # sync
        out.token_times.append(time.perf_counter())
        for b, t in enumerate(host):
            out.tokens[b].append(t)
        if on_tokens:
            on_tokens(host)
        if eos_ids and all(t in eos_ids for t in host):
            break
        if step + 1 < max_new:
            if runner:
                logits = runner(tok, pos)                # decode: one graph replay
            else:
                logits = model.forward(tok[:, None], pos)    # decode: ~550 separate launches
            pos += 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompt", default="Explain what a KV cache is in two sentences.")
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--ops", default="all=torch")
    p.add_argument("--no-chat", action="store_true", help="raw prompt, no chat template")
    p.add_argument("--graph", action="store_true", help="decode steps as CUDA graph replays")
    args = p.parse_args()

    from transformers import AutoTokenizer      # tokenizer only; the model is ours
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.no_chat:
        ids = tok(args.prompt)["input_ids"]
    else:
        text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
    print("ops:", ops.set_ops(args.ops), file=sys.stderr)
    model = Qwen3Model.from_pretrained(args.model)
    model.alloc_cache(1, len(ids) + args.max_new)

    stream = []
    def show(host):
        stream.append(host[0])
        print(tok.decode(stream[-1:]), end="", flush=True)

    g = generate(model, [ids], args.max_new, Sampling(args.temperature, args.top_k, args.top_p),
                 eos_ids=tuple(tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])), on_tokens=show,
                 graph=args.graph)
    n = len(g.token_times)
    print(f"\n\n{n} tokens, TTFT {1e3 * (g.token_times[0] - g.t_start):.1f} ms, "
          f"{(n - 1) / (g.token_times[-1] - g.token_times[0]):.1f} tok/s decode", file=sys.stderr)


if __name__ == "__main__":
    main()
