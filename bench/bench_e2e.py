"""End-to-end scenarios for my engine with any --ops spec (same prompts/metrics as vLLM).

    uv run python -m bench.bench_e2e --ops all=torch                 (from project/)
    uv run python -m bench.bench_e2e --ops rmsnorm=cuda --scenarios chat,batch_sweep

Each scenario -> results/mine_<tag>_<scenario>.json  (tag "ref" for all=torch)
"""
from __future__ import annotations

import argparse
import json
import platform

import torch

from bench.metrics import (EnergyMeter, idle_gpu_util_pct, measured_bandwidth_gbs, print_table, request_metrics, run_metrics,
                           model_slug, save_result, speed_of_light, summarize)
from bench.scenarios import get_scenarios, make_prompts
from engine import ops
from engine.config import model_dir
from engine.generate import generate
from engine.model import Qwen3Model


def ops_tag(active: dict) -> str:
    cuda = sorted(n for n, b in active.items() if b == "cuda")
    if not cuda:
        return "ref"
    return "all-cuda" if len(cuda) == len(active) else "+".join(cuda)


def run_scenario(model, sc, runs, warmup, graph=False):
    model.alloc_cache(sc.batch, sc.prompt_len + sc.output_len)
    meter = EnergyMeter()

    def once(run):
        torch.cuda.synchronize()
        meter.start()
        g = generate(model, make_prompts(sc, run), sc.output_len, graph=graph)
        energy = meter.stop(sc.batch * sc.output_len)    # whole request: prefill + decode
        assert all(len(t) == sc.output_len for t in g.tokens)
        # the whole batch shares one timeline: every request sees the same token times
        req = request_metrics(g.t_start, g.token_times)
        return run_metrics([req] * sc.batch, g.token_times[-1] - g.t_start) | energy

    for w in range(warmup):
        once(-1 - w)
    return [once(r) for r in range(runs)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--ops", default="all=torch")
    p.add_argument("--scenarios", default="all")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--quant", choices=["w8", "w4", "w4awq"], default=None, help="weight-only quantization (engine/quant.py)")
    p.add_argument("--no-fuse", action="store_true",
                   help="keep q/k/v and gate/up as separate weights (transformers' layout; fusion ablation)")
    p.add_argument("--graph", action="store_true", help="decode steps as CUDA graph replays (engine/graph.py)")
    p.add_argument("--tag", default=None, help="name in the result file (default: from --ops)")
    args = p.parse_args()

    active = ops.set_ops(args.ops)
    # tag flags mark departures from the plain transformers-like engine (older results: unfused)
    tag = ((args.tag or ops_tag(active)) + (f"+{args.quant}" if args.quant else "")
           + ("" if args.no_fuse else "+fused") + ("+graph" if args.graph else ""))
    cfg = json.loads((model_dir(args.model) / "config.json").read_text())
    bw = measured_bandwidth_gbs()
    model = Qwen3Model.from_pretrained(args.model, quant=args.quant, fuse=not args.no_fuse)

    results = []
    for sc in get_scenarios(args.scenarios):
        idle = idle_gpu_util_pct()                 # background load just before this scenario
        runs = run_scenario(model, sc, args.runs, args.warmup, graph=args.graph)
        s, sol = summarize(runs), speed_of_light(cfg, bw, sc, quant=args.quant)
        rec = {
            "engine": "mine", "tag": tag, "ops": active, "model": args.model, "quant": args.quant,
            "cuda_graph": args.graph, "fused_weights": not args.no_fuse,
            "engine_version": {"torch": torch.__version__, "cuda": torch.version.cuda,
                               "python": platform.python_version()},
            "scenario": vars(sc), "warmup": args.warmup, "runs": runs,
            "summary": s, "speed_of_light": sol,
            "pct_sol_decode": 100 * s["decode_tok_s"] / sol["decode_tok_s"] if s.get("decode_tok_s") else None,
            "pct_sol_total": None,
            "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "gpu_idle_util_pct": idle,
        }
        save_result(f"mine_{model_slug(args.model)}{tag}_{sc.name}", rec)
        results.append(rec)
        print_table([rec])
    print_table(results)


if __name__ == "__main__":
    main()
