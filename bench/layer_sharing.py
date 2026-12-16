"""Upper bound for cross-layer weight sharing: decode GPU time when every layer has its own weights
vs when all layers point at ONE layer's weights (so after the first layer they can come from L2).

    uv run python -m bench.layer_sharing --models Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B,Qwen/Qwen3-4B

The shared model computes garbage; only the timing means something: it is the best case for any
architecture that reuses layer weights (ALBERT-style sharing, recurrent depth, ...). Timing is a
CUDA-graph replay of one decode step (reference ops, context 128), so it is GPU time only, without
the eager launch noise. Result: results/layer_sharing.json
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys

import torch

from bench.bench_e2e import ops_tag
from bench.metrics import measured_bandwidth_gbs, save_result
from engine import ops
from engine.model import Qwen3Model

PROMPT = 128


def graph_step_ms(model: Qwen3Model, reps: int = 200) -> float:
    """Median ms of one decode step replayed from a CUDA graph."""
    model.alloc_cache(1, PROMPT + 8)
    ids = torch.randint(0, 150000, (1, PROMPT), device="cuda")
    tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    model.forward(ids, 0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                 # warm up on the capture stream (allocator, cuBLAS)
        for _ in range(3):
            model.forward(tok, PROMPT)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        model.forward(tok, PROMPT)
    for _ in range(10):                        # ensure full P0/P2 boost clocks before timing
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    del g
    torch.cuda.empty_cache()
    return statistics.median(times)


def _tensor_bytes(t) -> int:
    if t is None:
        return 0
    return t.nbytes() if callable(getattr(t, "nbytes", None)) else t.numel() * t.element_size()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B,Qwen/Qwen3-4B")
    p.add_argument("--ops", default="all=torch")
    p.add_argument("--quant", choices=["w8", "w4", "w4awq"], default=None,
                   help="weight-only quantization (e.g. w4 to shrink 1.7B/4B layers into L2)")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    models = args.models.split(",")
    active = ops.set_ops(args.ops)
    bw = measured_bandwidth_gbs()

    # Run each model in its own subprocess so CUDA-graph memory pools from earlier models cannot
    # fragment VRAM and push Qwen3-4B BF16 over 12 GB into PCIe shared memory.
    if len(models) > 1 and not args.worker:
        rows = []
        for name in models:
            cmd = [sys.executable, "-m", "bench.layer_sharing", "--models", name,
                   "--ops", args.ops, "--worker"]
            if args.quant:
                cmd += ["--quant", args.quant]
            out = subprocess.check_output(cmd, text=True)
            for line in out.splitlines():
                if line.startswith("ROW_JSON:"):
                    rows.append(json.loads(line[len("ROW_JSON:"):]))
                else:
                    print(line)
        tag = ops_tag(active) + (f"+{args.quant}" if args.quant else "")
        save_result(f"layer_sharing_{tag}", {"engine": "mine", "tag": tag, "quant": args.quant,
                                             "ops": active, "bandwidth_gbs": bw, "rows": rows})
        return

    rows = []
    for name in models:
        m = Qwen3Model.from_pretrained(name, quant=args.quant)
        c = m.cfg
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        layer_bytes = sum(_tensor_bytes(t) for t in vars(m.w.layers[0]).values())
        head_bytes = _tensor_bytes(m.w.lm_head)
        distinct = graph_step_ms(m)
        own = m.w.layers
        m.w.layers = [own[0]] * c.layers                     # every layer reads layer 0's weights
        shared = graph_step_ms(m)
        m.w.layers = own
        row = {
            "model": name, "quant": args.quant, "layers": c.layers,
            "layer_MB": layer_bytes / 2**20, "lm_head_MB": head_bytes / 2**20,
            "distinct_ms": distinct, "shared_ms": shared, "speedup": distinct / shared,
            "free_vram_gb": round(free_gb, 2),
            # what DRAM bandwidth alone would allow (weights read once per step, KV ignored)
            "sol_distinct_ms": (c.layers * layer_bytes + head_bytes) / bw / 1e6,
            "sol_shared_dram_ms": (layer_bytes + head_bytes) / bw / 1e6,
        }
        if free_gb < 1.0:
            print(f"WARNING: only {free_gb:.2f} GB free VRAM on {name} — timing may spill over PCIe!")
        rows.append(row)
        qtag = f"+{args.quant}" if args.quant else ""
        print(f"{name:16s} [{ops_tag(active)}{qtag}] layer {row['layer_MB']:6.1f} MB | distinct {distinct:6.2f} ms (SoL {row['sol_distinct_ms']:5.2f}) "
              f"| shared {shared:6.2f} ms | {row['speedup']:4.2f}x (free VRAM {free_gb:.1f} GB)")
        if args.worker:
            print("ROW_JSON:" + json.dumps(row))
        del m
        gc.collect()
        torch.cuda.empty_cache()
    if not args.worker:
        tag = ops_tag(active) + (f"+{args.quant}" if args.quant else "")
        save_result(f"layer_sharing_{tag}", {"engine": "mine", "tag": tag, "quant": args.quant,
                                             "ops": active, "bandwidth_gbs": bw, "rows": rows})


if __name__ == "__main__":
    main()
