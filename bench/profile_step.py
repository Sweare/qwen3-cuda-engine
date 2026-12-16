"""Where the time of one decode step and one prefill goes, per op.

    uv run python -m bench.profile_step --ops all=torch                (from project/)
    uv run python -m bench.profile_step --context 8192 --prefill 2048

Runs torch.profiler with every op wrapped in a range "op::<name>[tag]", then reads the trace:
  GPU us      kernel time inside the op's range (accurate; the profiler doesn't slow kernels)
  kernels     kernels launched by the op per step
  CPU us      host time spent in the op (Python + dispatch + launch; inflated by the profiler)
  GPU idle %  1 - (union of kernel intervals) / (wall time of the step)
Also reports the step time WITHOUT the profiler, which is the honest wall-clock number.
Trace for Perfetto (ui.perfetto.dev): results/traces/<tag>_ctx<C>_pre<P>_{decode,prefill}.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from bench.bench_e2e import ops_tag
from bench.metrics import RESULTS, model_slug, save_result
from engine import ops
from engine.graph import DecodeGraph
from engine.model import Qwen3Model

GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")


def decode_step(model, tok, pos):
    logits = model.forward(tok, pos)
    nxt = logits[:, -1].argmax(-1)
    nxt.tolist()                                   # the per-token host sync a real engine does
    return nxt[:, None]


def unprofiled_ms(fn, n=20):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def profiled_trace(fn, n, step_name, path, tries=3):
    """Profile n calls of fn into a Chrome trace at path. The profiler's GPU tracing (CUPTI)
    sometimes fails to attach on the first session of a process and records no GPU activity
    at all; such a trace is not a measurement, so retry, and fail loudly if it persists."""
    for attempt in range(tries):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                with record_function(step_name):
                    fn()
        prof.export_chrome_trace(str(path))
        if any(e.get("cat") == "kernel" for e in json.loads(path.read_text())["traceEvents"]):
            return
        print(f"warning: profiler recorded no GPU kernels ({step_name}, try {attempt + 1}); retrying")
    raise RuntimeError(f"profiler recorded no GPU kernels for {step_name} after {tries} tries")


def union_us(intervals):
    total, end = 0.0, -1.0
    for s, e in sorted(intervals):
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


def analyze(trace_path, step_name):
    ev = json.loads(trace_path.read_text())["traceEvents"]
    ev = [e for e in ev if e.get("ph") == "X"]
    steps = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev
                   if e.get("cat") == "user_annotation" and e["name"] == step_name)
    gpu = [e for e in ev if e.get("cat") in GPU_CATS]
    gpu_ann = [e for e in ev if e.get("cat") == "gpu_user_annotation" and e["name"].startswith("op::")]
    cpu_ann = [e for e in ev if e.get("cat") == "user_annotation" and e["name"].startswith("op::")]

    def owner(k):
        mid = k["ts"] + k["dur"] / 2
        for a in gpu_ann:
            if a["ts"] <= mid <= a["ts"] + a["dur"]:
                return a["name"][4:]
        return "(outside ops)"           # argmax, .tolist() copy, slicing in model.forward

    per_step = []
    for s, e in steps:
        ks = [k for k in gpu if s <= k["ts"] < e]
        rows = defaultdict(lambda: {"gpu_us": 0.0, "kernels": 0, "cpu_us": 0.0, "calls": 0})
        for k in ks:
            r = rows[owner(k)]
            r["gpu_us"] += k["dur"]
            r["kernels"] += k.get("cat") == "kernel"
        for a in cpu_ann:
            if s <= a["ts"] < e:
                r = rows[a["name"][4:]]
                r["cpu_us"] += a["dur"]
                r["calls"] += 1
        busy = union_us([(k["ts"], k["ts"] + k["dur"]) for k in ks])
        per_step.append({"wall_us": e - s, "busy_us": busy,
                         "kernels": sum(k.get("cat") == "kernel" for k in ks),
                         "copies": sum(k.get("cat") != "kernel" for k in ks), "rows": dict(rows)})

    # median step by wall time, so one slow outlier doesn't define the table
    return sorted(per_step, key=lambda p: p["wall_us"])[len(per_step) // 2]


def group(name):
    """'linear[gate]' -> 'linear', for the per-op-type summary."""
    return name.split("[")[0]


def print_profile(title, step, unprof_ms):
    rows = step["rows"]
    gpu_total = sum(r["gpu_us"] for r in rows.values())
    print(f"\n### {title}")
    print(f"wall {step['wall_us'] / 1e3:.2f} ms with profiler, {unprof_ms:.2f} ms without | "
          f"GPU busy {step['busy_us'] / 1e3:.2f} ms | GPU idle {100 * (1 - step['busy_us'] / step['wall_us']):.1f}% | "
          f"{step['kernels']} kernels + {step['copies']} copies/memsets")
    print("\n| op | calls | kernels | GPU ms | % of GPU time | CPU ms |")
    print("|---|---|---|---|---|---|")
    by_type = defaultdict(lambda: {"gpu_us": 0.0, "kernels": 0, "cpu_us": 0.0, "calls": 0})
    for n, r in rows.items():
        for k in r:
            by_type[group(n)][k] += r[k]
    for n, r in sorted(by_type.items(), key=lambda kv: -kv[1]["gpu_us"]):
        print(f"| {n} | {r['calls']} | {r['kernels']} | {r['gpu_us'] / 1e3:.3f} | "
              f"{100 * r['gpu_us'] / gpu_total:.1f} | {r['cpu_us'] / 1e3:.2f} |")
    linear = {n: r for n, r in rows.items() if group(n) == "linear"}
    if linear:
        print("\n| linear | GPU ms | % of GPU time |")
        print("|---|---|---|")
        for n, r in sorted(linear.items(), key=lambda kv: -kv[1]["gpu_us"]):
            print(f"| {n} | {r['gpu_us'] / 1e3:.3f} | {100 * r['gpu_us'] / gpu_total:.1f} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--ops", default="all=torch")
    p.add_argument("--quant", choices=["w8", "w4", "w4awq"], default=None, help="weight-only quantization (engine/quant.py)")
    p.add_argument("--no-fuse", action="store_true", help="separate q/k/v and gate/up weights (ablation)")
    p.add_argument("--context", type=int, default=128, help="tokens already in the KV cache when decoding")
    p.add_argument("--prefill", type=int, default=512, help="prompt length for the prefill profile")
    p.add_argument("--steps", type=int, default=7, help="profiled steps (median is reported)")
    args = p.parse_args()

    active = ops.set_ops(args.ops)
    tag = ops_tag(active) + (f"+{args.quant}" if args.quant else "") + ("" if args.no_fuse else "+fused")
    name = f"{model_slug(args.model)}{tag}_ctx{args.context}_pre{args.prefill}"
    model = Qwen3Model.from_pretrained(args.model, quant=args.quant, fuse=not args.no_fuse)
    model.alloc_cache(1, max(args.context, args.prefill) + 64)
    traces = RESULTS / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, 151643, (1, max(args.context, args.prefill)), generator=g).cuda()

    # ---- decode at `context` ----
    model.forward(prompt[:, :args.context], 0)
    tok = prompt[:, -1:]
    pos = args.context
    unprof_decode = unprofiled_ms(lambda: decode_step(model, tok, pos))   # same position: cache content is irrelevant to timing
    # the same step as one CUDA graph replay (engine/graph.py): what's left once launch cost is gone
    runner = DecodeGraph(model, 1)
    graph_decode = unprofiled_ms(lambda: runner(tok, pos)[:, -1].argmax(-1).tolist())
    del runner
    ops.PROFILE = True
    for _ in range(3):
        decode_step(model, tok, pos)
    dec_path = traces / f"{name}_decode.json"
    profiled_trace(lambda: decode_step(model, tok, pos), args.steps, "step::decode", dec_path)
    ops.PROFILE = False

    # ---- prefill of `prefill` tokens ----
    def prefill():
        model.forward(prompt[:, :args.prefill], 0)[:, -1].argmax(-1).tolist()
    unprof_prefill = unprofiled_ms(prefill, n=5)
    ops.PROFILE = True
    prefill()
    pre_path = traces / f"{name}_prefill.json"
    profiled_trace(prefill, 3, "step::prefill", pre_path)
    ops.PROFILE = False

    dec, pre = analyze(dec_path, "step::decode"), analyze(pre_path, "step::prefill")
    print_profile(f"decode step, batch 1, context {args.context} ({tag})", dec, unprof_decode)
    print(f"\nsame decode step as one CUDA graph replay: {graph_decode:.2f} ms "
          f"(eager {unprof_decode:.2f} ms, GPU busy in the eager profile {dec['busy_us'] / 1e3:.2f} ms)")
    print_profile(f"prefill, {args.prefill} tokens ({tag})", pre, unprof_prefill)
    save_result(f"profile_{name}", {"model": args.model, "ops": active, "args": vars(args),
                                   "decode": dec, "decode_unprofiled_ms": unprof_decode,
                                   "decode_graph_ms": graph_decode,
                                   "prefill": pre, "prefill_unprofiled_ms": unprof_prefill})


if __name__ == "__main__":
    main()
