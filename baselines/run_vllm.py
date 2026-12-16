"""vLLM baseline for every scenario in bench/scenarios.py.

Runs in its own environment (vLLM pins an older torch than the project venv), from project/:

  uv run --isolated --no-project --python 3.12 --with vllm==0.32.0 \
      python -m baselines.run_vllm --mode both

  offline: LLM.generate(...) on the whole batch      -> e2e latency, total tok/s
  server:  `vllm serve` + streaming /v1/completions  -> TTFT, ITL p50/p90, TPOT per request
           (timestamps taken in this client, so they include HTTP + detokenize overhead)

Each (mode, scenario) -> results/vllm_<mode>_<scenario>.json
vLLM defaults (CUDA graphs on, prefix caching on, chunked prefill on) plus the flags
recorded in the result file. Prompts are unique per run, so prefix caching never hits.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from bench.metrics import (RESULTS, EnergyMeter, idle_gpu_util_pct, measured_bandwidth_gbs, print_table, request_metrics, run_metrics,
                           model_slug, save_result, speed_of_light, summarize)
from bench.scenarios import get_scenarios, make_prompts


def load_config(model: str) -> dict:
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(model, "config.json")).read_text())


def engine_flags(args) -> dict:
    """Everything we pass on top of vLLM's defaults (recorded in every result)."""
    flags = {"dtype": "bfloat16", "max_model_len": args.max_model_len, "seed": 0}
    if args.gpu_memory_utilization is not None:
        flags["gpu_memory_utilization"] = args.gpu_memory_utilization
    if args.kv_cache_memory_bytes is not None:
        flags["kv_cache_memory_bytes"] = args.kv_cache_memory_bytes
    if args.enforce_eager:
        flags["enforce_eager"] = True
    return flags


def checkpoint_quant(cfg: dict) -> str | None:
    """Pre-quantized checkpoints (e.g. Qwen/Qwen3-4B-AWQ: int4, group 128) -> the speed-of-light
    format with the same bytes per weight (bench/metrics.py QUANT_BYTES)."""
    q = cfg.get("quantization_config") or {}
    if q.get("quant_method") == "awq" and q.get("bits") == 4:
        return "w4awq"
    if q:
        raise SystemExit(f"no speed-of-light format for {q}")
    return None


def record(args, mode, sc, runs, cfg, bw, flags):
    import vllm
    s = summarize(runs)
    quant = checkpoint_quant(cfg)
    sol = speed_of_light(cfg, bw, sc, quant=quant)
    return {
        "engine": "vllm", "engine_version": vllm.__version__, "mode": mode,
        "model": args.model, "quant": quant, "flags": flags,
        "scenario": vars(sc), "warmup": args.warmup, "runs": runs,
        "summary": s, "speed_of_light": sol,
        "pct_sol_decode": 100 * s["decode_tok_s"] / sol["decode_tok_s"] if s.get("decode_tok_s") else None,
        "pct_sol_total": 100 * s["total_tok_s"] / sol["total_tok_s"] if sc.output_len > 1 else None,
    }


# ---------- offline ----------

def run_offline(args, scenarios, cfg, bw):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    flags = engine_flags(args)
    llm = LLM(model=args.model, **flags)
    meter = EnergyMeter()
    results = []
    for sc in scenarios:
        sp = SamplingParams(temperature=0, max_tokens=sc.output_len, ignore_eos=True)

        def once(run):
            prompts = [TokensPrompt(prompt_token_ids=p) for p in make_prompts(sc, run)]
            meter.start()
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            wall = time.perf_counter() - t0
            n_out = sum(len(o.outputs[0].token_ids) for o in outs)
            energy = meter.stop(n_out)
            assert n_out == sc.batch * sc.output_len, (n_out, sc)
            return {"wall_s": wall, "e2e_ms": wall * 1e3, "output_tokens": n_out,
                    "total_tok_s": n_out / wall} | energy

        idle = idle_gpu_util_pct()             # background load just before this scenario
        for w in range(args.warmup):
            once(-1 - w)
        runs = [once(r) for r in range(args.runs)]
        rec = record(args, "offline", sc, runs, cfg, bw, flags) | {"gpu_idle_util_pct": idle}
        save_result(f"vllm_offline_{model_slug(args.model)}{sc.name}", rec)
        results.append(rec)
    return results


# ---------- server ----------

def start_server(args, flags) -> subprocess.Popen:
    cli = [str(Path(sys.executable).parent / "vllm"), "serve", args.model, "--port", str(args.port)]
    for k, v in flags.items():
        opt = "--" + k.replace("_", "-")
        cli += [opt] if v is True else [opt, str(v)]
    log = open(RESULTS / "vllm_server.log", "w")
    proc = subprocess.Popen(cli, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + args.server_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"vllm serve exited ({proc.returncode}); see results/vllm_server.log")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2)
            return proc
        except OSError:
            time.sleep(2)
    proc.terminate()
    raise SystemExit("vllm serve did not become healthy; see results/vllm_server.log")


async def stream_one(session, url, model, prompt, max_tokens):
    """One streaming completion; returns request_metrics with client-side timestamps."""
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    import aiohttp
    for attempt in range(3):
        times, usage = [], None
        t0 = time.perf_counter()
        try:
            async with session.post(url, json=body) as resp:
                resp.raise_for_status()
                async for line in resp.content:
                    line = line.strip()
                    if not line.startswith(b"data: ") or line == b"data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if chunk.get("choices"):
                        times.append(time.perf_counter())
                    if chunk.get("usage"):
                        usage = chunk["usage"]["completion_tokens"]
            break
        except aiohttp.ServerDisconnectedError:
            # Race on a reused keep-alive connection: the server closed it as the request was
            # sent. Nothing was generated, so retry with a fresh clock; a disconnect mid-stream
            # is a real failure.
            if times or attempt == 2:
                raise
    m = request_metrics(t0, times)
    # one SSE chunk per decode step; if vLLM ever merges tokens, ITL would be wrong
    m["chunks_match_tokens"] = usage == len(times)
    return m


async def run_server_scenarios(args, scenarios, cfg, bw, flags):
    import aiohttp
    url = f"http://127.0.0.1:{args.port}/v1/completions"
    results = []
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for sc in scenarios:
            async def once(run):
                prompts = make_prompts(sc, run)
                t0 = time.perf_counter()
                reqs = await asyncio.gather(*[stream_one(session, url, args.model, p, sc.output_len)
                                              for p in prompts])
                wall = time.perf_counter() - t0
                if not all(r["chunks_match_tokens"] for r in reqs):
                    print(f"warning: {sc.name}: SSE chunks != tokens, ITL is per chunk", file=sys.stderr)
                return run_metrics(reqs, wall)

            idle = idle_gpu_util_pct()
            for w in range(args.warmup):
                await once(-1 - w)
            runs = [await once(r) for r in range(args.runs)]
            rec = record(args, "server", sc, runs, cfg, bw, flags) | {"gpu_idle_util_pct": idle}
            save_result(f"vllm_server_{model_slug(args.model)}{sc.name}", rec)
            results.append(rec)
    return results


def run_server(args, scenarios, cfg, bw):
    flags = engine_flags(args)
    proc = start_server(args, flags)
    try:
        return asyncio.run(run_server_scenarios(args, scenarios, cfg, bw, flags))
    finally:
        proc.terminate()
        proc.wait(timeout=60)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--scenarios", default="all", help="comma list or prefix, e.g. chat,batch_sweep")
    p.add_argument("--mode", choices=["offline", "server", "both"], default="both")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    # 8192 prompt + 256 output; vLLM's default (40960) needs more KV cache than 12 GB leaves
    p.add_argument("--max-model-len", type=int, default=8448)
    p.add_argument("--gpu-memory-utilization", type=float, default=None)
    # Fixed KV size instead of profiling. On WSL the profiler counts memory that Windows apps
    # grab during startup against vLLM, so the KV size from --gpu-memory-utilization drifts.
    p.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    p.add_argument("--enforce-eager", action="store_true", help="disable CUDA graphs (ablation)")
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--server-timeout", type=int, default=900)
    args = p.parse_args()

    scenarios = get_scenarios(args.scenarios)
    if args.mode == "both":
        # one process per mode: the offline engine must release the GPU before the server starts
        base = [a for a in sys.argv[1:] if a not in ("--mode", "both") and not a.startswith("--mode=")]
        for mode in ("offline", "server"):
            subprocess.run([sys.executable, "-m", "baselines.run_vllm", *base, "--mode", mode], check=True)
        print_table([json.loads((RESULTS / f"vllm_{m}_{sc.name}.json").read_text())
                     for m in ("offline", "server") for sc in scenarios])
        return

    cfg, bw = load_config(args.model), measured_bandwidth_gbs()
    run = run_offline if args.mode == "offline" else run_server
    print_table(run(args, scenarios, cfg, bw))


if __name__ == "__main__":
    main()
