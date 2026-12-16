#!/usr/bin/env python3
"""
gpu_report.py - one-shot GPU characterization (workbook Steps 0-9).

Run from the repo root:
    uv run bench/gpu_report.py                 # full run, ~4 minutes
    uv run bench/gpu_report.py --quick         # ~1.5 minutes (15 s sustained runs)
    uv run bench/gpu_report.py --skip-sustained
    uv run bench/gpu_report.py --model "MyModel:7.6:28:4:128"   # name:params_B:layers:kv_heads:head_dim

Writes:
    gpu_peaks.json   - every number, machine-readable
    gpu_report.md    - the same results as readable tables (paste into LOG.md)

Needs: torch (CUDA build), nvidia-ml-py, numpy (optional, silences a torch warning).
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import pynvml
import torch

# ----------------------------------------------------------------------------
# Spec sheet numbers (dense, from TechPowerUp). Add your card here if different.
# Matched by substring of the device name.
# ----------------------------------------------------------------------------
SPECS = {
    "RTX 4070 SUPER": dict(
        bw_gbs=504.2,
        fp32_tflops=35.48,           # CUDA cores
        tf32_tflops=35.48,           # tensor cores
        fp16_tflops_fp32acc=70.96,   # tensor cores, FP32 accumulate (PyTorch default)
        fp16_tflops_fp16acc=141.9,   # tensor cores, FP16 accumulate
        bf16_tflops=70.96,
        rated_boost_mhz=2475,
    ),
}

# Models for the capacity estimate (approximate public values; edit freely).
# name, params in billions, layers, kv_heads, head_dim
MODELS = [
    ("Qwen2.5-0.5B", 0.49, 24, 2, 64),
    ("Llama-3.2-1B", 1.24, 16, 8, 64),
    ("Llama-3.2-3B", 3.21, 28, 8, 128),
    ("Llama-3.1-8B", 8.03, 32, 8, 128),
]


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------
def log(msg: str = "") -> None:
    print(msg, flush=True)


def section(title: str) -> None:
    log(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def sync() -> None:
    torch.cuda.synchronize()


def _s(v):
    """NVML returns bytes in older pynvml versions."""
    return v.decode() if isinstance(v, bytes) else v


def nvml_safe(fn, *args, default=None):
    """Call an NVML function; return `default` if unsupported (common on WSL)."""
    if fn is None:
        return default
    try:
        return fn(*args)
    except pynvml.NVMLError:
        return default


def nvml_attr(*names):
    """First pynvml attribute that exists (names changed between versions)."""
    for n in names:
        v = getattr(pynvml, n, None)
        if v is not None:
            return v
    return None


def fmt(v, nd=1, unit=""):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:,.{nd}f}{unit}"
    return f"{v}{unit}"


def pct(measured, reference):
    if measured is None or not reference:
        return None
    return 100.0 * measured / reference


def free_gpu() -> None:
    sync()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------
def warmup_for(fn, seconds: float) -> float:
    """Run fn (synced) for at least `seconds`. Returns seconds per call (rough)."""
    sync()
    n = 0
    t0 = time.perf_counter()
    while True:
        fn()
        sync()
        n += 1
        elapsed = time.perf_counter() - t0
        if elapsed >= seconds and n >= 2:
            return elapsed / n


def bench(fn, warmup_s=0.3, target_s=0.5, min_reps=5, max_reps=2000) -> dict:
    """GPU-side timing with CUDA events. Reps chosen so the run lasts ~target_s."""
    per_call = warmup_for(fn, warmup_s)
    reps = int(min(max_reps, max(min_reps, target_s / max(per_call, 1e-7))))
    pairs = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        pairs.append((s, e))
    sync()
    ms = [s.elapsed_time(e) for s, e in pairs]
    return {"median_ms": statistics.median(ms), "min_ms": min(ms), "max_ms": max(ms), "reps": reps}


def wall_bench(fn, warmup_s=0.3, target_s=1.0, min_reps=3, max_reps=200) -> dict:
    """Wall-clock timing, synced around every call (for host<->device copies)."""
    per_call = warmup_for(fn, warmup_s)
    reps = int(min(max_reps, max(min_reps, target_s / max(per_call, 1e-7))))
    ms = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ms.append((time.perf_counter() - t0) * 1e3)
    return {"median_ms": statistics.median(ms), "min_ms": min(ms), "max_ms": max(ms), "reps": reps}


def top_kernel(fn) -> str | None:
    """Name of the CUDA kernel that took the most time in one call of fn."""
    try:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            sync()
        best, best_t = None, -1.0
        for ev in prof.key_averages():
            t = getattr(ev, "device_time_total", None)
            if t is None:
                t = getattr(ev, "cuda_time_total", 0)
            if t > best_t:
                best, best_t = ev.key, t
        return best
    except Exception:
        return None


def kernel_hardware(name: str | None) -> str:
    if not name:
        return "unknown"
    n = name.lower()
    if "sgemm" in n and "tensorop" not in n:
        return "CUDA cores"
    tensor_marks = ("tensorop", "xmma", "hmma", "s16816", "f16f16", "bf16", "h16816", "s1688", "tf32", "wgmma", "gemmk1")
    if any(m in n for m in tensor_marks):
        return "tensor cores"
    return "unclear (check name)"


# ----------------------------------------------------------------------------
# NVML background sampler + throttle reasons
# ----------------------------------------------------------------------------
_REASON_BITS = [
    ("gpu_idle", "nvmlClocksEventReasonGpuIdle", "nvmlClocksThrottleReasonGpuIdle"),
    ("sw_power_cap", "nvmlClocksEventReasonSwPowerCap", "nvmlClocksThrottleReasonSwPowerCap"),
    ("hw_slowdown", "nvmlClocksEventReasonHwSlowdown", "nvmlClocksThrottleReasonHwSlowdown"),
    ("sw_thermal", "nvmlClocksEventReasonSwThermalSlowdown", "nvmlClocksThrottleReasonSwThermalSlowdown"),
    ("hw_thermal", "nvmlClocksEventReasonHwThermalSlowdown", "nvmlClocksThrottleReasonHwThermalSlowdown"),
    ("hw_power_brake", "nvmlClocksEventReasonHwPowerBrakeSlowdown", "nvmlClocksThrottleReasonHwPowerBrakeSlowdown"),
]
_IDLE_BIT = nvml_attr("nvmlClocksEventReasonGpuIdle", "nvmlClocksThrottleReasonGpuIdle") or 0


def reason_names(mask) -> list[str]:
    if not mask:
        return []
    out = []
    for label, new_name, old_name in _REASON_BITS:
        bit = nvml_attr(new_name, old_name)
        if bit and mask & bit:
            out.append(label)
    return out


class NvmlSampler:
    """Reads GPU sensors every `interval` s in a background thread.

    with NvmlSampler(handle) as s:
        ...work...
    s.rows -> list of dicts
    """

    def __init__(self, handle, interval=0.2):
        self.handle = handle
        self.interval = interval
        self.rows: list[dict] = []
        self.t0 = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._reasons_fn = nvml_attr(
            "nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"
        )

    def _run(self):
        h = self.handle
        while not self._stop.is_set():
            power_mw = nvml_safe(pynvml.nvmlDeviceGetPowerUsage, h)
            self.rows.append({
                "t": time.perf_counter() - self.t0,
                "temp_c": nvml_safe(pynvml.nvmlDeviceGetTemperature, h, pynvml.NVML_TEMPERATURE_GPU),
                "power_w": power_mw / 1000 if power_mw is not None else None,
                "sm_mhz": nvml_safe(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_SM),
                "mem_mhz": nvml_safe(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_MEM),
                "fan_pct": nvml_safe(pynvml.nvmlDeviceGetFanSpeed, h),
                "reasons": nvml_safe(self._reasons_fn, h),
            })
            self._stop.wait(self.interval)

    def __enter__(self):
        self.t0 = time.perf_counter()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


# ----------------------------------------------------------------------------
# Step 0 - device
# ----------------------------------------------------------------------------
def device_info(handle) -> dict:
    p = torch.cuda.get_device_properties(0)
    power_mw = nvml_safe(pynvml.nvmlDeviceGetPowerManagementLimit, handle)
    l2 = getattr(p, "L2_cache_size", None)
    info = {
        "name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "l2_cache_mb": round(l2 / 2**20, 1) if l2 else None,
        "vram_gb": round(p.total_memory / 2**30, 2),
        "memory_bus_width_bits": nvml_safe(getattr(pynvml, "nvmlDeviceGetMemoryBusWidth", None), handle),
        "max_sm_clock_mhz": nvml_safe(pynvml.nvmlDeviceGetMaxClockInfo, handle, pynvml.NVML_CLOCK_SM),
        "max_mem_clock_mhz": nvml_safe(pynvml.nvmlDeviceGetMaxClockInfo, handle, pynvml.NVML_CLOCK_MEM),
        "power_limit_w": power_mw / 1000 if power_mw else None,
        "pcie_max_gen": nvml_safe(pynvml.nvmlDeviceGetMaxPcieLinkGeneration, handle),
        "pcie_max_width": nvml_safe(pynvml.nvmlDeviceGetMaxPcieLinkWidth, handle),
        "driver": _s(nvml_safe(pynvml.nvmlSystemGetDriverVersion)),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
    }
    for k, v in info.items():
        log(f"  {k:24s} {v}")
    return info


def find_spec(name: str):
    for key, spec in SPECS.items():
        if key.lower() in name.lower():
            return key, spec
    return None, None


# ----------------------------------------------------------------------------
# Step 2 - memory bandwidth
# ----------------------------------------------------------------------------
def measure_bandwidth(handle, device: dict, spec: dict | None, big_bytes=1 << 30, quick=False) -> dict:
    free_gpu()
    sweep = []
    size = 1 << 20
    log("  copy sweep (bytes counted = read + write):")
    while size <= big_bytes:
        n = size // 2
        src = torch.empty(n, dtype=torch.float16, device="cuda")
        dst = torch.empty_like(src)
        st = bench(lambda: dst.copy_(src), warmup_s=0.2, target_s=0.15 if quick else 0.3)
        gbs = 2 * size / (st["median_ms"] / 1e3) / 1e9
        sweep.append({"mb": size / 2**20, "gbs": round(gbs, 1)})
        log(f"    {size / 2**20:8.0f} MB  {gbs:8.1f} GB/s")
        del src, dst
        size *= 2
    free_gpu()

    n = big_bytes // 2
    nbytes = n * 2
    src = torch.empty(n, dtype=torch.float16, device="cuda").fill_(1)
    dst = torch.empty_like(src)

    # A ceiling is estimated by the BEST of several separate rounds (median within a round):
    # other work on the GPU (on WSL, Windows itself) can only lower a round, never raise it.
    # One 2 s median once came out 17% low under a background burst and every speed-of-light
    # derived from it was wrong; the per-round values are kept to show the spread.
    rounds = 2 if quick else 5
    ops = {"copy": (lambda: dst.copy_(src), 2 * nbytes), "read": (lambda: src.sum(dtype=torch.float32), nbytes),
           "write": (lambda: dst.fill_(0), nbytes)}
    per_round = {k: [] for k in ops}
    mem_mhz_load = None
    for r in range(rounds):
        for k, (fn, b) in ops.items():
            st = bench(fn, warmup_s=1.0 if r == 0 else 0.3, target_s=1.0)
            per_round[k].append(b / (st["median_ms"] / 1e3) / 1e9)
        if mem_mhz_load is None:              # memory clock while copies are in flight
            for _ in range(30):
                dst.copy_(src)
            mem_mhz_load = nvml_safe(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_MEM)
            sync()
        time.sleep(0.5)
    del src, dst
    free_gpu()

    copy_gbs, read_gbs, write_gbs = (max(per_round[k]) for k in ("copy", "read", "write"))
    log(f"  {rounds} rounds, best kept:  " + "   ".join(
        f"{k} {min(v):.0f}-{max(v):.0f}" for k, v in per_round.items()) + " GB/s")

    # theoretical ceiling at the clock the memory actually ran at:
    # GDDR data rate per pin = 2 x reported MHz;  BW = rate x bus_width / 8
    bus = device.get("memory_bus_width_bits")
    ceiling = 2 * mem_mhz_load * 1e6 * bus / 8 / 1e9 if (bus and mem_mhz_load) else None
    spec_bw = spec["bw_gbs"] if spec else None

    res = {
        "test_size_mb": big_bytes / 2**20,
        "copy_gbs": copy_gbs,
        "read_gbs": read_gbs,
        "write_gbs": write_gbs,
        "best_gbs": max(copy_gbs, read_gbs, write_gbs),
        "mem_clock_under_load_mhz": mem_mhz_load,
        "ceiling_at_load_clock_gbs": ceiling,
        "spec_gbs": spec_bw,
        "sweep": sweep,
        "rounds_gbs": {k: [round(x, 1) for x in v] for k, v in per_round.items()},
    }
    for k in ("copy", "read", "write"):
        v = res[f"{k}_gbs"]
        res[f"{k}_pct_spec"] = pct(v, spec_bw)
        res[f"{k}_pct_ceiling"] = pct(v, ceiling)
        log(f"  {k:5s} 1 GB: {v:7.1f} GB/s   {fmt(pct(v, spec_bw))}% of spec   "
            f"{fmt(pct(v, ceiling))}% of clock ceiling")
    log(f"  memory clock under load: {mem_mhz_load} MHz  -> ceiling {fmt(ceiling)} GB/s")
    return res


# ----------------------------------------------------------------------------
# Step 3 - compute
# ----------------------------------------------------------------------------
def measure_compute(handle, spec: dict | None, N=8192) -> dict:
    free_gpu()
    flops = 2 * N**3
    prev_prec = torch.get_float32_matmul_precision()
    runs = [
        ("fp32_cuda_cores", torch.float32, "highest", "fp32_tflops"),
        ("tf32_tensor", torch.float32, "high", "tf32_tflops"),
        ("fp16_tensor", torch.float16, None, "fp16_tflops_fp32acc"),
        ("bf16_tensor", torch.bfloat16, None, "bf16_tflops"),
    ]
    out = {"N": N}
    try:
        for key, dtype, prec, spec_key in runs:
            if prec:
                torch.set_float32_matmul_precision(prec)
            a = torch.randn(N, N, dtype=dtype, device="cuda")
            b = torch.randn(N, N, dtype=dtype, device="cuda")
            c = torch.empty_like(a)
            fn = lambda: torch.matmul(a, b, out=c)  # noqa: E731
            st = bench(fn, warmup_s=1.0, target_s=2.0)
            # SM clock while matmuls are in flight (the clock the card really ran at)
            for _ in range(10):
                fn()
            sm_mhz = nvml_safe(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM)
            sync()
            kname = top_kernel(fn)
            tflops = flops / (st["median_ms"] / 1e3) / 1e12
            spec_v = spec[spec_key] if spec else None
            clock_scale = sm_mhz / spec["rated_boost_mhz"] if (spec and sm_mhz) else None
            out[key] = {
                "tflops": tflops,
                "best_tflops": flops / (st["min_ms"] / 1e3) / 1e12,
                "sm_clock_under_load_mhz": sm_mhz,
                "pct_spec": pct(tflops, spec_v),
                "pct_spec_at_load_clock": pct(tflops, spec_v * clock_scale) if (spec_v and clock_scale) else None,
                "intensity_flop_per_byte": 2 * N / (3 * a.element_size()),
                "kernel": kname,
                "hardware": kernel_hardware(kname),
                "precision_setting": prec,
            }
            log(f"  {key:16s} {tflops:6.1f} TFLOPS  {fmt(out[key]['pct_spec'])}% of spec  "
                f"{fmt(out[key]['pct_spec_at_load_clock'])}% at {sm_mhz} MHz  "
                f"[{out[key]['hardware']}]  {kname or ''}")
            del a, b, c
            free_gpu()
    finally:
        torch.set_float32_matmul_precision(prev_prec)
    return out


def roofline_sweep(peak_tflops: float, bw_gbs: float, quick=False) -> list[dict]:
    """Square FP16 matmuls of growing N: watch them cross the ridge."""
    free_gpu()
    rows = []
    bw_tbs = bw_gbs / 1e3
    for N in (128, 256, 512, 1024, 2048, 4096, 8192):
        a = torch.randn(N, N, dtype=torch.float16, device="cuda")
        b = torch.randn(N, N, dtype=torch.float16, device="cuda")
        c = torch.empty_like(a)
        st = bench(lambda: torch.matmul(a, b, out=c), warmup_s=0.2, target_s=0.25 if quick else 0.5)
        tflops = 2 * N**3 / (st["median_ms"] / 1e3) / 1e12
        intensity = N / 3  # 2N^3 / (3 * N^2 * 2 bytes)
        predicted = min(peak_tflops, intensity * bw_tbs)
        rows.append({
            "N": N, "intensity": intensity, "predicted_tflops": predicted, "tflops": tflops,
            "us_per_call": st["median_ms"] * 1e3,
            "bound": "compute" if intensity * bw_tbs >= peak_tflops else "memory",
        })
        log(f"  N={N:5d}  I={intensity:7.1f}  predicted {predicted:6.1f}  measured {tflops:6.1f} TFLOPS  "
            f"({st['median_ms'] * 1e3:8.1f} us)")
        del a, b, c
    free_gpu()
    return rows


def decode_sweep(peak_tflops: float, bw_gbs: float, K=4096, Nout=16384, quick=False) -> list[dict]:
    """(B x K) @ (K x N) in FP16: the LLM decode shape. Intensity ~ B for small B.
    The weight (128 MB) is larger than the 48 MB L2 on purpose: a 4096 x 4096 one (32 MB) stays
    in L2 across timed repeats and "beats" DRAM at small B, which no real decode step does."""
    free_gpu()
    rows = []
    W = torch.randn(K, Nout, dtype=torch.float16, device="cuda")
    bw_tbs = bw_gbs / 1e3
    for B in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        x = torch.randn(B, K, dtype=torch.float16, device="cuda")
        y = torch.empty(B, Nout, dtype=torch.float16, device="cuda")
        st = bench(lambda: torch.matmul(x, W, out=y), warmup_s=0.2, target_s=0.25 if quick else 0.5)
        sec = st["median_ms"] / 1e3
        flops = 2 * B * K * Nout
        nbytes = 2 * (K * Nout + B * K + B * Nout)
        intensity = flops / nbytes
        rows.append({
            "B": B, "intensity": intensity,
            "predicted_tflops": min(peak_tflops, intensity * bw_tbs),
            "tflops": flops / sec / 1e12,
            "effective_gbs": nbytes / sec / 1e9,
            "us_per_call": sec * 1e6,
        })
        log(f"  B={B:5d}  I={intensity:7.1f}  {rows[-1]['tflops']:6.2f} TFLOPS  "
            f"{rows[-1]['effective_gbs']:7.1f} GB/s  {sec * 1e6:8.1f} us")
        del x, y
    del W
    free_gpu()
    return rows


# ----------------------------------------------------------------------------
# Step 5 - launch cost
# ----------------------------------------------------------------------------
def measure_launch(n_ops=10000) -> dict:
    free_gpu()
    t = torch.zeros(1, dtype=torch.float32, device="cuda")

    def adder():
        for _ in range(n_ops):
            t.add_(1)

    # GPU-side (events)
    ev = bench(adder, warmup_s=0.5, target_s=2.0, min_reps=3, max_reps=50)
    eager_events_us = ev["median_ms"] * 1e3 / n_ops

    # wall clock (what a real generation loop pays)
    walls = []
    for _ in range(7):
        sync()
        t0 = time.perf_counter()
        adder()
        sync()
        walls.append(time.perf_counter() - t0)
    eager_wall_us = statistics.median(walls) * 1e6 / n_ops

    # CPU-only dispatch baseline (no GPU at all)
    tc = torch.zeros(1)
    cpu = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(n_ops):
            tc.add_(1)
        cpu.append(time.perf_counter() - t0)
    cpu_us = statistics.median(cpu) * 1e6 / n_ops

    # CUDA graph replay
    graph_us = None
    try:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                t.add_(1)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            adder()
        gr = bench(g.replay, warmup_s=0.3, target_s=1.0, min_reps=3, max_reps=200)
        graph_us = gr["median_ms"] * 1e3 / n_ops
    except Exception as ex:  # graphs can fail on unusual setups; keep the rest
        log(f"  CUDA graph failed: {ex}")

    res = {
        "ops_per_measurement": n_ops,
        "cpu_dispatch_us": cpu_us,
        "eager_events_us": eager_events_us,
        "eager_wall_us": eager_wall_us,
        "graph_us": graph_us,
        "graph_speedup": eager_wall_us / graph_us if graph_us else None,
    }
    log(f"  CPU-only dispatch     {cpu_us:7.2f} us/op")
    log(f"  eager (events)        {eager_events_us:7.2f} us/op")
    log(f"  eager (wall clock)    {eager_wall_us:7.2f} us/op")
    log(f"  CUDA graph replay     {fmt(graph_us, 2)} us/op   ({fmt(res['graph_speedup'])}x faster)")
    return res


# ----------------------------------------------------------------------------
# Step 6 - sustained run
# ----------------------------------------------------------------------------
def sustained_run(handle, func, work_per_call, scale, seconds=60, slice_s=1.0, warmup_s=3.0) -> dict:
    """Run func back-to-back for `seconds`, rate per ~1 s slice, NVML sampled in background.
    work_per_call: FLOPs or bytes per call. scale: 1e12 -> TFLOPS, 1e9 -> GB/s."""
    per_call = warmup_for(func, warmup_s)  # time-based warmup: clocks out of idle
    calls_per_slice = max(1, round(slice_s / per_call))

    energy_before = nvml_safe(pynvml.nvmlDeviceGetTotalEnergyConsumption, handle)  # mJ
    slices = []
    total_calls = 0
    with NvmlSampler(handle, interval=0.2) as sampler:
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < seconds:
            s0 = time.perf_counter()
            for _ in range(calls_per_slice):
                func()
            sync()
            dt = time.perf_counter() - s0
            total_calls += calls_per_slice
            slices.append({"t": round(time.perf_counter() - t_start, 2),
                           "rate": calls_per_slice * work_per_call / dt / scale})
        elapsed = time.perf_counter() - t_start
        sampler_offset = t_start - sampler.t0
    energy_after = nvml_safe(pynvml.nvmlDeviceGetTotalEnergyConsumption, handle)

    # keep only samples taken during the measured window, and not idle
    active = [
        r for r in sampler.rows
        if sampler_offset <= r["t"] <= sampler_offset + elapsed
        and not (r["reasons"] and r["reasons"] & _IDLE_BIT)
    ]

    def col(name):
        return [r[name] for r in active if r[name] is not None]

    powers, temps, sms, mems = col("power_w"), col("temp_c"), col("sm_mhz"), col("mem_mhz")
    avg_power = statistics.mean(powers) if powers else None
    if energy_before is not None and energy_after is not None:
        joules, energy_source = (energy_after - energy_before) / 1000, "nvml_energy_counter"
    elif avg_power is not None:
        joules, energy_source = avg_power * elapsed, "avg_power_x_time"
    else:
        joules, energy_source = None, "unavailable"

    rates = [s["rate"] for s in slices]
    first = rates[:5]
    second_half = [s["rate"] for s in slices if s["t"] >= seconds / 2] or rates
    masks = [r["reasons"] for r in active if r["reasons"] is not None]
    return {
        "seconds": round(elapsed, 1),
        "first_5s": statistics.median(first),
        "sustained": statistics.median(second_half),
        "worst_slice": min(rates),
        "peak_temp_c": max(temps) if temps else None,
        "avg_power_w": avg_power,
        "max_power_w": max(powers) if powers else None,
        "sm_mhz_min": min(sms) if sms else None,
        "sm_mhz_max": max(sms) if sms else None,
        "mem_mhz_min": min(mems) if mems else None,
        "joules": joules,
        "energy_source": energy_source,
        "work_per_joule": total_calls * work_per_call / joules if joules else None,
        "throttle_reasons": sorted({n for m in masks for n in reason_names(m)}) if masks else "unsupported",
        "slices": slices,
        "_samples": sampler.rows,
    }


def run_sustained(handle, seconds: int, burst_tflops: float | None, burst_gbs: float | None, cooldown=10) -> dict:
    out = {}
    free_gpu()
    N = 8192
    a = torch.randn(N, N, dtype=torch.float16, device="cuda")
    b = torch.randn(N, N, dtype=torch.float16, device="cuda")
    c = torch.empty_like(a)
    log(f"  FP16 matmul for {seconds} s ...")
    r = sustained_run(handle, lambda: torch.matmul(a, b, out=c), 2 * N**3, 1e12, seconds)
    r["vs_step3_burst_pct"] = pct(r["sustained"], burst_tflops)
    out["matmul_fp16"] = r
    _print_sustained("FP16 matmul", r, "TFLOPS", "FLOP")
    del a, b, c
    free_gpu()

    log(f"\n  cooling down {cooldown} s ...")
    time.sleep(cooldown)

    src = torch.empty(512 * 1024 * 1024, dtype=torch.float16, device="cuda")
    dst = torch.empty_like(src)
    log(f"  1 GB copy for {seconds} s ...")
    r = sustained_run(handle, lambda: dst.copy_(src), 2 * src.numel() * src.element_size(), 1e9, seconds)
    r["vs_step2_burst_pct"] = pct(r["sustained"], burst_gbs)
    out["copy"] = r
    _print_sustained("Copy", r, "GB/s", "B")
    del src, dst
    free_gpu()
    return out


def _print_sustained(name, r, unit, work_unit):
    log(f"  --- {name} ({r['seconds']} s) ---")
    log(f"    first 5 s     {r['first_5s']:.1f} {unit}")
    log(f"    sustained     {r['sustained']:.1f} {unit}")
    log(f"    worst slice   {r['worst_slice']:.1f} {unit}")
    log(f"    peak temp     {r['peak_temp_c']} C")
    log(f"    power         avg {fmt(r['avg_power_w'], 0)} W, max {fmt(r['max_power_w'], 0)} W")
    log(f"    SM clock      {r['sm_mhz_min']}-{r['sm_mhz_max']} MHz, mem min {r['mem_mhz_min']} MHz")
    if r["joules"]:
        log(f"    energy        {r['joules']:.0f} J ({r['energy_source']}), "
            f"{r['work_per_joule'] / 1e9:.1f} G{work_unit}/J")
    log(f"    throttle      {r['throttle_reasons']}")


# ----------------------------------------------------------------------------
# Step 7 - host <-> device
# ----------------------------------------------------------------------------
PCIE_GBS_PER_LANE = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}


def measure_host(handle, vram_gbs: float, mb=256) -> dict:
    free_gpu()
    n = mb * 2**20 // 2
    nbytes = n * 2
    gpu = torch.empty(n, dtype=torch.float16, device="cuda")
    pageable = torch.empty(n, dtype=torch.float16).fill_(1)
    pinned = torch.empty(n, dtype=torch.float16, pin_memory=True).fill_(1)

    def gbs(st):
        return nbytes / (st["median_ms"] / 1e3) / 1e9

    res = {
        "size_mb": mb,
        "h2d_pageable_gbs": gbs(wall_bench(lambda: gpu.copy_(pageable))),
        "h2d_pinned_gbs": gbs(wall_bench(lambda: gpu.copy_(pinned, non_blocking=True))),
        "d2h_pageable_gbs": gbs(wall_bench(lambda: pageable.copy_(gpu))),
        "d2h_pinned_gbs": gbs(wall_bench(lambda: pinned.copy_(gpu, non_blocking=True))),
    }
    # read the link state while transfers are in flight (it drops to a low gen when idle)
    for _ in range(8):
        gpu.copy_(pinned, non_blocking=True)
    res["pcie_gen_under_load"] = nvml_safe(pynvml.nvmlDeviceGetCurrPcieLinkGeneration, handle)
    res["pcie_width_under_load"] = nvml_safe(pynvml.nvmlDeviceGetCurrPcieLinkWidth, handle)
    sync()
    g, w = res["pcie_gen_under_load"], res["pcie_width_under_load"]
    res["pcie_theoretical_gbs"] = PCIE_GBS_PER_LANE.get(g, 0) * w if (g and w) else None
    res["vram_to_pcie_ratio"] = vram_gbs / res["h2d_pinned_gbs"] if res["h2d_pinned_gbs"] else None

    for k in ("h2d_pageable", "h2d_pinned", "d2h_pageable", "d2h_pinned"):
        log(f"  {k:14s} {res[k + '_gbs']:6.1f} GB/s")
    log(f"  PCIe under load: gen {g} x{w}  (theoretical {fmt(res['pcie_theoretical_gbs'])} GB/s)")
    log(f"  VRAM is {fmt(res['vram_to_pcie_ratio'])}x faster than pinned RAM->GPU")
    del gpu, pageable, pinned
    free_gpu()
    return res


# ----------------------------------------------------------------------------
# Step 8 - capacity
# ----------------------------------------------------------------------------
def estimate_capacity(bw_gbs: float, pcie_gbs: float | None, models, headroom=0.10) -> dict:
    free_gpu()
    free_b, total_b = torch.cuda.mem_get_info()
    usable = free_b * (1 - headroom)
    bw = bw_gbs * 1e9
    rows = []
    for name, params_b, layers, kv_heads, head_dim in models:
        for prec, bytes_per_param in (("fp16", 2.0), ("int4", 0.5)):
            weights = params_b * 1e9 * bytes_per_param
            kv_per_tok = 2 * layers * kv_heads * head_dim * 2  # K and V, kept in fp16
            fits = weights < usable
            max_ctx = int((usable - weights) / kv_per_tok) if fits else 0
            tok_s_short = bw / weights if fits else None
            tok_s_4k = bw / (weights + kv_per_tok * 4096) if (fits and max_ctx >= 4096) else None
            spill = None
            if not fits and pcie_gbs:
                on_gpu = usable * 0.95
                off = weights - on_gpu
                sec = on_gpu / bw + off / (pcie_gbs * 1e9)
                spill = 1 / sec
            rows.append({
                "model": name, "precision": prec, "weights_gb": weights / 1e9,
                "kv_kb_per_token": kv_per_tok / 1024, "fits": fits, "max_context": max_ctx,
                "max_tok_s_short_ctx": tok_s_short, "max_tok_s_4k_ctx": tok_s_4k,
                "est_tok_s_with_ram_offload": spill,
            })
    log(f"  free VRAM {free_b / 1e9:.2f} GB of {total_b / 1e9:.2f} GB  (usable after "
        f"{int(headroom * 100)}% headroom: {usable / 1e9:.2f} GB)")
    log(f"  {'model':16s} {'prec':5s} {'weights':>8s} {'KV/tok':>8s} {'max ctx':>9s} {'tok/s':>8s} {'offload':>8s}")
    for r in rows:
        log(f"  {r['model']:16s} {r['precision']:5s} {r['weights_gb']:6.2f}GB {r['kv_kb_per_token']:6.0f}KB "
            f"{r['max_context']:9,d} {fmt(r['max_tok_s_short_ctx'], 0):>8s} {fmt(r['est_tok_s_with_ram_offload'], 1):>8s}")
    return {"free_vram_gb": free_b / 1e9, "total_vram_gb": total_b / 1e9,
            "usable_vram_gb": usable / 1e9, "bandwidth_used_gbs": bw_gbs, "models": rows}


# ----------------------------------------------------------------------------
# Step 9 - output
# ----------------------------------------------------------------------------
def build_summary(rep: dict) -> dict:
    s = {}
    bw, cp, ln, ho = rep.get("bandwidth"), rep.get("compute"), rep.get("launch"), rep.get("host")
    if bw:
        s["bw_copy_gbs"] = bw["copy_gbs"]
        s["bw_read_gbs"] = bw["read_gbs"]
        s["bw_ceiling_gbs"] = bw["ceiling_at_load_clock_gbs"]
    if cp:
        for k in ("fp32_cuda_cores", "tf32_tensor", "fp16_tensor", "bf16_tensor"):
            s[f"{k}_tflops"] = cp[k]["tflops"]
    if bw and cp:
        s["ridge_flop_per_byte"] = {k: cp[k]["tflops"] * 1e12 / (bw["read_gbs"] * 1e9)
                                    for k in ("fp32_cuda_cores", "tf32_tensor", "fp16_tensor", "bf16_tensor")}
    if ln:
        s["launch_eager_wall_us"] = ln["eager_wall_us"]
        s["launch_graph_us"] = ln["graph_us"]
    su = rep.get("sustained")
    if su:
        s["fp16_sustained_tflops"] = su["matmul_fp16"]["sustained"]
        s["copy_sustained_gbs"] = su["copy"]["sustained"]
        s["peak_temp_c"] = su["matmul_fp16"]["peak_temp_c"]
        s["throttle_under_matmul"] = su["matmul_fp16"]["throttle_reasons"]
    if ho:
        s["h2d_pinned_gbs"] = ho["h2d_pinned_gbs"]
        s["vram_to_pcie_ratio"] = ho["vram_to_pcie_ratio"]
    return s


def strip_private(obj):
    """Drop keys starting with '_' (raw sensor samples) for the JSON."""
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def round_floats(obj, nd=3):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: round_floats(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, nd) for v in obj]
    return obj


def write_markdown(rep: dict, path: Path) -> None:
    d = rep["device"]
    L = [f"# GPU report: {d['name']}", "",
         f"Generated {rep['meta']['generated']} · driver {d['driver']} · torch {d['torch']} "
         f"(CUDA {d['torch_cuda']}) · {'WSL' if d['wsl'] else platform.system()}", ""]

    L += ["## Device", "", "| Property | Value |", "| --- | --- |"]
    for k in ("compute_capability", "sm_count", "l2_cache_mb", "vram_gb", "memory_bus_width_bits",
              "max_sm_clock_mhz", "max_mem_clock_mhz", "power_limit_w", "pcie_max_gen", "pcie_max_width"):
        L.append(f"| {k} | {d.get(k)} |")
    L.append("")

    bw = rep.get("bandwidth")
    if bw:
        L += ["## Memory bandwidth (1 GB buffers)", "",
              f"Memory clock under load: {bw['mem_clock_under_load_mhz']} MHz, "
              f"ceiling at that clock {fmt(bw['ceiling_at_load_clock_gbs'])} GB/s, spec {fmt(bw['spec_gbs'])} GB/s.", "",
              "| Test | GB/s | % of spec | % of clock ceiling |", "| --- | --- | --- | --- |"]
        for k, label in (("copy", "Copy (read + write)"), ("read", "Read only (sum)"), ("write", "Write only (fill)")):
            L.append(f"| {label} | {fmt(bw[k + '_gbs'])} | {fmt(bw[k + '_pct_spec'])} | {fmt(bw[k + '_pct_ceiling'])} |")
        L += ["", "Copy sweep:", "", "| MB | GB/s |", "| --- | --- |"]
        L += [f"| {r['mb']:.0f} | {r['gbs']} |" for r in bw["sweep"]]
        L.append("")

    cp = rep.get("compute")
    if cp:
        L += [f"## Compute ({cp['N']}x{cp['N']} matmul)", "",
              "| Run | TFLOPS | % of spec | SM MHz under load | % of spec at that clock | Intensity | Hardware | Kernel |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for k in ("fp32_cuda_cores", "tf32_tensor", "fp16_tensor", "bf16_tensor"):
            r = cp[k]
            L.append(f"| {k} | {fmt(r['tflops'])} | {fmt(r['pct_spec'])} | {fmt(r['sm_clock_under_load_mhz'])} | "
                     f"{fmt(r['pct_spec_at_load_clock'])} | {fmt(r['intensity_flop_per_byte'], 0)} | "
                     f"{r['hardware']} | `{r['kernel'] or ''}` |")
        L.append("")

    sm = rep.get("summary", {})
    if "ridge_flop_per_byte" in sm:
        L += ["## Ridge points (using read bandwidth)", "", "| Precision | FLOP/byte |", "| --- | --- |"]
        L += [f"| {k} | {v:.0f} |" for k, v in sm["ridge_flop_per_byte"].items()]
        L.append("")

    if rep.get("roofline_sweep"):
        L += ["## Roofline sweep (square FP16 matmul)", "",
              "| N | Intensity | Predicted TFLOPS | Measured TFLOPS | us/call | Bound |",
              "| --- | --- | --- | --- | --- | --- |"]
        L += [f"| {r['N']} | {r['intensity']:.0f} | {r['predicted_tflops']:.1f} | {r['tflops']:.1f} | "
              f"{r['us_per_call']:.1f} | {r['bound']} |" for r in rep["roofline_sweep"]]
        L.append("")

    if rep.get("decode_sweep"):
        L += ["## Decode shape: (B x 4096) @ (4096 x 16384) FP16", "",
              "| B | Intensity | Predicted TFLOPS | Measured TFLOPS | Effective GB/s | us/call |",
              "| --- | --- | --- | --- | --- | --- |"]
        L += [f"| {r['B']} | {r['intensity']:.1f} | {r['predicted_tflops']:.2f} | {r['tflops']:.2f} | "
              f"{r['effective_gbs']:.0f} | {r['us_per_call']:.1f} |" for r in rep["decode_sweep"]]
        L.append("")

    ln = rep.get("launch")
    if ln:
        L += ["## Launch cost (tiny in-place add, per op)", "", "| Path | us/op |", "| --- | --- |",
              f"| CPU-only dispatch | {fmt(ln['cpu_dispatch_us'], 2)} |",
              f"| Eager, GPU events | {fmt(ln['eager_events_us'], 2)} |",
              f"| Eager, wall clock | {fmt(ln['eager_wall_us'], 2)} |",
              f"| CUDA graph replay | {fmt(ln['graph_us'], 2)} |", ""]

    su = rep.get("sustained")
    if su:
        L += ["## Sustained run", "",
              "| Test | First 5 s | Sustained | Worst slice | Peak C | Avg W | SM MHz | Energy | Efficiency | Throttle |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for key, unit, wu in (("matmul_fp16", "TFLOPS", "GFLOP/J"), ("copy", "GB/s", "GB/J")):
            r = su[key]
            eff = r["work_per_joule"] / 1e9 if r["work_per_joule"] else None
            L.append(f"| {key} | {r['first_5s']:.1f} {unit} | {r['sustained']:.1f} {unit} | {r['worst_slice']:.1f} | "
                     f"{r['peak_temp_c']} | {fmt(r['avg_power_w'], 0)} | {r['sm_mhz_min']}-{r['sm_mhz_max']} | "
                     f"{fmt(r['joules'], 0)} J | {fmt(eff)} {wu} | {r['throttle_reasons']} |")
        L.append("")

    ho = rep.get("host")
    if ho:
        L += ["## Host <-> GPU (256 MB)", "", "| Direction | Memory | GB/s |", "| --- | --- | --- |",
              f"| RAM -> GPU | pageable | {fmt(ho['h2d_pageable_gbs'])} |",
              f"| RAM -> GPU | pinned | {fmt(ho['h2d_pinned_gbs'])} |",
              f"| GPU -> RAM | pageable | {fmt(ho['d2h_pageable_gbs'])} |",
              f"| GPU -> RAM | pinned | {fmt(ho['d2h_pinned_gbs'])} |", "",
              f"PCIe under load: gen {ho['pcie_gen_under_load']} x{ho['pcie_width_under_load']} "
              f"(theoretical {fmt(ho['pcie_theoretical_gbs'])} GB/s). "
              f"VRAM is {fmt(ho['vram_to_pcie_ratio'])}x faster than pinned RAM->GPU.", ""]

    ca = rep.get("capacity")
    if ca:
        L += [f"## Model capacity (free VRAM {ca['free_vram_gb']:.2f} GB, usable {ca['usable_vram_gb']:.2f} GB, "
              f"bandwidth {ca['bandwidth_used_gbs']:.0f} GB/s)", "",
              "| Model | Precision | Weights GB | KV KB/token | Max context | Max tok/s (short ctx) | "
              "Max tok/s (4k ctx) | Est. tok/s with RAM offload |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in ca["models"]:
            L.append(f"| {r['model']} | {r['precision']} | {r['weights_gb']:.2f} | {r['kv_kb_per_token']:.0f} | "
                     f"{r['max_context']:,} | {fmt(r['max_tok_s_short_ctx'], 0)} | {fmt(r['max_tok_s_4k_ctx'], 0)} | "
                     f"{fmt(r['est_tok_s_with_ram_offload'], 1)} |")
        L += ["", "Max tok/s is an upper bound: bandwidth / bytes read per token (batch 1, no launch overhead).", ""]

    path.write_text("\n".join(L))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="GPU characterization report")
    p.add_argument("--quick", action="store_true", help="shorter runs (15 s sustained, fewer reps)")
    p.add_argument("--skip-sustained", action="store_true", help="skip the long sustained runs")
    p.add_argument("--sustain-seconds", type=int, default=None, help="length of each sustained run")
    p.add_argument("--out-dir", default=".", help="where to write gpu_peaks.json and gpu_report.md")
    p.add_argument("--model", action="append", default=[],
                   help='extra model for capacity: "name:params_B:layers:kv_heads:head_dim"')
    return p.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available - check that torch is a +cuXXX build (see setup notes).")
    seconds = args.sustain_seconds or (15 if args.quick else 60)

    models = list(MODELS)
    for m in args.model:
        name, pb, layers, kv, hd = m.split(":")
        models.append((name, float(pb), int(layers), int(kv), int(hd)))

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    rep: dict = {"meta": {"generated": datetime.now().isoformat(timespec="seconds"),
                          "quick": args.quick, "sustain_seconds": None if args.skip_sustained else seconds}}
    t_all = time.perf_counter()
    try:
        section("Step 0 - device")
        rep["device"] = device_info(handle)
        spec_name, spec = find_spec(rep["device"]["name"])
        rep["spec"] = {"matched": spec_name, **(spec or {})}
        log(f"  spec sheet: {spec_name or 'no match - add your card to SPECS for % of spec'}")

        section("Step 2 - memory bandwidth")
        rep["bandwidth"] = measure_bandwidth(handle, rep["device"], spec, quick=args.quick)

        section("Step 3 - compute (8192 x 8192 matmul)")
        rep["compute"] = measure_compute(handle, spec)

        peak16 = rep["compute"]["fp16_tensor"]["tflops"]
        read_bw = rep["bandwidth"]["read_gbs"]

        section("Step 4 - roofline: square FP16 matmul sweep")
        rep["roofline_sweep"] = roofline_sweep(peak16, read_bw, quick=args.quick)

        section("Step 4 - roofline: decode shape (B x 4096) @ (4096 x 16384)")
        rep["decode_sweep"] = decode_sweep(peak16, read_bw, quick=args.quick)

        section("Step 5 - launch cost")
        rep["launch"] = measure_launch()

        if not args.skip_sustained:
            section(f"Step 6 - sustained run ({seconds} s each)")
            rep["sustained"] = run_sustained(handle, seconds, peak16, rep["bandwidth"]["copy_gbs"],
                                             cooldown=5 if args.quick else 10)

        section("Step 7 - host <-> GPU")
        rep["host"] = measure_host(handle, read_bw)

        section("Step 8 - model capacity")
        rep["capacity"] = estimate_capacity(read_bw, rep["host"]["h2d_pinned_gbs"], models)
    finally:
        pynvml.nvmlShutdown()

    rep["summary"] = build_summary(rep)
    rep["meta"]["runtime_s"] = round(time.perf_counter() - t_all, 1)

    section("Step 9 - writing results")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "gpu_peaks.json"
    md_path = out_dir / "gpu_report.md"
    json_path.write_text(json.dumps(round_floats(strip_private(rep)), indent=2))
    write_markdown(rep, md_path)

    log("  summary:")
    for k, v in rep["summary"].items():
        if isinstance(v, dict):
            v = ", ".join(f"{kk}={vv:.0f}" for kk, vv in v.items())
        elif isinstance(v, float):
            v = f"{v:.2f}"
        log(f"    {k:28s} {v}")
    log(f"\n  wrote {json_path} and {md_path}  ({rep['meta']['runtime_s']} s total)")


if __name__ == "__main__":
    main()