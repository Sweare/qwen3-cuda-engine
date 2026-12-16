import torch
import pynvml
import statistics
import threading
import time
def deviceInfo():
    print(torch.cuda.get_device_properties(0))
    pynvml.nvmlInit()
    handle=pynvml.nvmlDeviceGetHandleByIndex(0)
    print(pynvml.nvmlDeviceGetName(handle))
    print(f"Graphics clock domain.: {pynvml.nvmlDeviceGetMaxClockInfo(handle,pynvml.NVML_CLOCK_GRAPHICS)} Mhz\n")
    print(f"SM clock domain.: {pynvml.nvmlDeviceGetMaxClockInfo(handle,pynvml.NVML_CLOCK_SM)} Mhz\n")
    print(f"Memory clock domain.: {pynvml.nvmlDeviceGetMaxClockInfo(handle,pynvml.NVML_CLOCK_MEM)} Mhz\n")
    print(f"Video encoder/decoder clock domain.: {pynvml.nvmlDeviceGetMaxClockInfo(handle,pynvml.NVML_CLOCK_VIDEO)} Mhz\n")
    # print(f"Count of clock types.: {pynvml.nvmlDeviceGetMaxClockInfo(handle,pynvml.NVML_CLOCK_COUNT)} Mhz\n") Error
    # handle=pynvml.nvmlDeviceGetHandleByIndex(pynvml.getH)
    # print(pynvml.nvmlDeviceGetMaxClockInfo())

    print(f"Pwoer Management Limit: {pynvml.nvmlDeviceGetPowerManagementLimit(handle)} Milli Watt")

    print(f"maximum PCIe link generation possible: {pynvml.nvmlDeviceGetMaxPcieLinkGeneration(handle)} ")

    print(f"maximum PCIe link width possible: {pynvml.nvmlDeviceGetMaxPcieLinkWidth(handle)} ")
# ---------- NVML helpers ----------

def nvml_safe(fn, *args, default=None):
    """Call an NVML function; return `default` if this GPU/driver (or WSL) doesn't support it."""
    try:
        return fn(*args)
    except pynvml.NVMLError:
        return default


# Newer pynvml names these "ClocksEvent", older ones "ClocksThrottle" -> try both
_REASON_BITS = [
    ("gpu_idle",       "nvmlClocksEventReasonGpuIdle",              "nvmlClocksThrottleReasonGpuIdle"),
    ("sw_power_cap",   "nvmlClocksEventReasonSwPowerCap",           "nvmlClocksThrottleReasonSwPowerCap"),
    ("hw_slowdown",    "nvmlClocksEventReasonHwSlowdown",           "nvmlClocksThrottleReasonHwSlowdown"),
    ("sw_thermal",     "nvmlClocksEventReasonSwThermalSlowdown",    "nvmlClocksThrottleReasonSwThermalSlowdown"),
    ("hw_thermal",     "nvmlClocksEventReasonHwThermalSlowdown",    "nvmlClocksThrottleReasonHwThermalSlowdown"),
    ("hw_power_brake", "nvmlClocksEventReasonHwPowerBrakeSlowdown", "nvmlClocksThrottleReasonHwPowerBrakeSlowdown"),
]

def reason_names(mask):
    """Turn the throttle-reason bitmask into readable names."""
    if not mask:
        return []
    names = []
    for label, new_name, old_name in _REASON_BITS:
        bit = getattr(pynvml, new_name, None) or getattr(pynvml, old_name, None)
        if bit and mask & bit:
            names.append(label)
    return names


class NvmlSampler:
    """Background thread that reads GPU sensors every `interval` seconds.
    Use as: with NvmlSampler(handle) as s: ...   then read s.rows"""

    def __init__(self, handle, interval=0.2):
        self.handle = handle
        self.interval = interval
        self.rows = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._reasons_fn = (getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
                            or getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None))

    def _run(self):
        h = self.handle
        t0 = time.perf_counter()
        while not self._stop.is_set():
            power_mw = nvml_safe(pynvml.nvmlDeviceGetPowerUsage, h)
            self.rows.append({
                "t": time.perf_counter() - t0,
                "temp_c": nvml_safe(pynvml.nvmlDeviceGetTemperature, h, pynvml.NVML_TEMPERATURE_GPU),
                "power_w": power_mw / 1000 if power_mw is not None else None,
                "sm_mhz": nvml_safe(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_SM),
                "mem_mhz": nvml_safe(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_MEM),
                "fan_pct": nvml_safe(pynvml.nvmlDeviceGetFanSpeed, h),
                "reasons": nvml_safe(self._reasons_fn, h) if self._reasons_fn else None,
            })
            self._stop.wait(self.interval)  # sleeps, but wakes immediately on stop

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


# ---------- generic sustained run ----------

def sustained_run(handle, func, work_per_call, scale, seconds=60, slice_s=1.0, warmup_s=3.0):
    """Run `func` back-to-back for `seconds`, measuring throughput in ~1 s slices
    while NVML is sampled in the background.
    work_per_call: FLOPs (matmul) or bytes (copy) done by one call.
    scale: 1e12 -> TFLOPS, 1e9 -> GB/s."""

    # warmup
        # warmup for a fixed TIME, so clocks ramp up from idle no matter how fast func is
    w0 = time.perf_counter()
    while time.perf_counter() - w0 < warmup_s:
        func()
        torch.cuda.synchronize()

    # how many calls fit in one slice (so we never queue up seconds of work)
    t0 = time.perf_counter()
    for _ in range(10):
        func()
    torch.cuda.synchronize()
    per_call = (time.perf_counter() - t0) / 10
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
            torch.cuda.synchronize()
            dt = time.perf_counter() - s0
            total_calls += calls_per_slice
            slices.append({
                "t": time.perf_counter() - t_start,
                "rate": calls_per_slice * work_per_call / dt / scale,
            })
        elapsed = time.perf_counter() - t_start

    energy_after = nvml_safe(pynvml.nvmlDeviceGetTotalEnergyConsumption, handle)
    rows = sampler.rows

    # ignore samples taken while the GPU was idle (edges of the run) or after the loop ended
    idle_bit = (getattr(pynvml, "nvmlClocksEventReasonGpuIdle", None)
                or getattr(pynvml, "nvmlClocksThrottleReasonGpuIdle", 0))
    active = [r for r in rows
              if r["t"] <= elapsed and not (r["reasons"] and r["reasons"] & idle_bit)]

    def col(name):
        return [r[name] for r in active if r[name] is not None]

    powers, temps, sms, mems = col("power_w"), col("temp_c"), col("sm_mhz"), col("mem_mhz")
    avg_power = statistics.mean(powers) if powers else None

    # energy: prefer the hardware counter, fall back to avg power x time (e.g. on WSL)
    if energy_before is not None and energy_after is not None:
        joules = (energy_after - energy_before) / 1000
        energy_source = "nvml_energy_counter"
    elif avg_power is not None:
        joules = avg_power * elapsed
        energy_source = "avg_power_x_time"
    else:
        joules, energy_source = None, "unavailable"

    rates = [s["rate"] for s in slices]
    second_half = [s["rate"] for s in slices if s["t"] >= seconds / 2]
    total_work = total_calls * work_per_call

    reason_masks = [r["reasons"] for r in rows if r["reasons"] is not None]
    reasons_seen = sorted({n for m in reason_masks for n in reason_names(m)})

    return {
        "seconds": round(elapsed, 1),
        "burst": statistics.median(rates[:5]),
        "sustained": statistics.median(second_half),
        "min_slice": min(rates),
        "peak_temp_c": max(temps) if temps else None,
        "avg_power_w": avg_power,
        "max_power_w": max(powers) if powers else None,
        "min_sm_mhz": min(sms) if sms else None,
        "max_sm_mhz": max(sms) if sms else None,
        "min_mem_mhz": min(mems) if mems else None,
        "joules": joules,
        "energy_source": energy_source,
        "work_per_joule": total_work / joules if joules else None,
        "throttle_reasons_seen": reasons_seen if reason_masks else "unsupported",
        "slices": slices,
        "samples": rows,
    }


def print_summary(name, r, unit, work_unit):
    print(f"\n=== {name} ({r['seconds']} s) ===")
    print(f"burst:      {r['burst']:.1f} {unit}")
    print(f"sustained:  {r['sustained']:.1f} {unit}  ({(r['sustained'] / r['burst'] - 1) * 100:+.1f}% vs burst)")
    print(f"worst slice:{r['min_slice']:.1f} {unit}")
    print(f"peak temp:  {r['peak_temp_c']} °C")
    print(f"power:      avg {r['avg_power_w']:.0f} W, max {r['max_power_w']:.0f} W")
    print(f"SM clock:   {r['min_sm_mhz']}-{r['max_sm_mhz']} MHz,  mem clock min {r['min_mem_mhz']} MHz")
    if r["joules"]:
        print(f"energy:     {r['joules']:.0f} J ({r['energy_source']})")
        print(f"efficiency: {r['work_per_joule'] / 1e9:.1f} G{work_unit}/J")
    print(f"throttle reasons: {r['throttle_reasons_seen']}")


def timerHelper(func,n=100,warmup=10):
    timings=[]

    for _ in range(warmup):
        func()
    torch.cuda.synchronize()
    for _ in range(n):
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record()
        func()
        end.record()
        timings.append((start,end))
    torch.cuda.synchronize()
    results=[s.elapsed_time(e) for s,e in timings]
   
    return torch.tensor(results)


def task_1():
    a=torch.tensor(torch.randn((4096,4096)),dtype=torch.float16, device="cuda")
    b=torch.tensor(torch.randn((4096,4096)),dtype=torch.float16, device="cuda")
    func=lambda: a @ b
    timings=timerHelper(func,10000)
    median=statistics.median(timings)
    
    print(f"Timings median: {median}\n Timings max: {timings.max()}\n Timings min: {timings.min()}\nLast timing: {timings[-1]}")
    
    print(f"TFLOPS: {2*4096**3/ (median/1000)/ 1e12}")

def task_2():
    src=torch.empty((512,1024,1024),dtype=torch.float16, device="cuda")
    dst=torch.empty((512,1024,1024),dtype=torch.float16, device="cuda")
    func=lambda: dst.copy_(src)
    timings=timerHelper(func,1000)
    median=timings.median()
    bytes_moved=2*src.element_size()*src.numel()
    BW=bytes_moved/(median/1000)/1e9
    print(f"Bandwidth: {BW} GB/s")
    print(f"{BW / 504.2 * 100}%")

def task_3():
    N=8192 
    a=torch.randn((N,N),dtype=torch.float32, device="cuda")
    b=torch.randn((N,N),dtype=torch.float32, device="cuda")
    c=torch.randn((N,N),dtype=torch.float16, device="cuda")
    d=torch.randn((N,N),dtype=torch.bfloat16, device="cuda")
    flop=lambda x: (2*N**3)/(x.median()/1000)/1e12
    intensity=lambda x: 2*N/(3*x)
    torch.set_float32_matmul_precision("highest")
    A=flop(timerHelper(lambda: a@b,100,10))
    print(f"A Flops: {A}")
    print(f"A Arithmetric intensity: {intensity(4)}")
    torch.set_float32_matmul_precision("high")
    B=flop(timerHelper(lambda: a@b,100,10))
    print(f"B Flops: {B}")
    print(f"B Arithmetric intensity: {intensity(4)}")
    C=flop(timerHelper(lambda: c@c,100,10))
    print(f"C Flops: {C}")
    print(f"C Arithmetric intensity: {intensity(2)}")
    D=flop(timerHelper(lambda: d@d,100,10))
    print(f"D Flops: {D}")
    print(f"D Arithmetric intensity: {intensity(2)}")

def task_4():
    print()

def task_5():
    t=torch.zeros(1, dtype=torch.float32, device="cuda")
    def adder(x, n=10000):
        for _ in range(n):
            x.add_(1)

    timings=timerHelper(lambda: adder(t), 100, 10)
    print(f"{timings.median().item()/10}µs")
    g = torch.cuda.CUDAGraph()

    # 1. Warm up on a side stream before capturing (PyTorch docs recommend this)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        adder(t, 10)
    torch.cuda.current_stream().wait_stream(s)

    # 2. Capture: the 10,000 add_ launches are RECORDED, not executed
    with torch.cuda.graph(g):
        adder(t)

    # 3. Replay: one launch call sends all 10,000 kernels to the GPU
    graph_timings = timerHelper(lambda: g.replay(), 100, 10)
    print(f"eager: {timings.median().item() / 10000 * 1000:.2f} µs/op")
    print(f"graph: {graph_timings.median().item() / 10000 * 1000:.2f} µs/op")
def task_6(seconds=60):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    results = {}
    try:
        # compute-bound: FP16 matmul (run C)
        N = 8192
        a = torch.randn((N, N), dtype=torch.float16, device="cuda")
        b = torch.randn((N, N), dtype=torch.float16, device="cuda")
        c = torch.empty_like(a)
        results["matmul_fp16"] = sustained_run(
            handle, lambda: torch.matmul(a, b, out=c),
            work_per_call=2 * N**3, scale=1e12, seconds=seconds)
        print_summary("FP16 matmul", results["matmul_fp16"], "TFLOPS", "FLOP")
        del a, b, c
        torch.cuda.empty_cache()

        # cool down a bit so the second test doesn't start hot
        time.sleep(20)

        # memory-bound: 1 GB copy (Step 2)
        src = torch.empty(512 * 1024 * 1024, dtype=torch.float16, device="cuda")
        dst = torch.empty_like(src)
        results["copy"] = sustained_run(
            handle, lambda: dst.copy_(src),
            work_per_call=2 * src.numel() * src.element_size(), scale=1e9, seconds=seconds)
        print_summary("Copy", results["copy"], "GB/s", "B")
    finally:
        pynvml.nvmlShutdown()
    return results

def main():
    #task_1()
    #task_2()
    #task_3()
    #task_5()
    task_6()
if __name__ == "__main__":
    main()