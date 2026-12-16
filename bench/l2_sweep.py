"""Read bandwidth vs working-set size: where does L2 stop helping?

    uv run python -m bench.l2_sweep

Reads the same bf16 buffer 50 times inside one CUDA graph (so launch cost is amortized), for
working sets from 1 MB to 1 GB. Below the 48 MB L2 the repeated reads can hit in L2; above it
every read goes to DRAM. The curve gives the two ceilings any weight-reuse idea must be judged
against, and the size where reuse stops paying. Result: results/l2_sweep.json
"""
from __future__ import annotations

import torch

from bench.metrics import save_result

SIZES_MB = [1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 96, 128, 256, 512, 1024]
REPS = 50


def read_gbs(mb: int) -> float:
    n = mb * 2**20 // 2
    x = torch.ones(n, dtype=torch.bfloat16, device="cuda")
    res = torch.empty((), dtype=x.dtype, device="cuda")
    # amax reads every element once and writes one number: a pure read stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            torch.amax(x, dim=0, out=res)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(REPS):
            torch.amax(x, dim=0, out=res)
    g.replay(); torch.cuda.synchronize()
    times = []
    for _ in range(10):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b) / REPS)
    ms = sorted(times)[len(times) // 2]
    return mb * 2**20 / (ms / 1e3) / 1e9


def main():
    rows = []
    for mb in SIZES_MB:
        gbs = read_gbs(mb)
        rows.append({"mb": mb, "gbs": gbs})
        print(f"{mb:5d} MB  {gbs:7.0f} GB/s")
        torch.cuda.empty_cache()
    save_result("l2_sweep", {"engine": "micro", "rows": rows})


if __name__ == "__main__":
    main()
