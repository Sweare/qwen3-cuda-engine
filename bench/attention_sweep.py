"""Decode attention vs context length: my kernel vs PyTorch SDPA, GPU time only.

    uv run python -m bench.attention_sweep               (from project/)
    -> results/attention_sweep.json

One decode step of attention at Qwen3-4B's head layout (32 query heads, 8 KV heads, head_dim
128), batch 1, for context lengths 128 .. 16K. Each op is recorded many times into one CUDA
graph and replayed, so the time is the kernel's, not the ~14 us eager launch around it.

COLD vs WARM L2 (a measurement trap). Replaying attention on the SAME cache keeps it in the
48 MB L2: SDPA then "reaches" 675 GB/s at 8K context, above DRAM's 470 GB/s. In a real decode
step the cache is cold: the layer's ~200 MB of weights and 35 other layers stream through L2
between two attention calls of one layer. So the "cold" numbers rotate through enough copies of
the cache (>= 4 x L2 in total) that every call reads from DRAM; "warm" reuses one copy and is
kept only to show the size of the trap.

Effective bandwidth = KV-cache bytes the step must read (2 * 8 * L * 128 * 2 B) / time: at long
context attention streams the cache like a GEMV streams weights, and the same 470 GB/s
ceiling applies.
"""
from __future__ import annotations

import torch

from bench.metrics import measured_bandwidth_gbs, save_result
from engine import cuda_ext, ops

NH, NKV, HD = 32, 8, 128
LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
CALLS = 50
ROTATE_BYTES = 4 * 48 * 2**20          # cold: copies of the KV cache totalling 4 x L2


def graph_time_us(fns, calls=CALLS, reps=5) -> float:
    """Median time per call of calls calls cycling through fns (one per buffer copy)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for fn in fns[:3]:
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(calls):
            fns[i % len(fns)]()
    g.replay()                                     # wake the GPU from its idle clocks
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1e3 / calls)
    return sorted(times)[len(times) // 2]


@torch.inference_mode()
def main():
    bw = measured_bandwidth_gbs()
    mine = cuda_ext.get("attention")
    rows = []
    for L in LENGTHS:
        kv_bytes = 2 * NKV * L * HD * 2
        copies = -(-ROTATE_BYTES // kv_bytes)
        q = torch.randn(1, 1, NH, HD, device="cuda", dtype=torch.bfloat16)
        kcs = [torch.randn(1, NKV, L, HD, device="cuda", dtype=torch.bfloat16) for _ in range(copies)]
        vcs = [torch.randn_like(k) for k in kcs]
        pos = L - 1
        r = {"L": L, "kv_mb": kv_bytes / 1e6, "copies": copies, "sol_us": kv_bytes / (bw * 1e3)}
        for name, fn in (("mine", lambda k, v: mine(q, k, v, pos)),
                         ("sdpa", lambda k, v: ops.attention_torch(q, k, v, pos))):
            cold = [lambda k=k, v=v: fn(k, v) for k, v in zip(kcs, vcs)]
            r[f"{name}_us"] = graph_time_us(cold, calls=max(CALLS, copies))
            r[f"{name}_warm_us"] = graph_time_us(cold[:1])
            r[f"{name}_gbs"] = kv_bytes / r[f"{name}_us"] / 1e3
            r[f"{name}_warm_gbs"] = kv_bytes / r[f"{name}_warm_us"] / 1e3
        rows.append(r)
        print(f"L={L:6d}  KV {r['kv_mb']:6.1f} MB  cold: mine {r['mine_us']:7.1f} us ({r['mine_gbs']:4.0f} GB/s)  "
              f"SDPA {r['sdpa_us']:7.1f} us ({r['sdpa_gbs']:4.0f} GB/s)  floor {r['sol_us']:6.1f} us   "
              f"warm: mine {r['mine_warm_gbs']:4.0f} SDPA {r['sdpa_warm_gbs']:4.0f} GB/s")
        del kcs, vcs
        torch.cuda.empty_cache()
    save_result("attention_sweep", {"engine": "mine", "heads": [NH, NKV, HD], "batch": 1,
                                    "bandwidth_gbs": bw, "rows": rows})


if __name__ == "__main__":
    main()
