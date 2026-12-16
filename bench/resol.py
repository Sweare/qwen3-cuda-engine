"""Re-derive every speed-of-light number in results/ from the current DRAM ceiling.

    uv run python -m bench.resol            (from project/; after bench/gpu_report.py)

Speed of light (SoL) is arithmetic on a measured ceiling: bytes a step must read / read
bandwidth. Each result file stores the SoL computed with the ceiling at measurement time, so a
bad ceiling measurement (one once came out 17% low under background load, giving vLLM an
impossible "109% of SoL") is baked into every file. This rescales the stored SoL fields to the
read bandwidth in results/gpu_peaks.json. Measured times are never touched; each changed file
records the old and new bandwidth under "sol_rederived".
"""
from __future__ import annotations

import json

from bench.metrics import RESULTS, measured_bandwidth_gbs


def rescale(d: dict, new: float) -> bool:
    if "speed_of_light" in d:                                   # bench_e2e / run_vllm records
        sol = d["speed_of_light"]
        old = sol["bandwidth_gbs"]
        f = new / old
        sol["bandwidth_gbs"] = new
        sol["decode_tok_s"] *= f
        sol["total_tok_s"] *= f
        for k in ("pct_sol_decode", "pct_sol_total"):
            if d.get(k) is not None:
                d[k] /= f
    elif "rows" in d and "bandwidth_gbs" in d:                  # attention_sweep, layer_sharing
        old = d["bandwidth_gbs"]
        f = new / old
        d["bandwidth_gbs"] = new
        for r in d["rows"]:
            for k in ("sol_us", "sol_distinct_ms", "sol_shared_dram_ms"):
                if k in r:
                    r[k] /= f
    else:
        return False
    if abs(f - 1) < 1e-4:
        return False
    first = d.get("sol_rederived", {}).get("from_gbs", old)    # keep the original measurement
    d["sol_rederived"] = {"from_gbs": first, "to_gbs": new}
    return True


def main():
    new = measured_bandwidth_gbs()
    changed = []
    for p in sorted(RESULTS.glob("*.json")):
        if p.name == "gpu_peaks.json":
            continue
        d = json.loads(p.read_text())
        if isinstance(d, dict) and rescale(d, new):
            p.write_text(json.dumps(d, indent=2))
            changed.append(p.name)
    print(f"read ceiling {new:.1f} GB/s: re-derived SoL in {len(changed)} files")
    for n in changed:
        print("  ", n)


if __name__ == "__main__":
    main()
