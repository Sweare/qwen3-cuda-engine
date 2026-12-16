"""Live progress of bench/reproduce.sh: checklist, elapsed time, ETA. Standard library only.

    watch -n 10 python3 bench/progress.py          (from project/, in a second terminal)

A step counts as done when its LAST result file is newer than the start of the run. Each
step has an estimate in minutes (measured on this machine); the ETA rescales the estimates of
the remaining steps by how fast the finished ones actually went.
"""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
SMALL = ["Qwen3-0.6B_", "Qwen3-1.7B_"]
LAST = "first_token_p4096"        # last scenario of every scenario list

# (label, result file that appears when the step is finished, estimated minutes)
STEPS = [("tests + GPU ceilings (bandwidth, TFLOPS)", "gpu_peaks.json", 5),
         ("L2 cliff sweep", "l2_sweep.json", 0.2),
         ("attention vs SDPA sweep", "attention_sweep.json", 0.2),
         ("kernel accuracy + model agreement", "accuracy.json", 2.5)]
for label, tag, est in [("4B PyTorch reference, eager", "ref", 6.5), ("4B PyTorch reference + graph", "ref+graph", 4),
                        ("4B norm + RoPE kernels", "rmsnorm+rope+fused", 4), ("4B all kernels, eager", "all-cuda+fused", 3.5),
                        ("4B int8, eager", "all-cuda+w8+fused", 3), ("4B int4, eager", "all-cuda+w4+fused", 3),
                        ("4B bf16 + graph", "all-cuda+fused+graph", 3), ("4B int8 + graph", "all-cuda+w8+fused+graph", 2.5),
                        ("4B int4 + graph", "all-cuda+w4+fused+graph", 2.5), ("4B int4 AWQ + graph", "all-cuda+w4awq+fused+graph", 3),
                        ("4B fusion ablation (unfused + graph)", "all-cuda+graph", 3)]:
    STEPS.append((label, f"mine_{tag}_{LAST}.json", est))
for m in SMALL:
    for label, tag, est in [("reference, eager", "ref", 2), ("reference + graph", "ref+graph", 1.5),
                            ("bf16 + graph", "all-cuda+fused+graph", 1.2), ("int8 + graph", "all-cuda+w8+fused+graph", 1.2),
                            ("int4 + graph", "all-cuda+w4+fused+graph", 1.2), ("int4 AWQ + graph", "all-cuda+w4awq+fused+graph", 1.5)]:
        STEPS.append((f"{m[:-1].split('-')[1]} {label}", f"mine_{m}{tag}_{LAST}.json", est))
STEPS += [("vLLM 4B bf16 (offline + server)", f"vllm_server_{LAST}.json", 15),
          ("vLLM 4B AWQ int4 (download + runs)", f"vllm_server_Qwen3-4B-AWQ_{LAST}.json", 18),
          ("vLLM 0.6B", f"vllm_server_Qwen3-0.6B_{LAST}.json", 7),
          ("vLLM 1.7B", f"vllm_server_Qwen3-1.7B_{LAST}.json", 8)]
for label, tag, est in [("reference", "ref", 2), ("bf16", "all-cuda+fused", 1.5), ("int8", "all-cuda+w8+fused", 1.5),
                        ("int4", "all-cuda+w4+fused", 1.5), ("int4 AWQ", "all-cuda+w4awq+fused", 1.5)]:
    STEPS.append((f"profile one 4B step: {label}", f"profile_{tag}_ctx128_pre512.json", est))
STEPS += [("layer-sharing experiment", "layer_sharing_all-cuda.json", 3),
          ("quality (skipped: results exist)", None, 0.1),
          ("REPORT.md + thesis figures", "figures/FIGURES.md", 1)]


def run_start() -> float | None:
    """Start time of the running reproduce.sh (None if it isn't running)."""
    try:
        pid = subprocess.run(["pgrep", "-f", "bench/reproduce.sh"], capture_output=True, text=True).stdout.split()
        if not pid:
            return None
        out = subprocess.run(["ps", "-o", "lstart=", "-p", pid[0]], capture_output=True, text=True).stdout.strip()
        return datetime.strptime(out, "%a %b %d %H:%M:%S %Y").timestamp()
    except (OSError, ValueError):
        return None


def fmt(sec: float) -> str:
    sec = int(max(sec, 0))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def main():
    start = run_start()
    if start is None and len(sys.argv) > 1:
        start = datetime.strptime(sys.argv[1], "%H:%M").replace(
            year=datetime.now().year, month=datetime.now().month, day=datetime.now().day).timestamp()
    if start is None:
        print("reproduce.sh is not running (pass its start time, e.g. `python3 bench/progress.py 19:39`).")
        return
    now = time.time()
    done_t = []                                   # finish time of each step, None if not done
    for i, (_, f, _) in enumerate(STEPS):
        if f is None:                             # no file of its own: done when the next step is
            done_t.append(None)
            continue
        p = RESULTS / f
        done_t.append(p.stat().st_mtime if p.exists() and p.stat().st_mtime > start else None)
    # steps without a file count as done once any later step is done
    for i, (_, f, _) in enumerate(STEPS):
        if f is None and any(t for t in done_t[i + 1:]):
            done_t[i] = min(t for t in done_t[i + 1:] if t)
    n_done = sum(t is not None for t in done_t)
    last = max([t for t in done_t if t] or [start])
    est_done = sum(e for (_, _, e), t in zip(STEPS, done_t) if t)
    speed = (last - start) / 60 / est_done if est_done > 1 else 1.0      # actual / estimated
    cur = next((i for i, t in enumerate(done_t) if t is None), None)
    remaining = 0.0
    print(f"full thesis run   started {datetime.fromtimestamp(start):%H:%M}   elapsed {fmt(now - start)}   "
          f"steps {n_done}/{len(STEPS)}\n")
    prev = start
    for i, ((label, _, est), t) in enumerate(zip(STEPS, done_t)):
        if t:
            print(f"  [x] {label:45s} {fmt(t - prev):>7s}")
            prev = t
        elif i == cur:
            left = max(est * speed * 60 - (now - prev), 30)
            remaining += left
            print(f"  [>] {label:45s} running {fmt(now - prev)}, ~{fmt(left)} left")
        else:
            remaining += est * speed * 60
            print(f"  [ ] {label:45s} ~{fmt(est * speed * 60)}")
    bar = int(40 * (now - start) / max(now - start + remaining, 1))
    print(f"\n  [{'#' * bar}{'.' * (40 - bar)}]  remaining ~{fmt(remaining)}   "
          f"ETA {datetime.fromtimestamp(now + remaining):%H:%M}   (estimates x{speed:.2f} from finished steps)")


if __name__ == "__main__":
    main()
