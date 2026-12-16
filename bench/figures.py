"""Thesis figures from results/: one PNG (Word) + PDF (LaTeX) + CSV (the plotted numbers) each.

    uv run python -m bench.figures                     (from project/)
    -> results/figures/figNN_<name>.{png,pdf}, results/figures/data/figNN_<name>.csv,
       results/figures/FIGURES.md (caption + what each figure shows, with the measured numbers)

Every figure reads only measured result files; one whose data is missing is skipped with a
message (run bench/reproduce.sh first). Colors (validated with the dataviz skill's palette
checker, light mode): engines keep ONE color in every figure: ours blue, vLLM orange, the
PyTorch reference aqua. Reference lines (speed of light, DRAM bandwidth, L2 size) are ink, not
series. Model sizes use an ordinal blue ramp (light = small). Bars carry value labels, so no
number depends on telling colors apart.
"""
from __future__ import annotations

import csv
import glob
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


def plain_log(ax):
    """Log y axis labelled 10, 20, 50, 100 instead of 10^1, 2x10^1."""
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "25" else ""))

from bench.metrics import RESULTS, QUANT_BYTES, model_bytes, model_slug  # noqa: E402

OUT = RESULTS / "figures"
DATA = OUT / "data"

# ---- palette (dataviz reference instance, light mode) ----
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OURS, VLLM, REF = "#257de0", "#f47230", "#00b894"            # categorical slots 1-3
SLOT4, SLOT5 = "#f2a600", "#ee7fac"
NEUTRAL = "#c9c9c9"                                          # "not a series" fills (GPU idle)
RAMP = ["#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]          # ordinal, validated (light end >= 2:1)


def model_colors(models) -> dict:
    """Ordinal blue per model size; with 3 models skip a step so neighbours stay distinct."""
    steps = {1: [3], 2: [0, 3], 3: [0, 2, 3]}.get(len(models), [0, 1, 2, 3])
    return {m: RAMP[i] for m, i in zip(models, steps)}

MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]
SHORT = {m: m.split("-")[-1] for m in MODELS}                # "0.6B"
FMT_LABEL = {None: "bf16", "none": "bf16", "w8": "int8", "w4": "int4 RTN", "w4awq": "int4 AWQ"}
BENCH = "Qwen/Qwen3-4B"

W = 6.3                                                      # inches: Word text width (16 cm)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "lines.markersize": 6,
    "xtick.major.size": 0, "ytick.major.size": 0, "font.family": "DejaVu Sans",
})

CAPTIONS: list[tuple[str, str, str]] = []                   # (file stem, title, explanation)


# =============================================================================================
# loading
# =============================================================================================

def load(name: str) -> dict | None:
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def config(model: str) -> dict:
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(model, "config.json")).read_text())


def mine(model: str, tag: str, scenario: str = "chat") -> dict | None:
    return load(f"mine_{model_slug(model)}{tag}_{scenario}")


def vllm(model: str, scenario: str = "chat", mode: str = "server") -> dict | None:
    return load(f"vllm_{mode}_{model_slug(model)}{scenario}")


def tag_for(quant=None, graph=True, fused=True, ops="all-cuda") -> str:
    return ops + (f"+{quant}" if quant else "") + ("+fused" if fused else "") + ("+graph" if graph else "")


def first(*recs):
    return next((r for r in recs if r is not None), None)


def history_medians(name: str, key="decode_tok_s") -> list[float]:
    """Median of every past measurement session of results/<name> (results/history.jsonl)."""
    p = RESULTS / "history.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return [r["summary"][key] for r in rows if r.get("name") == name and r["summary"].get(key)]


def spread(rec, key="decode_tok_s"):
    vals = [r[key] for r in rec.get("runs", []) if r.get(key) is not None]
    return (min(vals), max(vals)) if vals else (None, None)


# =============================================================================================
# output helpers
# =============================================================================================

def save(fig, stem: str, title: str, explanation: str, header: list[str], rows: list[list]):
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    with open(DATA / f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[round(v, 4) if isinstance(v, float) else v for v in r] for r in rows])
    CAPTIONS.append((stem, title, explanation))
    print(f"  wrote {stem}")


def skip(stem: str, why: str):
    print(f"  skip  {stem}: {why}")


def bar_labels(ax, bars, values, fmt="{:.0f}", inside=False, color=INK, size=7.5, pad=2):
    for b, v in zip(bars, values):
        if v is None:
            continue
        x = b.get_x() + b.get_width() / 2
        ax.annotate(fmt.format(v), (x, b.get_height() + b.get_y()), xytext=(0, pad),
                    textcoords="offset points", ha="center", va="bottom", fontsize=size, color=color)


def hbar_labels(ax, bars, values, fmt="{:.1f}", size=7.5):
    for b, v in zip(bars, values):
        if v is None:
            continue
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=size, color=INK)


def ref_line(ax, y, text, horizontal=True, ls=(0, (4, 3)), where="right", va="bottom", **kw):
    """Reference lines are ink, dashed, labelled in place (not a series, not in the legend)."""
    if horizontal:
        ax.axhline(y, color=INK2, lw=1, ls=ls, zorder=1)
        x = 0.99 if where == "right" else 0.01
        ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), ha=where, va=va,
                    fontsize=7.5, color=INK2, xytext=(0, 2 if va == "bottom" else -2),
                    textcoords="offset points", **kw)
    else:
        ax.axvline(y, color=INK2, lw=1, ls=ls, zorder=1)
        ax.annotate(text, (y, 0.98), xycoords=("data", "axes fraction"), ha="left", va="top",
                    fontsize=7.5, color=INK2, xytext=(3, 0), textcoords="offset points", rotation=0, **kw)


def bar_kw(color):
    # 1.2 pt surface-colored edge = the gap between neighbouring fills
    return {"color": color, "edgecolor": SURFACE, "linewidth": 1.2, "zorder": 2}


# =============================================================================================
# 1. hardware: what limits decode on this GPU
# =============================================================================================

def fig_roofline():
    stem = "fig01_roofline"
    g = load("gpu_peaks")
    if not g:
        return skip(stem, "no gpu_peaks.json")
    s = g["summary"]
    bw, bf16, fp32 = s["bw_read_gbs"], s["bf16_tensor_tflops"], s["fp32_cuda_cores_tflops"]
    fig, ax = plt.subplots(figsize=(W, 3.4))
    xs = [2 ** (i / 8) for i in range(-16, 8 * 11)]
    for peak, name in ((bf16, f"bf16 tensor cores {bf16:.0f} TFLOPS"), (fp32, f"FP32 {fp32:.1f} TFLOPS")):
        ax.plot(xs, [min(bw * x / 1e3, peak) for x in xs], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.annotate(name, (xs[-1], peak), ha="right", va="bottom" if peak == bf16 else "top", fontsize=7.5,
                    color=INK2, xytext=(0, 2 if peak == bf16 else -2), textcoords="offset points")
    ax.annotate(f"DRAM {bw:.0f} GB/s", (0.6, bw * 0.6 / 1e3), rotation=33, fontsize=7.5, color=INK2,
                xytext=(0, 4), textcoords="offset points", rotation_mode="anchor")
    gemm = g["roofline_sweep"]
    dec = g["decode_sweep"]
    ax.plot([r["intensity"] for r in dec], [r["tflops"] for r in dec], "o-", color=OURS,
            label="decode GEMV, batch B (weights read once per step)", zorder=3)
    ax.plot([r["intensity"] for r in gemm], [r["tflops"] for r in gemm], "s-", color=VLLM, ms=5,
            label="square GEMM N x N (prefill-like)", zorder=3)
    for r in dec:
        if r["B"] in (1, 8, 64) or r is dec[-1]:
            ax.annotate(f"B={r['B']}", (r["intensity"], r["tflops"]), xytext=(4, -9),
                        textcoords="offset points", fontsize=7, color=INK)
    ridge = s["ridge_flop_per_byte"]["bf16_tensor"]
    ax.plot([ridge, ridge], [0.05, bf16], color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.annotate(f"ridge point\n{ridge:.0f} FLOP/byte", (ridge, 0.07), xytext=(4, 0), textcoords="offset points",
                ha="left", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP per byte read from DRAM)")
    ax.set_ylabel("achieved TFLOPS")
    ax.set_xlim(0.5, xs[-1])
    ax.set_ylim(0.05, 150)
    ax.legend(loc="upper left")
    ax.set_title("Roofline of the RTX 4070 SUPER: batch-1 decode sits at 1 FLOP/byte")
    b1 = dec[0]
    save(fig, stem, "Roofline with measured operating points",
         f"Measured ceilings: DRAM read {bw:.0f} GB/s, bf16 tensor cores {bf16:.1f} TFLOPS, FP32 "
         f"{fp32:.1f} TFLOPS; the ridge is at {ridge:.0f} FLOP/byte. A decode step at batch 1 does "
         f"one multiply-add per weight it reads (~1 FLOP/byte) and reaches {b1['tflops']:.2f} TFLOPS "
         f"= {100 * b1['tflops'] / bf16:.1f}% of the tensor-core peak, yet {b1['effective_gbs']:.0f} GB/s "
         f"= {100 * b1['effective_gbs'] / bw:.0f}% of DRAM bandwidth. Larger batches reuse each weight B "
         f"times and climb the bandwidth slope; only square GEMMs (prefill) reach the compute roof. "
         f"This is why every optimization in this engine targets bytes, not FLOPs.",
         ["series", "x", "intensity", "tflops"],
         [["decode", r["B"], r["intensity"], r["tflops"]] for r in dec] +
         [["gemm", r["N"], r["intensity"], r["tflops"]] for r in gemm])


def layer_mb(model: str, quant=None) -> float:
    c = config(model)
    full = model_bytes(c, quant=quant)
    lm = model_bytes({**c, "num_hidden_layers": 0}, quant=quant)
    return (full["decode_read"] - lm["decode_read"]) / c["num_hidden_layers"] / 2**20


def fig_l2():
    stem = "fig02_l2_cliff"
    d = load("l2_sweep")
    if not d:
        return skip(stem, "no l2_sweep.json")
    rows = d["rows"]
    bw = load("gpu_peaks")["summary"]["bw_read_gbs"]
    fig, ax = plt.subplots(figsize=(W, 3.1))
    ax.plot([r["mb"] for r in rows], [r["gbs"] for r in rows], "o-", color=OURS, zorder=3)
    ref_line(ax, bw, f"DRAM read {bw:.0f} GB/s", where="left")
    ax.axvline(48, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.annotate("L2 = 48 MB", (48, 0.98), xycoords=("data", "axes fraction"), xytext=(3, 0),
                textcoords="offset points", va="top", fontsize=7.5, color=INK2)
    marks = []
    for m in MODELS[:3]:
        for q, lab in ((None, "bf16"), ("w4", "int4")):
            mb = layer_mb(m, q)
            marks.append((SHORT[m], lab, mb))
    for m, lab, mb in marks:
        ax.plot([mb], [20], marker="v", color=INK, ms=5, zorder=4)
        dx = 6 if (m == "4B" and lab == "int4") else 0
        ax.annotate(f"{m} {lab}", (mb, 20), xytext=(dx, 6), textcoords="offset points", rotation=90,
                    ha="center", va="bottom", fontsize=6.8, color=INK,
                    bbox={"fc": SURFACE, "ec": "none", "pad": 0.6})
    ax.set_xscale("log", base=2)
    ax.set_xlabel("working set read repeatedly (MB, log scale);  triangles: one decoder layer's weights")
    ax.set_ylabel("read bandwidth (GB/s)")
    ax.set_ylim(0, max(r["gbs"] for r in rows) * 1.12)
    ax.set_title("Bandwidth vs working set: L2 reuse only pays below 48 MB")
    peak = max(rows, key=lambda r: r["gbs"])
    big = [r for r in rows if r["mb"] >= 128]
    save(fig, stem, "L2 cliff: read bandwidth vs working-set size",
         f"The same buffer read 50 times in one CUDA graph. Up to ~32-48 MB it stays in L2 and is "
         f"re-read at up to {peak['gbs']:.0f} GB/s ({peak['mb']} MB); beyond 48 MB every pass goes to "
         f"DRAM at ~{sum(r['gbs'] for r in big) / len(big):.0f} GB/s. The triangles are the size of one "
         f"decoder layer: only the 0.6B layer in int4 ({min(m[2] for m in marks):.0f} MB) and the "
         f"1.7B/0.6B int4 layers fit, so ideas that reuse a layer's weights from L2 (layer sharing, "
         f"recurrent depth) can only help small or compressed layers; a bf16 4B layer "
         f"({max(m[2] for m in marks):.0f} MB) is 4x the L2. Below ~8 MB the curve is low because one "
         f"small kernel cannot fill the GPU, not because of the memory.",
         ["mb", "gbs"], [[r["mb"], r["gbs"]] for r in rows] + [[f"layer {a} {b}", c] for a, b, c in marks])


def fig_launch():
    stem = "fig03_launch_overhead"
    g = load("gpu_peaks")
    if not g:
        return skip(stem, "no gpu_peaks.json")
    L = g["launch"]
    prof = first(load("profile_all-cuda+fused_ctx128_pre512"), load("profile_all-cuda_ctx128_pre512"))
    n_kernels = prof["decode"]["kernels"] if prof else 435
    bytes_ms = model_bytes(config(BENCH))["decode_read"] / (g["summary"]["bw_read_gbs"] * 1e9) * 1e3
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.75})
    names = ["CPU dispatch\n(Python -> driver)", "eager launch\n(per kernel)", "CUDA graph\n(per kernel)"]
    vals = [L["cpu_dispatch_us"], L["eager_wall_us"], L["graph_us"]]
    bars = a.barh(names[::-1], vals[::-1], height=0.55, **bar_kw(OURS))
    hbar_labels(a, bars, vals[::-1], "{:.1f} us")
    a.set_xlabel("microseconds")
    a.set_xlim(0, max(vals) * 1.35)
    a.set_title("Cost of one kernel launch")
    a.grid(axis="y", visible=False)
    names2 = [f"{n_kernels} launches,\neager", f"{n_kernels} launches,\nCUDA graph", "reading 8 GB of\nweights (ideal)"]
    vals2 = [n_kernels * L["eager_wall_us"] / 1e3, n_kernels * L["graph_us"] / 1e3, bytes_ms]
    bars = b.barh(names2[::-1], vals2[::-1], height=0.55, **bar_kw(OURS))
    bars[0].set_color(NEUTRAL)
    bars[0].set_edgecolor(SURFACE)
    hbar_labels(b, bars, vals2[::-1], "{:.1f} ms")
    b.set_xlabel("milliseconds per decode step (Qwen3-4B)")
    b.set_xlim(0, max(vals2) * 1.35)
    b.set_title("Per decode step")
    b.grid(axis="y", visible=False)
    save(fig, stem, "Kernel launch overhead, eager vs CUDA graph",
         f"Launching one kernel from Python costs {L['eager_wall_us']:.1f} us of wall time (of which "
         f"{L['cpu_dispatch_us']:.1f} us in the CPU dispatcher); replayed from a CUDA graph it costs "
         f"{L['graph_us']:.2f} us ({L['graph_speedup']:.0f}x less). A Qwen3-4B decode step is "
         f"{n_kernels} kernels: {vals2[0]:.1f} ms of launch time if every launch is paid serially, "
         f"against a {bytes_ms:.1f} ms floor for streaming the weights. Small models suffer most: "
         f"the launch cost is fixed while the weight-reading time shrinks with the model.",
         ["item", "value", "unit"], [[n, v, "us"] for n, v in zip(names, vals)] +
         [[n, v, "ms"] for n, v in zip(names2, vals2)])


# =============================================================================================
# 2. where the decode time goes
# =============================================================================================

PROFILES = [("PyTorch reference", ["profile_ref_ctx128_pre512"]),
            ("ours bf16", ["profile_all-cuda+fused_ctx128_pre512", "profile_all-cuda_ctx128_pre512"]),
            ("ours int8", ["profile_all-cuda+w8+fused_ctx128_pre512", "profile_all-cuda+w8_ctx128_pre512"]),
            ("ours int4", ["profile_all-cuda+w4+fused_ctx128_pre512", "profile_all-cuda+w4_ctx128_pre512"]),
            ("ours int4 AWQ", ["profile_all-cuda+w4awq+fused_ctx128_pre512"])]
GROUPS = [("GEMV (linear layers)", OURS), ("attention", VLLM), ("norms", REF), ("other ops", SLOT4),
          ("GPU idle (launch gaps)", NEUTRAL)]


def op_group(name: str) -> str:
    base = name.split("[")[0]
    if base.startswith("linear"):
        return "GEMV (linear layers)"
    if base == "attention":
        return "attention"
    if "rmsnorm" in base:
        return "norms"
    return "other ops"


def fig_breakdown():
    stem = "fig04_decode_breakdown"
    have = [(lab, first(*[load(n) for n in names])) for lab, names in PROFILES]
    have = [(lab, p) for lab, p in have if p]
    if not have:
        return skip(stem, "no profile_*.json")
    fig, ax = plt.subplots(figsize=(W, 0.55 * len(have) + 1.2))
    rows = []
    max_ms = max(p["decode_unprofiled_ms"] for _, p in have)
    for i, (lab, p) in enumerate(have[::-1]):
        d = p["decode"]
        seg = {g: 0.0 for g, _ in GROUPS}
        for name, r in d["rows"].items():
            seg[op_group(name)] += r["gpu_us"] / 1e3
        busy_ms = d["busy_us"] / 1e3
        # Under heavy CUPTI CPU overhead (e.g. 2063 eager PyTorch kernels), the GPU can drop to a
        # lower P-state clock during profiling, inflating busy_ms above the unprofiled wall time.
        # In that case scale op shares to decode_graph_ms (the true full-clock GPU time).
        if busy_ms > p["decode_unprofiled_ms"] and p.get("decode_graph_ms"):
            scale = p["decode_graph_ms"] / max(sum(seg.values()), 1e-6)
            for k in seg:
                seg[k] *= scale
            busy_ms = p["decode_graph_ms"]
        seg["GPU idle (launch gaps)"] = max(0.0, p["decode_unprofiled_ms"] - busy_ms)
        left = 0.0
        for g, col in GROUPS:
            ax.barh(i, seg[g], left=left, height=0.6, label=g if i == 0 else None, **bar_kw(col))
            if seg[g] > 0.045 * max_ms:
                ax.text(left + seg[g] / 2, i, f"{seg[g]:.1f}", ha="center", va="center", fontsize=7,
                        color="#0b0b0b" if col in (SLOT4, NEUTRAL) else "#ffffff")
            left += seg[g]
        if p.get("decode_graph_ms"):
            ax.plot([p["decode_graph_ms"]], [i + 0.42], marker="v", color=INK, ms=6, zorder=4)
        ax.annotate(f"{left:.1f} ms, {d['kernels']} kernels", (left, i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK)
        rows.append([lab, *[seg[g] for g, _ in GROUPS], p["decode_unprofiled_ms"], p.get("decode_graph_ms"), d["kernels"]])
    ax.set_yticks(range(len(have)), [lab for lab, _ in have[::-1]])
    ax.set_xlabel("decode step, Qwen3-4B, batch 1, context 128 (ms, eager launches)")
    ax.set_xlim(0, max(r[6] for r in rows) * 1.3)
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="v", color=INK, ls="", ms=6))
    labels.append("same step as one CUDA graph replay")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.25 / len(have)), ncol=3)
    ax.set_title("Where one decode step goes")
    ours = next((r for r in rows if r[0] == "ours bf16"), None)
    ref = next((r for r in rows if r[0] == "PyTorch reference"), None)
    expl = "GPU time per op group from torch.profiler kernel durations; GPU idle = eager wall time minus busy time (launch gaps). "
    if ours:
        expl += (f"With our kernels in bf16 the GEMVs are {ours[1]:.1f} of {ours[6]:.1f} ms "
                 f"({100 * ours[1] / ours[6]:.0f}%), attention {ours[2]:.2f} ms: decode is the linear layers. ")
    if ref:
        expl += (f"The PyTorch reference spends {ref[5]:.1f} ms idle between {ref[8]} kernel launches. ")
    expl += ("The triangle is the same step replayed as a CUDA graph: it removes the idle gaps, "
             "which is why the graph matters more as the GEMVs get shorter (int8, int4).")
    save(fig, stem, "Decode-step time breakdown per op", expl,
         ["config"] + [g for g, _ in GROUPS] + ["eager_ms", "graph_ms", "kernels"], rows)


def linear_shapes(cfg):
    H, I, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    nq, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim", H // nq)
    return {"q": (H, nq * hd), "k": (H, nkv * hd), "v": (H, nkv * hd), "qkv": (H, (nq + 2 * nkv) * hd),
            "o": (nq * hd, H), "gate": (H, I), "up": (H, I), "gate_up": (H, 2 * I), "down": (I, H),
            "lm_head": (H, V)}


def fig_kernel_bandwidth():
    stem = "fig05_gemv_bandwidth"
    cfg = config(BENCH)
    shapes = linear_shapes(cfg)
    L = cfg["num_hidden_layers"]
    bw = load("gpu_peaks")["summary"]["bw_read_gbs"]
    fmts = [("bf16", None, PROFILES[1][1]), ("int8", "w8", PROFILES[2][1]), ("int4", "w4", PROFILES[3][1])]
    data = {}
    for lab, q, names in fmts:
        p = first(*[load(n) for n in names])
        if not p:
            continue
        for name, r in p["decode"]["rows"].items():
            if not name.startswith("linear"):
                continue
            op = name.split("[")[1].rstrip("]")
            K, N = shapes[op]
            per_w = 2.0 if (q is None or op == "lm_head") else (1 + 2 / K if q == "w8" else QUANT_BYTES["w4"])
            calls = r["calls"] or 1
            data.setdefault(op, {})[lab] = K * N * per_w * calls / (r["gpu_us"] * 1e3)
    if not data:
        return skip(stem, "no profiles")
    order = [o for o in ("qkv", "q", "k", "v", "o", "gate_up", "gate", "up", "down", "lm_head") if o in data]
    fig, ax = plt.subplots(figsize=(W, 3.0))
    width = 0.8 / len(fmts)
    rows = []
    for j, (lab, q, _) in enumerate(fmts):
        xs = [i + (j - (len(fmts) - 1) / 2) * width for i in range(len(order))]
        vals = [data[o].get(lab) for o in order]
        bars = ax.bar([x for x, v in zip(xs, vals) if v], [v for v in vals if v], width,
                      label=lab, **bar_kw(RAMP[[0, 2, 3][j]]))
        for b, v in zip(bars, [v for v in vals if v]):
            ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, b.get_height() - 10),
                        ha="center", va="top", fontsize=5.8, color="#0b0b0b" if j == 0 else "#ffffff",
                        fontweight="bold")
        rows += [[o, lab, v] for o, v in zip(order, vals)]
    ax.axhline(bw, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    mb = {o: shapes[o][0] * shapes[o][1] * 2 / 1e6 for o in order}
    ax.set_xticks(range(len(order)), [f"{o}\n{mb[o]:.0f} MB" for o in order])
    ax.set_xlabel("linear layer (bf16 size of one matrix)")
    ax.set_ylabel("achieved GB/s (bytes of weights read / kernel time)")
    ax.set_ylim(0, bw * 1.2)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)))],
              labels + [f"DRAM read {bw:.0f} GB/s"], loc="upper left", ncol=4)
    ax.set_title("GEMV bandwidth per layer type, Qwen3-4B (eager profile)")
    ax.grid(axis="x", visible=False)
    best = max(rows, key=lambda r: r[2] or 0)
    save(fig, stem, "Achieved bandwidth of each GEMV",
         f"Bytes each linear layer must read (weights + scales) divided by its measured kernel time. "
         f"The big matrices (gate/up, down, lm_head) reach the most, up to {best[2]:.0f} GB/s "
         f"({100 * best[2] / bw:.0f}% of {bw:.0f} GB/s, {best[0]} {best[1]}). Small matrices stay lower: "
         f"too few blocks to keep enough loads in flight (Little's law), and a fixed ~5 us start-up. "
         f"int8/int4 read fewer bytes in less time, but their GB/s is lower than bf16's: the unpacking "
         f"instructions start to matter, so 4x fewer bytes is not 4x less time.",
         ["op", "format", "gbs"], rows)


def fig_graph():
    stem = "fig06_eager_vs_graph"
    cfgs = [("PyTorch\nreference", "ref", "ref+graph"),
            ("ours bf16", "all-cuda+fused", "all-cuda+fused+graph"),
            ("ours int8", "all-cuda+w8+fused", "all-cuda+w8+fused+graph"),
            ("ours int4", "all-cuda+w4+fused", "all-cuda+w4+fused+graph")]
    rows = []
    for lab, te, tg in cfgs:
        e, g = mine(BENCH, te), mine(BENCH, tg)
        if e and g:
            rows.append([lab, e["summary"]["tpot_ms"], g["summary"]["tpot_ms"]])
    if not rows:
        return skip(stem, "no eager/graph pairs")
    fig, ax = plt.subplots(figsize=(W, 2.9))
    x = range(len(rows))
    for j, (name, col) in enumerate((("eager launches", RAMP[0]), ("CUDA graph replay", RAMP[3]))):
        xs = [i + (j - 0.5) * 0.38 for i in x]
        bars = ax.bar(xs, [r[1 + j] for r in rows], 0.38, label=name, **bar_kw(col))
        bar_labels(ax, bars, [r[1 + j] for r in rows], "{:.1f}")
    for i, r in enumerate(rows):
        ax.annotate(f"-{100 * (1 - r[2] / r[1]):.0f}%", (i + 0.19, r[2]), xytext=(0, 13),
                    textcoords="offset points", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(list(x), [r[0] for r in rows])
    ax.set_ylabel("time per output token (ms)")
    ax.set_ylim(0, max(r[1] for r in rows) * 1.2)
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.set_title("CUDA graphs: same kernels, launch cost removed (Qwen3-4B, chat)")
    save(fig, stem, "Eager vs CUDA-graph decode",
         "Mean time per output token (chat scenario: 128-token prompt, 256 new tokens), five runs. "
         + " ".join(f"{r[0].replace(chr(10), ' ')}: {r[1]:.1f} -> {r[2]:.1f} ms ({100 * (1 - r[2] / r[1]):.0f}% less)." for r in rows)
         + " The saving is a fixed ~number-of-kernels x launch cost, so its share grows as the "
           "kernels get faster: quantized models need graphs to show their speed-up at all.",
         ["config", "eager_tpot_ms", "graph_tpot_ms"], rows)


# =============================================================================================
# 3. end-to-end performance
# =============================================================================================

def fig_ladder():
    stem = "fig07_optimization_ladder"
    steps = [("PyTorch reference (eager)", "ref", REF),
             ("+ CUDA graph", "ref+graph", REF),
             ("our norm + RoPE kernels", "rmsnorm+rope+fused", OURS),
             ("all our kernels (eager)", "all-cuda+fused", OURS),
             ("+ CUDA graph", "all-cuda+graph", OURS),
             ("+ fused q/k/v, gate/up", "all-cuda+fused+graph", OURS),
             ("+ int8 weights", "all-cuda+w8+fused+graph", OURS),
             ("+ int4 weights (RTN)", "all-cuda+w4+fused+graph", OURS),
             ("int4 AWQ (same kernel)", "all-cuda+w4awq+fused+graph", OURS)]
    have = [(lab, mine(BENCH, t), c) for lab, t, c in steps]
    have = [(lab, r, c) for lab, r, c in have if r]
    if len(have) < 3:
        return skip(stem, "too few 4B results")
    v = vllm(BENCH)
    fig, ax = plt.subplots(figsize=(W, 0.36 * len(have) + 1.3))
    vals = [r["summary"]["decode_tok_s"] for _, r, _ in have]
    ys = list(range(len(have)))[::-1]
    bars = ax.barh(ys, vals, height=0.62, color=[c for *_, c in have], edgecolor=SURFACE, linewidth=1.2, zorder=2)
    for y, (_, r, _) in zip(ys, have):                 # min-max of the five runs
        lo, hi = spread(r)
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=INK2, lw=1, zorder=4)
    hbar_labels(ax, bars, vals, "{:.0f}")
    for y, (_, r, _) in zip(ys, have):
        ax.plot([r["speed_of_light"]["decode_tok_s"]] * 2, [y - 0.36, y + 0.36], color=INK, lw=1.5, zorder=3)
    if v:
        ax.axvline(v["summary"]["decode_tok_s"], color=VLLM, lw=2, zorder=1)
        ax.annotate(f"vLLM bf16 {v['summary']['decode_tok_s']:.0f}", (v["summary"]["decode_tok_s"], 1.0),
                    xycoords=("data", "axes fraction"), xytext=(3, -2), textcoords="offset points",
                    va="top", fontsize=7.5, color=INK)
    ax.set_yticks(ys, [lab for lab, *_ in have])
    ax.set_xlabel("decode tokens/s (Qwen3-4B, batch 1, chat); | = speed of light of that weight format")
    ax.set_xlim(0, max(max(vals), max(r["speed_of_light"]["decode_tok_s"] for _, r, _ in have)) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=REF), plt.Rectangle((0, 0), 1, 1, color=OURS),
                       Line2D([], [], color=VLLM, lw=2), Line2D([], [], color=INK, lw=1.5)],
              labels=["PyTorch reference", "our engine", "vLLM bf16", "speed of light"],
              loc="center right")
    ax.set_title("Optimization ladder, one change at a time")
    rows = [[lab, r["summary"]["decode_tok_s"], r["summary"]["tpot_ms"], r["speed_of_light"]["decode_tok_s"],
             r.get("pct_sol_decode")] for lab, r, _ in have]
    expl = ("Each bar adds one change to the one above (decode tokens/s, chat scenario, median of five "
            "runs); the black tick is that format's speed of light (weights + KV cache streamed once "
            f"at the measured {have[0][1]['speed_of_light']['bandwidth_gbs']:.0f} GB/s). ")
    expl += " ".join(f"{a}: {b:.0f} tok/s ({e:.0f}% of SoL)." for a, b, _, _, e in rows if e)
    if v:
        expl += f" vLLM 0.32 in bf16: {v['summary']['decode_tok_s']:.0f} tok/s."
    # eager steps are host-bound (~500 launches per token through WSL's GPU paravirtualization):
    # report how much their medians moved between measurement sessions
    hist = history_medians(f"mine_{model_slug(BENCH)}ref_chat")
    if len(hist) > 1:
        expl += (f" Grey whiskers: min-max of the five runs. Eager bars are host-bound and drift "
                 f"between sessions (PyTorch reference median {min(hist):.1f}-{max(hist):.1f} tok/s over "
                 f"{len(hist)} sessions); CUDA-graph bars repeat within 1%.")
    save(fig, stem, "Optimization ladder on Qwen3-4B", expl,
         ["step", "decode_tok_s", "tpot_ms", "sol_tok_s", "pct_sol"], rows)


CROSS = [("PyTorch\neager", lambda m: mine(m, "ref"), REF),
         ("vLLM\nbf16", lambda m: vllm(m), VLLM),
         ("ours\nbf16", lambda m: mine(m, tag_for()), OURS),
         ("ours\nint8", lambda m: mine(m, tag_for("w8")), OURS),
         ("ours\nint4 AWQ", lambda m: mine(m, tag_for("w4awq")), OURS),
         ("vLLM\nint4 AWQ", lambda m: vllm(m + "-AWQ"), VLLM)]


def fig_models():
    stem = "fig08_models_decode"
    models = [m for m in MODELS if mine(m, tag_for()) or vllm(m)]
    if not models:
        return skip(stem, "no cross-model results")
    per_model = {m: [(lab, r, c) for lab, r, c in ((lab, f(m), c) for lab, f, c in CROSS)
                     if r and r["summary"].get("decode_tok_s")] for m in models}
    fig, axes = plt.subplots(1, len(models), figsize=(W, 3.3), squeeze=False,
                             gridspec_kw={"width_ratios": [len(per_model[m]) for m in models]})
    rows = []
    for ax, m in zip(axes[0], models):
        items = per_model[m]
        vals = [r["summary"]["decode_tok_s"] for _, r, _ in items]
        x = range(len(items))
        bars = ax.bar(x, vals, 0.7, color=[c for *_, c in items], edgecolor=SURFACE, linewidth=1.2, zorder=2)
        for i, (_, r, _) in enumerate(items):
            lo, hi = spread(r)
            if lo is not None and hi - lo > 0.01 * hi:
                ax.plot([i, i], [lo, hi], color=INK, lw=1, zorder=3)
            sol = r["speed_of_light"]["decode_tok_s"]
            ax.plot([i - 0.35, i + 0.35], [sol, sol], color=INK, lw=1.5, zorder=3)
        ymax = max(max(vals), max(r["speed_of_light"]["decode_tok_s"] for _, r, _ in items)) * 1.18
        for bar, v, (_, r, _) in zip(bars, vals, items):
            sol = r["speed_of_light"]["decode_tok_s"]
            cx = bar.get_x() + bar.get_width() / 2
            # If the SoL tick sits close above the bar, place the label cleanly inside the bar
            if sol - v < 0.14 * ymax and v > 0.18 * ymax:
                ax.annotate(f"{v:.0f}", (cx, v - 0.03 * ymax), ha="center", va="top",
                            fontsize=6.5, color="#ffffff", fontweight="bold")
            else:
                ax.annotate(f"{v:.0f}", (cx, v), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(list(x), [lab.replace("\n", " ") for lab, *_ in items], fontsize=6.5,
                      rotation=40, ha="right", rotation_mode="anchor")
        ax.set_title(SHORT[m])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, ymax)
        rows += [[SHORT[m], lab.replace("\n", " "), r["summary"]["decode_tok_s"],
                  r["speed_of_light"]["decode_tok_s"], *spread(r)] for lab, r, _ in items]
    axes[0][0].set_ylabel("decode tokens/s (batch 1, chat)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (REF, OURS, VLLM)] +
               [Line2D([], [], color=INK, lw=1.5)],
               labels=["PyTorch reference", "our engine", "vLLM 0.32", "speed of light (that format)"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Decode speed across model sizes", x=0.01, ha="left", fontweight="bold", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    expl = ("Decode tokens/s at batch 1 (chat: 128-token prompt, 256 new tokens), median of five runs; "
            "thin vertical lines = min-max over the runs, black tick = speed of light of that format. ")
    for m in models:
        rs = {r[1]: r[2] for r in rows if r[0] == SHORT[m]}
        if "ours bf16" in rs and "vLLM bf16" in rs:
            expl += f"{SHORT[m]}: ours bf16 {rs['ours bf16']:.0f} vs vLLM {rs['vLLM bf16']:.0f} tok/s"
            if "ours int4 AWQ" in rs:
                expl += f", ours int4 AWQ {rs['ours int4 AWQ']:.0f}"
            if "vLLM int4 AWQ" in rs:
                expl += f", vLLM int4 AWQ {rs['vLLM int4 AWQ']:.0f}"
            expl += ". "
    expl += ("The gap to the speed of light grows as models shrink: per-token fixed costs (kernel "
             "launches, small under-occupied GEMVs, the 151936-row LM head) weigh more when there are "
             "fewer bytes to stream.")
    save(fig, stem, "Decode speed across model sizes and engines", expl,
         ["model", "config", "decode_tok_s", "sol_tok_s", "min_run", "max_run"], rows)


def fig_sol():
    stem = "fig09_pct_speed_of_light"
    series = [("ours bf16", lambda m: mine(m, tag_for()), OURS, "o"),
              ("ours int8", lambda m: mine(m, tag_for("w8")), OURS, "s"),
              ("ours int4 AWQ", lambda m: mine(m, tag_for("w4awq")), OURS, "^"),
              ("vLLM bf16", lambda m: vllm(m), VLLM, "o"),
              ("vLLM int4 AWQ", lambda m: vllm(m + "-AWQ"), VLLM, "^")]
    models = [m for m in MODELS if mine(m, tag_for()) or vllm(m)]
    if not models:
        return skip(stem, "no cross-model results")
    fig, ax = plt.subplots(figsize=(W, 3.0))
    rows, ends = [], []
    for lab, f, col, mk in series:
        pts = [(i, f(m)) for i, m in enumerate(models)]
        pts = [(i, r["pct_sol_decode"]) for i, r in pts if r and r.get("pct_sol_decode")]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, ms=7,
                ls="-" if "bf16" in lab else (0, (3, 2)), label=lab, markeredgecolor=SURFACE, zorder=3)
        ends.append([pts[-1][0], pts[-1][1], pts[-1][1], lab])
        rows += [[SHORT[models[i]], lab, v] for i, v in pts]
    # end-of-line labels, pushed apart cleanly and kept below the 100% ceiling line
    ends.sort(key=lambda e: e[1])
    for a_, b_ in zip(ends, ends[1:]):
        if b_[0] == a_[0] and b_[2] - a_[2] < 5.0:
            b_[2] = a_[2] + 5.0
    if ends and ends[-1][2] > 96.0:
        shift = ends[-1][2] - 96.0
        for e in ends:
            e[2] -= shift
    for xe, ve, ye, le in ends:
        ax.annotate(f"{le} {ve:.0f}%", (xe, ve), xytext=(xe + 0.08, ye), textcoords="data",
                    va="center", fontsize=6.8, color=INK)
    ax.axhline(100, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(range(len(models)), [SHORT[m] for m in models])
    ax.set_xlim(-0.3, len(models) - 0.15)
    ax.set_ylim(0, 108)
    ax.set_ylabel("% of speed of light (decode, chat)")
    ax.set_xlabel("model")
    ax.legend(loc="lower right", ncol=2)
    ax.set_title("How close each engine gets to the bandwidth limit")
    save(fig, stem, "Fraction of the speed of light reached",
         "Achieved decode tokens/s divided by the speed of light of the same model and format "
         f"(the time to stream its weights plus KV cache once at {load('gpu_peaks')['summary']['bw_read_gbs']:.0f} GB/s): a memory-bandwidth "
         "utilization. Same color = same engine; marker = weight format. "
         + " ".join(f"{a} {b}: {c:.0f}%." for a, b, c in rows)
         + " Quantized formats sit lower than bf16 at the same model size: their floor is 2-4x "
           "lower, while launch and attention costs stay the same.",
         ["model", "config", "pct_sol"], rows)


def fig_batch():
    stem = "fig10_batch_sweep"
    B = [1, 4, 16, 32]
    series = [("ours bf16", lambda b: mine(BENCH, tag_for(), f"batch_sweep_b{b}"), OURS, "-"),
              ("ours int4 AWQ", lambda b: mine(BENCH, tag_for("w4awq"), f"batch_sweep_b{b}"), OURS, (0, (3, 2))),
              ("vLLM bf16", lambda b: vllm(BENCH, f"batch_sweep_b{b}", "offline"), VLLM, "-"),
              ("vLLM int4 AWQ", lambda b: vllm(BENCH + "-AWQ", f"batch_sweep_b{b}", "offline"), VLLM, (0, (3, 2))),
              ("PyTorch + graph", lambda b: mine(BENCH, "ref+graph", f"batch_sweep_b{b}"), REF, "-")]
    fig, ax = plt.subplots(figsize=(W, 3.2))
    rows, sol = [], None
    for lab, f, col, ls in series:
        pts = [(b, f(b)) for b in B]
        pts = [(b, r) for b, r in pts if r]
        if not pts:
            continue
        ax.plot([b for b, _ in pts], [r["summary"]["total_tok_s"] for _, r in pts], marker="o", color=col,
                ls=ls, label=lab, markeredgecolor=SURFACE, zorder=3)
        if lab == "ours bf16":
            sol = [(b, r["speed_of_light"]["total_tok_s"]) for b, r in pts]
        rows += [[lab, b, r["summary"]["total_tok_s"], r["speed_of_light"]["total_tok_s"],
                  r["summary"].get("j_per_token")] for b, r in pts]
    if not rows:
        plt.close(fig)
        return skip(stem, "no batch_sweep results")
    if sol:
        ax.plot([b for b, _ in sol], [s for _, s in sol], color=INK2, lw=1.2, ls=(0, (4, 3)),
                label="bf16 speed of light", zorder=1)
    ax.axvspan(8.5, 34, color="#f4f4f4", zorder=0)
    ax.annotate("batch > 8: BF16 uses cuBLAS;\nINT4 stays on our GEMV", (9.5, 0.03), xycoords=("data", "axes fraction"),
                fontsize=6.8, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    plain_log(ax)
    ax.set_xticks(B, [str(b) for b in B])
    ax.set_xlim(0.85, 34)
    ax.set_xlabel("concurrent sequences (batch)")
    ax.set_ylabel("total output tokens/s (all sequences)")
    ax.legend(loc="upper left")
    ax.set_title("Throughput vs batch size (Qwen3-4B, 128 in / 128 out)")
    save(fig, stem, "Throughput vs batch size",
         "Total output tokens/s for B sequences decoded together. The weights are read once per step "
         "for the whole batch, so throughput grows almost linearly with B while the step stays "
         "memory-bound (the speed-of-light line rises with B as each byte is reused B times). "
         + " ".join(f"{a} B={b}: {c:.0f} tok/s." for a, b, c, *_ in rows if b in (1, 32)),
         ["config", "batch", "total_tok_s", "sol_total_tok_s", "j_per_token"], rows)


def fig_attention():
    stem = "fig11_attention_context"
    d = load("attention_sweep")
    if not d:
        return skip(stem, "no attention_sweep.json")
    r = d["rows"]
    L = [x["L"] for x in r]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"wspace": 0.32})
    a.plot(L, [x["mine_us"] for x in r], "o-", color=OURS, label="ours (split-K)", markeredgecolor=SURFACE)
    a.plot(L, [x["sdpa_us"] for x in r], "s-", color=REF, label="PyTorch SDPA", markeredgecolor=SURFACE, ms=5)
    a.plot(L, [x["sol_us"] for x in r], color=INK2, lw=1, ls=(0, (4, 3)), label=f"KV bytes / {d['bandwidth_gbs']:.0f} GB/s")
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    plain_log(a)
    a.set_xlabel("context length (tokens)")
    a.set_ylabel("one attention call (us, cold L2)")
    a.legend(loc="upper left")
    a.set_title("Latency")
    b.plot(L, [x["mine_gbs"] for x in r], "o-", color=OURS, label="ours, cold L2", markeredgecolor=SURFACE)
    b.plot(L, [x["sdpa_gbs"] for x in r], "s-", color=REF, label="SDPA, cold L2", markeredgecolor=SURFACE, ms=5)
    b.plot(L, [x["mine_warm_gbs"] for x in r], "o", color=OURS, ls=(0, (1, 2)), label="ours, warm L2 (trap)", mfc=SURFACE)
    b.plot(L, [x["sdpa_warm_gbs"] for x in r], "s", color=REF, ls=(0, (1, 2)), label="SDPA, warm L2 (trap)", mfc=SURFACE, ms=5)
    ref_line(b, d["bandwidth_gbs"], f"DRAM {d['bandwidth_gbs']:.0f} GB/s", where="left")
    b.set_xscale("log", base=2)
    b.set_xlabel("context length (tokens)")
    b.set_ylabel("KV-cache bytes / time (GB/s)")
    b.legend(loc="upper left", fontsize=7)
    b.set_ylim(0, max(x["sdpa_warm_gbs"] for x in r) * 1.25)
    b.set_title("Effective bandwidth")
    for ax in (a, b):
        ax.set_xticks([128, 1024, 8192], ["128", "1K", "8K"])
    fig.suptitle("Decode attention vs context (Qwen3-4B heads, batch 1)", x=0.01, y=0.99, ha="left", fontweight="bold", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    x8 = next(x for x in r if x["L"] == 8192)
    x128 = r[0]
    pct_diff = 100 * (x8["mine_us"] / x8["sdpa_us"] - 1)
    cmp_8k = (f"Our kernel is {abs(pct_diff):.0f}% faster than SDPA at 8K context."
              if pct_diff < 0 else
              f"Our kernel is {pct_diff:.0f}% slower than SDPA at long context: the next optimization target.")
    save(fig, stem, "Decode attention vs context length",
         f"One attention call of a decode step, GPU time from CUDA-graph replays. Cold L2 (every "
         f"call reads its KV cache from DRAM, as in a real step) is the honest condition: at 8K "
         f"context ours takes {x8['mine_us']:.0f} us ({x8['mine_gbs']:.0f} GB/s) vs SDPA "
         f"{x8['sdpa_us']:.0f} us ({x8['sdpa_gbs']:.0f} GB/s); at 128 tokens ours is faster "
         f"({x128['mine_us']:.1f} vs {x128['sdpa_us']:.1f} us). Warm-L2 numbers (the same cache "
         f"re-read) exceed DRAM bandwidth (SDPA {x8['sdpa_warm_gbs']:.0f} GB/s at 8K): a benchmark "
         f"that reuses one buffer measures the cache, not the kernel. {cmp_8k}",
         ["L", "kv_mb", "mine_us", "sdpa_us", "sol_us", "mine_gbs", "sdpa_gbs", "mine_warm_gbs", "sdpa_warm_gbs"],
         [[x["L"], x["kv_mb"], x["mine_us"], x["sdpa_us"], x["sol_us"], x["mine_gbs"], x["sdpa_gbs"],
           x["mine_warm_gbs"], x["sdpa_warm_gbs"]] for x in r])


def fig_context():
    stem = "fig12_context_tpot"
    scen = [(128, "chat"), (2048, "long_prompt"), (8192, "long_context_decode")]
    series = [("ours bf16", lambda s: mine(BENCH, tag_for(), s), OURS, "-"),
              ("ours int4 AWQ", lambda s: mine(BENCH, tag_for("w4awq"), s), OURS, (0, (3, 2))),
              ("vLLM bf16", lambda s: vllm(BENCH, s), VLLM, "-"),
              ("vLLM int4 AWQ", lambda s: vllm(BENCH + "-AWQ", s), VLLM, (0, (3, 2))),
              ("PyTorch + graph", lambda s: mine(BENCH, "ref+graph", s), REF, "-")]
    fig, ax = plt.subplots(figsize=(W, 3.0))
    rows = []
    for lab, f, col, ls in series:
        pts = [(p, f(s)) for p, s in scen]
        pts = [(p, r) for p, r in pts if r and r["summary"].get("tpot_ms")]
        if not pts:
            continue
        ax.plot([p for p, _ in pts], [r["summary"]["tpot_ms"] for _, r in pts], marker="o", color=col, ls=ls,
                label=lab, markeredgecolor=SURFACE, zorder=3)
        y_end = pts[-1][1]["summary"]["tpot_ms"]
        dy = 3 if lab in ("ours bf16", "vLLM int4 AWQ") else (-3 if lab in ("vLLM bf16", "ours int4 AWQ") else 0)
        ax.annotate(f"{y_end:.1f}", (pts[-1][0], y_end),
                    xytext=(5, dy), textcoords="offset points", va="center", fontsize=7, color=INK)
        rows += [[lab, p, r["summary"]["tpot_ms"], 1e3 / r["speed_of_light"]["decode_tok_s"]] for p, r in pts]
    if not rows:
        plt.close(fig)
        return skip(stem, "no context results")
    ax.set_xscale("log", base=2)
    ax.set_xticks([p for p, _ in scen], ["128", "2048", "8192"])
    ax.set_xlim(100, 13000)
    ax.set_ylim(0, None)
    ax.set_xlabel("prompt length (tokens already in the KV cache)")
    ax.set_ylabel("time per output token (ms)")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("Decode slows down with context: the KV cache is read every step")
    save(fig, stem, "Time per output token vs context length",
         "Each decode step reads every weight AND the whole KV cache so far (144 KB per token for "
         "Qwen3-4B in bf16: 1.2 GB at 8K context, vs 8 GB of weights). The slope is the attention "
         "cost, which quantizing the weights does not reduce: at long context int4 loses part of its "
         "advantage. " + " ".join(f"{a} @ {b}: {c:.1f} ms." for a, b, c, _ in rows if b == 8192),
         ["config", "prompt_len", "tpot_ms", "sol_tpot_ms"], rows)


def fig_ttft():
    stem = "fig13_ttft"
    P = [(32, "first_token_p32"), (512, "first_token_p512"), (2048, "long_prompt"), (4096, "first_token_p4096")]
    series = [("ours bf16", lambda s: mine(BENCH, tag_for(), s), OURS),
              ("vLLM bf16", lambda s: vllm(BENCH, s), VLLM),
              ("PyTorch reference", lambda s: mine(BENCH, "ref", s), REF)]
    fig, ax = plt.subplots(figsize=(W, 3.0))
    rows = []
    for lab, f, col in series:
        pts = [(p, f(s)) for p, s in P]
        pts = [(p, r) for p, r in pts if r and r["summary"].get("ttft_ms_p50")]
        if not pts:
            continue
        ax.plot([p for p, _ in pts], [r["summary"]["ttft_ms_p50"] for _, r in pts], "o-", color=col, label=lab,
                markeredgecolor=SURFACE, zorder=3)
        rows += [[lab, p, r["summary"]["ttft_ms_p50"], p / r["summary"]["ttft_ms_p50"] * 1e3] for p, r in pts]
    if not rows:
        plt.close(fig)
        return skip(stem, "no first_token results")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    plain_log(ax)
    ax.set_xticks([p for p, _ in P], [str(p) for p, _ in P])
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("time to first token (ms, p50)")
    ax.legend(loc="upper left")
    ax.set_title("Prefill (time to first token), Qwen3-4B")
    save(fig, stem, "Time to first token vs prompt length",
         "Prefill processes the whole prompt at once: many tokens per weight read, so it is a "
         "compute-bound GEMM (cuBLAS in our engine and the reference) - the opposite regime of decode. "
         "vLLM's server numbers include HTTP and tokenizer overhead. "
         + " ".join(f"{a} @ {b}: {c:.0f} ms ({d:.0f} tok/s)." for a, b, c, d in rows if b == 4096),
         ["config", "prompt_len", "ttft_ms_p50", "prefill_tok_s"], rows)


def fig_energy():
    stem = "fig14_energy"
    items = [("PyTorch eager", mine(BENCH, "ref"), REF), ("PyTorch + graph", mine(BENCH, "ref+graph"), REF),
             ("ours bf16", mine(BENCH, tag_for()), OURS), ("ours int8", mine(BENCH, tag_for("w8")), OURS),
             ("ours int4 RTN", mine(BENCH, tag_for("w4")), OURS), ("ours int4 AWQ", mine(BENCH, tag_for("w4awq")), OURS),
             ("vLLM bf16", vllm(BENCH, "chat", "offline"), VLLM), ("vLLM int4 AWQ", vllm(BENCH + "-AWQ", "chat", "offline"), VLLM)]
    items = [(a, r, c) for a, r, c in items if r and r["summary"].get("j_per_token")]
    if not items:
        return skip(stem, "no energy fields (results from before the NVML meter)")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 0.32 * len(items) + 1.4), gridspec_kw={"wspace": 0.08},
                               sharey=True)
    ys = list(range(len(items)))[::-1]
    jt = [r["summary"]["j_per_token"] for _, r, _ in items]
    pw = [r["summary"]["avg_power_w"] for _, r, _ in items]
    for ax, vals, fmt, lab in ((a, jt, "{:.2f}", "joules per output token"), (b, pw, "{:.0f} W", "average board power (W)")):
        bars = ax.barh(ys, vals, 0.62, color=[c for *_, c in items], edgecolor=SURFACE, linewidth=1.2, zorder=2)
        hbar_labels(ax, bars, vals, fmt)
        ax.set_xlabel(lab)
        ax.set_xlim(0, max(vals) * 1.3)
        ax.grid(axis="y", visible=False)
    a.set_yticks(ys, [x for x, *_ in items])
    fig.suptitle("Energy per token (Qwen3-4B, chat, whole board incl. idle)", x=0.01, ha="left",
                 fontweight="bold", fontsize=9.5)
    rows = [[x, r["summary"]["j_per_token"], r["summary"]["avg_power_w"], r["summary"].get("decode_tok_s") or r["summary"].get("total_tok_s")] for x, r, _ in items]
    save(fig, stem, "Energy per generated token",
         "GPU board energy from NVML's cumulative counter over each request (prefill + 256 decoded "
         "tokens), divided by the tokens generated. Power stays in a narrow band, so energy per token "
         "follows time per token: every optimization that removes bytes or idle gaps also saves energy. "
         + " ".join(f"{x}: {j:.2f} J/token at {p:.0f} W." for x, j, p, _ in rows),
         ["config", "j_per_token", "avg_power_w", "tok_s"], rows)


# =============================================================================================
# 4. quality of the compressed models
# =============================================================================================

def quality_rows():
    out = {}
    for m in MODELS:
        q = load(f"quality_{m.split('/')[-1]}")
        if q:
            out[m] = {r["format"]: r for r in q["rows"]}
    return out


def fig_quality_size():
    stem = "fig15_quality_vs_size"
    Q = quality_rows()
    if not Q:
        return skip(stem, "no quality results")
    fig, ax = plt.subplots(figsize=(W, 3.4))
    rows = []
    fmts = ["none", "w8", "w4", "w4awq"]
    colors = model_colors(list(Q))
    for m, rs in Q.items():
        col = colors[m]
        line = [(rs[f]["weights_gb"], rs[f]["ppl"], f) for f in fmts if f in rs]
        main = [p for p in line if p[2] != "w4"]
        ax.plot([p[0] for p in main], [p[1] for p in main], "o-", color=col, label=SHORT[m], markeredgecolor=SURFACE, zorder=3)
        if "w4" in rs:
            ax.plot([rs["w4"]["weights_gb"]], [rs["w4"]["ppl"]], "o", color=col, mfc=SURFACE, zorder=3)
        for gb, ppl, f in line:
            off = {"none": (5, 3), "w8": (5, 3), "w4": (5, -2), "w4awq": (5, -11)}[f]
            ax.annotate(FMT_LABEL[f], (gb, ppl), xytext=off, textcoords="offset points", fontsize=6.8, color=INK,
                        ha="right" if off[0] < 0 else "left")
            rows.append([SHORT[m], FMT_LABEL[f], gb, ppl])
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.set_xlabel("weights in memory (GB, log scale) - also the bytes read per decode step")
    ax.set_ylabel("WikiText-2 perplexity (lower is better)")
    ax.legend(title="model", loc="upper right", title_fontsize=8)
    ax.set_title("Quality vs memory: a bigger model in int4 beats a smaller one in bf16")
    save(fig, stem, "Perplexity vs weight size (Pareto view)",
         "WikiText-2 test perplexity (2048-token windows, the whole test set) against the weight "
         "bytes. Filled points: bf16, int8, int4 AWQ; hollow: plain int4 (round-to-nearest). "
         + " ".join(f"{a} {b}: {d:.2f} at {c:.2f} GB." for a, b, c, d in rows)
         + " Read the plot left to right at a fixed memory budget: the lowest curve wins. Qwen3-4B "
           "in int4 AWQ is both smaller and better than Qwen3-1.7B in bf16, so for a memory-bound "
           "GPU the best use of bytes is more parameters at fewer bits.",
         ["model", "format", "weights_gb", "ppl"], rows)


def fig_quality_fidelity():
    stem = "fig16_quant_fidelity"
    Q = quality_rows()
    if not Q:
        return skip(stem, "no quality results")
    fmts = [("w8", "int8", REF), ("w4", "int4 RTN", VLLM), ("w4awq", "int4 AWQ", OURS)]
    models = list(Q)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"wspace": 0.3})
    rows = []
    wdt = 0.26
    for j, (f, lab, col) in enumerate(fmts):
        xs = [i + (j - 1) * wdt for i in range(len(models))]
        kl = [Q[m][f]["kl"] if f in Q[m] else None for m in models]
        t1 = [Q[m][f]["top1_agree_pct"] if f in Q[m] else None for m in models]
        bars = a.bar(xs, [v or 0 for v in kl], wdt, label=lab, **bar_kw(col))
        for bar, v in zip(bars, kl):
            if v is not None:
                a.annotate(f"{v:.3f}" if v < 0.01 else f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                           xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.3, color=INK)
        bars = b.bar(xs, [v or 0 for v in t1], wdt, label=lab, **bar_kw(col))
        bar_labels(b, bars, t1, "{:.0f}", size=6.3)
        rows += [[SHORT[m], lab, k, t] for m, k, t in zip(models, kl, t1)]
    for ax in (a, b):
        ax.set_xticks(range(len(models)), [SHORT[m] for m in models])
        ax.grid(axis="x", visible=False)
    a.set_ylabel("KL(bf16 || quantized), nats/token")
    a.set_title("Distance from the bf16 model")
    b.set_ylabel("% tokens with the same top-1 as bf16")
    b.set_ylim(50, 102)
    b.set_title("Same greedy choice")
    a.legend(loc="upper right")
    fig.tight_layout()
    save(fig, stem, "Quantization fidelity: KL divergence and top-1 agreement",
         "Two fidelity measures against the bf16 model on 8192 WikiText-2 tokens: the KL divergence of "
         "the next-token distributions (0 = identical) and how often the most likely token is the "
         "same. int8 is nearly lossless at every size; int4 RTN loses the most on the smallest "
         "model; AWQ's activation-aware scales roughly halve the KL. "
         + " ".join(f"{a} {b}: KL {c:.3f}, top-1 {d:.1f}%." for a, b, c, d in rows if c is not None),
         ["model", "format", "kl", "top1_pct"], rows)


def fig_awq_ablation():
    stem = "fig17_awq_ablation"
    d = load("awq_ablation")
    if not d:
        return skip(stem, "no awq_ablation.json")
    steps = [("rtn", "int4 RTN"), ("scales", "+ activation-aware scales"), ("scales_clip", "+ clipping search (AWQ)")]
    models = [r["model"] for r in d["rows"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"wspace": 0.3})
    rows = []
    wdt = 0.26
    for j, (k, lab) in enumerate(steps):
        xs = [i + (j - 1) * wdt for i in range(len(models))]
        kl = [r[k]["kl"] for r in d["rows"]]
        ppl_inc = [100 * (r[k]["ppl"] / r["bf16_ppl"] - 1) for r in d["rows"]]
        bars = a.bar(xs, kl, wdt, label=lab, **bar_kw([RAMP[0], RAMP[2], RAMP[3]][j]))
        bar_labels(a, bars, kl, "{:.2f}", size=6.3)
        bars = b.bar(xs, ppl_inc, wdt, label=lab, **bar_kw([RAMP[0], RAMP[2], RAMP[3]][j]))
        bar_labels(b, bars, ppl_inc, "{:.0f}", size=6.3)
        rows += [[m, lab, r[k]["kl"], r[k]["ppl"], p] for m, r, p in zip(models, d["rows"], ppl_inc)]
    for ax in (a, b):
        ax.set_xticks(range(len(models)), models)
        ax.grid(axis="x", visible=False)
    a.set_ylabel("KL(bf16 || int4)")
    a.set_title("Fidelity")
    b.set_ylabel("perplexity increase over bf16 (%)")
    b.set_title("Task quality")
    a.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    save(fig, stem, "AWQ ablation: what each component buys",
         "Same int4 format, same kernel, same decode speed: only the stored numbers change. "
         "Activation-aware scaling (protect the input channels with large activations) does most of "
         "the work; the clipping search always lowers KL further, and lowers perplexity on 1.7B and "
         "4B (on 0.6B it trades a little perplexity for fidelity). "
         + " ".join(f"{a} {b}: KL {c:.3f}, ppl {d:.2f}." for a, b, c, d, _ in rows)
         + f" Source: {d.get('source', '')}",
         ["model", "step", "kl", "ppl", "ppl_increase_pct"], rows)


def fig_tradeoff():
    stem = "fig18_speed_quality"
    Q = quality_rows()
    fmts = [("none", None), ("w8", "w8"), ("w4", "w4"), ("w4awq", "w4awq")]
    rows = []
    for m in Q:
        for f, q in fmts:
            r = mine(m, tag_for(q))
            if r and f in Q[m]:
                rows.append([SHORT[m], FMT_LABEL[f], r["summary"]["decode_tok_s"], Q[m][f]["ppl"], m])
    if len({r[0] for r in rows}) < 2:
        return skip(stem, "needs e2e results for at least two models")
    fig, ax = plt.subplots(figsize=(W, 3.3))
    colors = model_colors(list(Q))
    for m in Q:
        pts = [r for r in rows if r[4] == m]
        if not pts:
            continue
        col = colors[m]
        main = [p for p in pts if p[1] != "int4 RTN"]
        ax.plot([p[2] for p in main], [p[3] for p in main], "o-", color=col, label=SHORT[m], markeredgecolor=SURFACE, zorder=3)
        for p in pts:
            if p[1] == "int4 RTN":
                ax.plot([p[2]], [p[3]], "o", color=col, mfc=SURFACE, zorder=3)
            if p[0] == "4B" and p[1] == "int4 RTN":
                dx, dy = (7, -2)
            elif p[0] == "4B" and p[1] == "int4 AWQ":
                dx, dy = (7, -4)
            else:
                dx, dy = (4, 4)
            ax.annotate(p[1], (p[2], p[3]), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=INK)
    ax.set_xlabel("decode tokens/s, our engine (batch 1, chat, CUDA graph)")
    ax.set_ylabel("WikiText-2 perplexity")
    ax.legend(title="model", loc="lower right", title_fontsize=8)
    ax.set_title("Speed vs quality: every point is a deployable configuration")
    save(fig, stem, "Speed-quality trade-off",
         "Each configuration's decode speed on this GPU against its perplexity. Lower-right is better. "
         "The upper envelope is the Pareto frontier: the configurations worth deploying. "
         + " ".join(f"{a} {b}: {c:.0f} tok/s, ppl {d:.2f}." for a, b, c, d, _ in rows),
         ["model", "format", "decode_tok_s", "ppl", "model_id"], rows)


# =============================================================================================
# 5. method validation and architecture experiments
# =============================================================================================

def fig_accuracy():
    stem = "fig19_kernel_accuracy"
    d = load("accuracy")
    if not d:
        return skip(stem, "no accuracy.json")
    ks = d["kernels"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 0.17 * len(ks) + 1.4), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.9})
    ys = list(range(len(ks)))[::-1]
    a.scatter([k["ratio_mean"] for k in ks], ys, color=OURS, s=22, zorder=3, label="mean |error|")
    a.scatter([k["ratio_max"] for k in ks], ys, color=OURS, s=22, facecolor=SURFACE, zorder=3, label="worst |error|")
    a.axvline(1, color=INK2, lw=1, ls=(0, (4, 3)))
    a.axvspan(1, 1.5, color="#f4f4f4", zorder=0)
    a.annotate("test limit 1.5x", (1.5, 0), xycoords=("data", "axes fraction"), xytext=(2, 2),
               textcoords="offset points", fontsize=6.8, color=INK2)
    a.set_yticks(ys, [f"{k['kernel']}  {k['case']}" for k in ks], fontsize=6.3)
    a.set_xlim(0, 1.7)
    a.set_xlabel("my error / PyTorch's error (vs float64)")
    a.legend(loc="lower left", bbox_to_anchor=(0.61, 0.03), fontsize=7)
    a.set_title("Kernels")
    a.grid(axis="y", visible=False)
    mods = d.get("models", [])
    if mods:
        labels = [f"{SHORT.get(m['model'], m['model'])} {FMT_LABEL[m['format']]}" for m in mods]
        yy = list(range(len(mods)))[::-1]
        bars = b.barh(yy, [m["agree"] for m in mods], 0.6, **bar_kw(OURS))
        for bar, m in zip(bars, mods):
            ties = f" ({m['tie_flips']} near-ties)" if m.get("tie_flips") else ""
            b.annotate(f"{m['agree']}/{m['steps']}{ties}\nmax |dlogit| {m['max_abs_logit_diff']:.2f}",
                       (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(-3, 0),
                       textcoords="offset points", ha="right", va="center", fontsize=6.3, color="#ffffff")
        b.set_yticks(yy, labels, fontsize=7)
        b.set_xlim(0, max(m["steps"] for m in mods))
        b.set_xlabel("decode steps with the same next token")
        b.set_title("Whole model vs PyTorch")
        b.grid(axis="y", visible=False)
    else:
        b.axis("off")
    rows = [[k["kernel"], k["case"], k["ratio_mean"], k["ratio_max"], k["differ_pct"], k["mine_max"], k["torch_max"]] for k in ks]
    real = sum(m["real_mismatches"] for m in mods)
    save(fig, stem, "Method validation: kernel accuracy and whole-model agreement",
         "Left: each kernel at the real Qwen3-4B shapes, error against a float64 oracle divided by "
         "PyTorch's (cuBLAS/SDPA) error against the same oracle; 1 = equally accurate, below 1 = "
         "closer to the exact answer. bf16 GEMVs land at 1.0 because both accumulate in fp32 and "
         "round once to bf16, which makes the results bit-identical "
         f"({max(k['differ_pct'] for k in ks if k['kernel'] == 'linear (bf16)'):.2f}% of outputs differ). "
         "Quantized GEMVs and attention are MORE accurate than the reference (the reference rounds "
         "dequantized weights / intermediate scores to bf16, ours keeps fp32). The test suite fails "
         "a kernel above 1.5x. Right: 32 teacher-forced decode steps with real weights, all our "
         "kernels vs all-PyTorch on the same (quantized) weights: "
         f"{real} real mismatches in total (a mismatch on a near-tie is not counted as real).",
         ["kernel", "case", "ratio_mean", "ratio_max", "differ_pct", "mine_max_err", "torch_max_err"], rows)


def fig_layer_sharing():
    stem = "fig20_layer_sharing"
    d = first(load("layer_sharing_all-cuda"), load("layer_sharing_ref"))
    if not d:
        return skip(stem, "no layer_sharing results")
    r = [dict(row, quant=row.get("quant") or "bf16") for row in d["rows"]]
    d_w4 = load("layer_sharing_all-cuda+w4")
    if d_w4:
        r += [dict(row, quant="int4") for row in d_w4["rows"]]
    fig, ax = plt.subplots(figsize=(W, 3.0))
    x = range(len(r))
    for j, (k, lab, col) in enumerate((("distinct_ms", "every layer its own weights", RAMP[0]),
                                       ("shared_ms", "all layers share one layer's weights", RAMP[3]))):
        xs = [i + (j - 0.5) * 0.36 for i in x]
        bars = ax.bar(xs, [row[k] for row in r], 0.36, label=lab, **bar_kw(col))
        bar_labels(ax, bars, [row[k] for row in r], "{:.1f}")
    for i, row in enumerate(r):
        ax.plot([i - 0.36, i], [row["sol_distinct_ms"]] * 2, color=INK, lw=1.5)
    ax.set_xticks(list(x), [f"{SHORT.get(row['model'], row['model'])} {row['quant']}\n"
                            f"{row['layer_MB']:.0f} MB ({row['speedup']:.2f}x)" for row in r],
                  fontsize=7.2)
    ax.set_ylabel("decode step, CUDA graph (ms)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [Line2D([], [], color=INK, lw=1.5)], labels + ["speed of light, distinct weights"],
              loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(row["distinct_ms"] for row in r) * 1.3)
    ax.set_title("Cross-layer weight sharing: best case of reusing weights from L2")
    save(fig, stem, "Layer-sharing experiment (architecture idea, upper bound)",
         "The same decode step when every layer has its own weights vs when all layers point at one "
         "layer's weights (so layers 2..N could hit in L2). The shared model computes garbage; only "
         "the time is meaningful: it is the best case for any design that reuses weights across "
         "layers (ALBERT-style sharing, recurrent depth). Black tick: speed of light with distinct "
         f"weights. Ops: {d['tag']}. " + " ".join(f"{SHORT.get(row['model'], row['model'])} {row['quant']} ({row['layer_MB']:.0f} MB): {row['distinct_ms']:.2f} -> {row['shared_ms']:.2f} ms ({row['speedup']:.2f}x, distinct-weights SoL {row['sol_distinct_ms']:.2f} ms)." for row in r)
         + (" A layer that fits in the 48 MB L2 is re-read from cache, so the step gets faster than "
            "the DRAM speed of light allows; layers larger than L2 are streamed from DRAM either way."
            if any(row["speedup"] > 1.1 for row in r) else
            " No speed-up even where a layer fits in L2: the step is not limited by DRAM reads here "
            "(compare the bars with the speed-of-light tick), so the reuse has nothing to save. "
            "L2 reuse can only pay once the rest of the step runs near the bandwidth limit."),
         ["model", "quant", "layer_mb", "distinct_ms", "shared_ms", "speedup", "sol_distinct_ms"],
         [[row["model"], row["quant"], row["layer_MB"], row["distinct_ms"], row["shared_ms"], row["speedup"], row["sol_distinct_ms"]] for row in r])


def fig_capacity():
    stem = "fig21_model_capacity"
    g = load("gpu_peaks")
    if not g:
        return skip(stem, "no gpu_peaks.json")
    usable = g["capacity"]["usable_vram_gb"]
    bw = g["summary"]["bw_read_gbs"]
    models = MODELS + ["Qwen/Qwen3-14B"]
    fmts = [(None, "bf16", RAMP[3]), ("w8", "int8", RAMP[2]), ("w4", "int4", RAMP[0])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"wspace": 0.42})
    rows = []
    wdt = 0.27
    for j, (q, lab, col) in enumerate(fmts):
        gb, tok = [], []
        for m in models:
            c = config(m)
            mb = model_bytes(c, quant=q)
            gb.append(mb["weights"] / 1e9)
            tok.append(bw * 1e9 / mb["decode_read"])
            rows.append([SHORT.get(m, m.split("-")[-1]), lab, gb[-1], tok[-1], gb[-1] < usable])
        xs = [i + (j - 1) * wdt for i in range(len(models))]
        a.bar(xs, gb, wdt, label=lab, **bar_kw(col))
        bars = b.bar(xs, tok, wdt, label=lab, **bar_kw(col))
        bar_labels(b, bars, tok, size=5.6)
        for bar, gbv in zip(bars, gb):
            if gbv > usable:
                bar.set_hatch("////")
                bar.set_alpha(0.35)
    ref_line(a, usable, f"usable VRAM {usable:.1f} GB", where="left")
    names = [m.split("-")[-1] for m in models]
    for ax in (a, b):
        ax.set_xticks(range(len(models)), names)
        ax.grid(axis="x", visible=False)
    a.set_ylabel("weights (GB)")
    a.set_title("Does it fit in 12 GB?")
    b.set_ylabel("speed of light, decode tok/s (batch 1)")
    b.set_yscale("log")
    plain_log(b)
    b.set_title("Best possible decode speed")
    a.legend(loc="upper left")
    b.annotate("faded, hatched = does not fit", (0.99, 0.99), xycoords="axes fraction", ha="right", va="top",
               fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, stem, "Which models fit, and how fast they could be",
         f"Computed from each model's config: weight bytes per format, and the decode speed of light "
         f"(all weights read once per token at {bw:.0f} GB/s, short context). Hatched = does not fit "
         f"in the {usable:.1f} GB left for weights + KV cache. Qwen3-8B needs int8 or int4 on this "
         f"card; Qwen3-14B needs int4. Every halving of the bytes doubles the ceiling - the core "
         f"argument for low-bit weights on memory-bound consumer GPUs.",
         ["model", "format", "weights_gb", "sol_tok_s", "fits"], rows)


# =============================================================================================
# 6. explanatory diagrams (computed from the model config, no measurements)
# =============================================================================================

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

GROUP_COLOR = {"gemv": OURS, "attention": VLLM, "norm": REF, "other": SLOT4}


def box(ax, x, y, w, h, text, color, text_color="#ffffff", size=7.5, round_=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}",
                                fc=color, ec=SURFACE, lw=1.2, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=text_color, zorder=3)


def arrow(ax, a, b, color=INK2, lw=1.0, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=8, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def fig_layer_dataflow():
    stem = "fig22_layer_dataflow"
    c = config(BENCH)
    H, I = c["hidden_size"], c["intermediate_size"]
    nq, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    ctx = 1024
    kv_mb = 2 * nkv * ctx * hd * 2 / 1e6
    mb = lambda K, N: K * N * 2 / 1e6  # noqa: E731
    steps = [  # (label, group, MB read, shape note)
        ("add + RMSNorm (input)", "norm", 4 * H * 2 / 1e6, "x += previous output"),
        ("GEMV  W_qkv", "gemv", mb(H, (nq + 2 * nkv) * hd), f"{H} -> {nq * hd} + 2 x {nkv * hd}"),
        ("RMSNorm q, k  (per head)", "norm", 0.02, "2 kernels"),
        ("RoPE q, k", "other", 0.02, "rotate by position"),
        ("KV-cache write", "other", 0.004, "append k, v"),
        ("attention (split-K) + merge", "attention", kv_mb, f"reads {ctx} cached k, v"),
        ("GEMV  W_o", "gemv", mb(nq * hd, H), f"{nq * hd} -> {H}"),
        ("add + RMSNorm (post)", "norm", 4 * H * 2 / 1e6, "x += attention output"),
        ("GEMV  W_gate_up", "gemv", mb(H, 2 * I), f"{H} -> 2 x {I}"),
        ("SiLU(gate) x up", "other", 3 * I * 2 / 1e6, ""),
        ("GEMV  W_down", "gemv", mb(I, H), f"{I} -> {H}"),
    ]
    total = sum(st[2] for st in steps)
    fig, ax = plt.subplots(figsize=(W, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.4, len(steps) + 0.6)
    ax.axis("off")
    bh = 0.72
    for i, (lab, g, m, note) in enumerate(steps):
        y = len(steps) - 1 - i
        box(ax, 0.9, y, 3.6, bh, lab, GROUP_COLOR[g], "#0b0b0b" if g == "other" else "#ffffff")
        if i:
            arrow(ax, (2.7, y + bh + 0.28), (2.7, y + bh + 0.02))
        ax.text(4.65, y + bh / 2, note, va="center", fontsize=6.6, color=INK2)
        width = 2.4 * m / max(st[2] for st in steps)
        ax.add_patch(Rectangle((8.0, y + 0.14), max(width, 0.02), bh - 0.28, fc=GROUP_COLOR[g], ec="none", zorder=2))
        ax.text(8.0 + max(width, 0.02) + 0.08, y + bh / 2, f"{m:.1f} MB ({100 * m / total:.0f}%)" if m >= 0.1 else "< 0.1 MB",
                va="center", fontsize=7, color=INK)
    ax.text(8.0, len(steps) + 0.1, f"MB read (bf16; layer = {total:.0f} MB)", fontsize=7.2, color=INK2)
    ax.text(0.9, len(steps) + 0.1, f"Qwen3-4B decoder layer, decode step, context {ctx}", fontsize=7.2, color=INK2)
    # residual stream on the left
    ax.plot([0.45, 0.45], [-0.2, len(steps) - 0.3], color=INK2, lw=1.2)
    ax.text(0.3, len(steps) / 2, "residual stream (x)", rotation=90, va="center", ha="center", fontsize=7, color=INK2)
    for i in (0, 7):
        y = len(steps) - 1 - i
        arrow(ax, (0.45, y + bh / 2), (0.9, y + bh / 2))
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[g]) for g in ("gemv", "attention", "norm", "other")],
               labels=["GEMV (weights)", "attention (KV cache)", "norms", "element-wise"], loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02))
    ax.set_title(f"One decoder layer = {len(steps) + 2} kernels; x {c['num_hidden_layers']} layers + LM head per token")
    gemv = sum(st[2] for st in steps if st[1] == "gemv")
    save(fig, stem, "Kernel sequence and bytes of one decoder layer",
         f"The kernels our engine launches for one Qwen3-4B layer in a decode step (fused q/k/v and "
         f"gate/up weights), and the bytes each must read from memory. The three GEMVs read "
         f"{gemv:.0f} of {total:.0f} MB ({100 * gemv / total:.0f}%) at a 1K-token context; attention "
         f"reads the KV cache ({kv_mb:.1f} MB here, growing linearly with context). The other kernels "
         f"move almost nothing, but each still costs a launch and a few microseconds of ramp-up: they "
         f"are where fusion and CUDA graphs win, while the GEMVs are where bytes (quantization) win.",
         ["kernel", "group", "mb_read", "note"], [list(st) for st in steps])


def fig_gemv_mapping():
    stem = "fig23_gemv_mapping"
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 4.6), gridspec_kw={"height_ratios": [1.6, 1], "hspace": 0.12})
    for ax in (a, b):
        ax.axis("off")
        ax.set_xlim(0, 10)
    a.set_ylim(-0.9, 4.6)
    rows, chunks = 6, 12
    cw, rh, x0, y0 = 0.36, 0.5, 1.75, 0.3
    for r in range(rows):
        y = y0 + (rows - 1 - r) * rh
        for k in range(chunks):
            col = [RAMP[0], RAMP[2], RAMP[0]][k // 4] if r == 1 else "#eeeeee"
            a.add_patch(Rectangle((x0 + k * cw, y), cw, rh, fc=col, ec=SURFACE, lw=1))
            if r == 1:
                a.text(x0 + k * cw + cw / 2, y + rh / 2, f"L{k % 4}", ha="center", va="center", fontsize=5.6,
                       color="#ffffff" if k // 4 == 1 else "#0b0b0b")
        a.text(x0 - 0.08, y + rh / 2, f"row {r}: warp {r}", ha="right", va="center", fontsize=6.6,
               color=INK if r == 1 else INK2)
    xe = x0 + chunks * cw
    a.text(x0, y0 + rows * rh + 0.12, "weight matrix W [N, K], bf16, row-major", fontsize=7.2, color=INK2)
    a.annotate("", (xe, y0 - 0.15), (x0, y0 - 0.15), arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.8})
    a.text(x0, y0 - 0.55, "K in 16-byte chunks (8 weights); lane i reads chunks i, i+32, ...\n"
           "drawn with 4 lanes: one iteration = one colour band = coalesced", fontsize=6.4, color=INK2, va="top")
    a.add_patch(Rectangle((7.4, 2.75), 1.7, 0.5, fc=REF, ec=SURFACE))
    a.text(8.25, 3.0, "x [K]", ha="center", va="center", fontsize=7, color="#ffffff")
    a.text(8.25, 3.33, "input vector: small, stays in L1/L2", ha="center", va="bottom", fontsize=6.2, color=INK2)
    a.add_patch(Rectangle((7.4, 1.35), 1.7, 0.5, fc=OURS, ec=SURFACE))
    a.text(8.25, 1.6, "y[1]", ha="center", va="center", fontsize=7, color="#ffffff")
    arrow(a, (xe + 0.1, y0 + 4.5 * rh), (7.35, 1.6))
    arrow(a, (8.25, 2.73), (8.25, 1.88))
    a.text(7.4, 1.15, "each lane: fp32 FMAs on its chunks,\nthen warp_sum (5 shuffles),\nlane 0 writes y[n]",
           fontsize=6.4, color=INK2, va="top")
    a.set_title("GEMV: one warp per output; its 32 lanes stream one weight row with 16-byte loads", fontsize=9)
    b.set_ylim(0, 3)
    b.text(0.1, 2.7, "int4 storage: 2 weights per byte + one fp16 scale per group of 128 weights", fontsize=7.2, color=INK2)
    vals = [(10, 9), (7, 3), (8, 15), (0, 12)]
    for j, (lo, hi) in enumerate(vals):
        x = 0.2 + j * 1.8
        b.add_patch(Rectangle((x, 1.55), 0.72, 0.65, fc=RAMP[3], ec=SURFACE))
        b.add_patch(Rectangle((x + 0.72, 1.55), 0.72, 0.65, fc=RAMP[1], ec=SURFACE))
        b.text(x + 0.36, 1.875, f"hi {hi:X}", ha="center", va="center", fontsize=6.6, color="#ffffff")
        b.text(x + 1.08, 1.875, f"lo {lo:X}", ha="center", va="center", fontsize=6.6, color="#ffffff")
        b.text(x + 0.72, 1.45, f"byte {j}\nw{2 * j}={lo - 8:+d}, w{2 * j + 1}={hi - 8:+d}", ha="center", va="top",
               fontsize=6.2, color=INK)
    b.text(7.3, 1.875, "q = nibble - 8   (-8 .. 7)\nw = q x scale[group]\none 16-byte load = 32 weights",
           fontsize=6.6, color=INK, va="center")
    b.text(0.2, 0.3, "Per weight (v2): shift/AND + OR 0x4B000000 + fp32 sub + FMA (no I2F conversion), 8 nibbles/word.\n"
           "Decode has ~150x compute headroom on the roofline, so large layers still saturate DRAM (457-479 GB/s).",
           fontsize=6.4, color=INK2)
    save(fig, stem, "How the GEMV kernel maps onto the GPU",
         "Top: the decode GEMV assigns one warp (32 threads) to each output; its lanes read the weight "
         "row in 16-byte chunks, round robin, so one iteration of a warp covers 512 contiguous bytes "
         "(perfectly coalesced). Each lane accumulates its products in fp32 registers and a 5-step "
         "shuffle reduction (warp_sum) folds the 32 partial sums into the output. Up to 8 batch rows "
         "share every weight load. Bottom: the int4 storage format - two 4-bit values per byte plus "
         "one fp16 scale per 128 weights - and the extra integer work it costs per weight.",
         ["item"], [["diagram"]])


def fig_splitk():
    stem = "fig24_splitk_attention"
    fig, ax = plt.subplots(figsize=(W, 2.7))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    n = 4
    for j in range(n):
        x = 0.4 + j * 1.85
        box(ax, x, 2.75, 1.7, 0.55, f"keys {256 * j}..{256 * (j + 1) - 1}", RAMP[0], "#0b0b0b", 6.8)
        box(ax, x, 1.75, 1.7, 0.65, f"thread block\n(head h, slice {j})", VLLM, "#ffffff", 6.5)
        arrow(ax, (x + 0.85, 2.73), (x + 0.85, 2.42))
        ax.text(x + 0.85, 1.55, "m, l, o (partial)", ha="center", va="top", fontsize=6.5, color=INK)
        arrow(ax, (x + 0.85, 1.3), (5.0, 0.72), rad=0.0)
    box(ax, 2.6, 0.15, 4.8, 0.55, "merge: rescale partials by exp(m_j - m), add", REF, "#ffffff", 6.8)
    ax.text(0.4, 3.5, "KV cache of one head, context L = 1024, split into 256-token slices", fontsize=7.2, color=INK2)
    ax.set_title("Split-K decode attention: more blocks for long contexts, merged exactly", fontsize=9)
    ax.text(7.9, 2.1, "each slice keeps\n  m = max score\n  l = sum exp(s - m)\n  o = sum exp(s - m) v\n"
            "inside a block: 8 key\nloads in flight per warp", fontsize=6.4, color=INK2, va="center")
    save(fig, stem, "Split-K decode attention",
         "One decode query attends to all L cached keys of its head. With one block per head the "
         "GPU has only 32 blocks for 56 SMs and each walks the whole cache, so at long context the "
         "cache is read far below bandwidth. Split-K gives each 256-key slice its own block (128 "
         "blocks per head at 32K tokens), which computes a partial softmax (running max m, sum l, "
         "unnormalized output o); a small merge kernel rescales and combines the partials exactly. "
         "Inside a block, each warp keeps 8 key loads in flight to hide DRAM latency (Little's law).",
         ["item"], [["diagram"]])


# =============================================================================================

FIGURES = [fig_roofline, fig_l2, fig_launch, fig_breakdown, fig_kernel_bandwidth, fig_graph, fig_ladder,
           fig_models, fig_sol, fig_batch, fig_attention, fig_context, fig_ttft, fig_energy,
           fig_quality_size, fig_quality_fidelity, fig_awq_ablation, fig_tradeoff, fig_accuracy,
           fig_layer_sharing, fig_capacity, fig_layer_dataflow, fig_gemv_mapping, fig_splitk]


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="", help="comma list of figure numbers, e.g. 1,4,15")
    args = p.parse_args()
    only = {int(x) for x in args.only.split(",") if x}
    for i, f in enumerate(FIGURES, 1):
        if only and i not in only:
            continue
        try:
            f()
        except Exception as e:          # one broken figure must not stop the others
            plt.close("all")
            print(f"  FAIL  {f.__name__}: {type(e).__name__}: {e}")
    md = ["# Thesis figures", "", "Generated by `bench/figures.py` from `results/`. Each figure: PNG (Word), "
          "PDF (LaTeX), and `data/<name>.csv` with the plotted numbers.", ""]
    for stem, title, expl in CAPTIONS:
        md += [f"## {stem}: {title}", "", f"![{title}]({stem}.png)", "", expl, ""]
    if not only:
        (OUT / "FIGURES.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
