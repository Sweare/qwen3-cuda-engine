"""Compare engines from results/: markdown tables + charts. Rerun after every change.

    uv run python -m bench.compare                (from project/)
    -> results/REPORT.md   (open with VS Code's Markdown preview: Ctrl+Shift+V)
       results/plots/{decode,ttft,batch,progress,breakdown}.png

Engines in the comparison charts: the PyTorch reference (tag "ref"), your furthest kernel
run (the tag with the most ops on CUDA, newest on a tie), and vLLM (server mode, which has
per-token times). Re-running an older config as a control doesn't change which one is shown.
progress.png uses results/history.jsonl: the latest run of each ops config, fewest CUDA ops first.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench.metrics import DEFAULT_MODEL, RESULTS, table_md  # noqa: E402
from bench.scenarios import SCENARIOS  # noqa: E402

PLOTS = RESULTS / "plots"

# Reference data-viz palette, light mode; categorical slots in their validated order.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
MINE, VLLM, REF = "#2a78d6", "#eb6834", "#1baf7a"           # slots 1-3: engines
SOL = INK2                                                 # reference lines are ink, not a series
OP_COLORS = {"linear": "#2a78d6", "attention": "#eb6834", "rmsnorm": "#1baf7a",
             "rope": "#eda100", "other ops": "#e87ba4"}    # slots 1-5: ops in the breakdown
IDLE = "#d6d5d0"                                           # neutral: not an op
OP_GROUPS = ("linear", "attention", "rmsnorm", "rope")

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


# ---------- loading ----------

def load(pattern):
    """Records matching pattern, benchmark model only (other models are separate studies)."""
    recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(RESULTS / pattern)))]
    return [r for r in recs if r.get("model", DEFAULT_MODEL) == DEFAULT_MODEL]


# bench_e2e tags: "<ops>[+w8|+w4][+fused][+graph]", e.g. "all-cuda+w4+fused+graph"
# (results from before 2026-12-05 have no "fused": they were unfused)
FLAGS = ("w8", "w4", "w4awq", "fused", "graph")


def split_tag(tag):
    """'all-cuda+w4+graph' -> ('all-cuda', ['w4', 'graph'])."""
    parts = tag.split("+")
    return "+".join(p for p in parts if p not in FLAGS) or "ref", [p for p in parts if p in FLAGS]


def n_cuda(tag):
    """How many ops a bench_e2e tag puts on CUDA: 'ref' 0, 'rmsnorm+rope' 2, 'all-cuda' most."""
    base, _ = split_tag(tag)
    return 0 if base == "ref" else 99 if base == "all-cuda" else len(base.split("+"))


def short(tag):
    """Chart label for an ops tag: long lists of CUDA ops get shortened to a count."""
    base, flags = split_tag(tag)
    ops = base.split("+")
    label = base if len(ops) <= 2 else f"{len(ops)} ops mine (all but {', '.join(sorted(LAST_TORCH - set(ops)))})" \
        if LAST_TORCH - set(ops) else "all ops mine"
    if base == "all-cuda":
        label = "all ops mine"
    names = {"graph": " + CUDA graph", "fused": " + fused weights"}
    return label + "".join(names.get(f, f" {f}") for f in flags)


LAST_TORCH = {"embedding", "rmsnorm", "linear", "rope", "kv_write", "attention", "silu_mul", "add"}


def engines():
    """[(label, color, {scenario: record})] in a fixed order: reference, mine, vLLM."""
    mine = defaultdict(dict)
    for r in load("mine_*.json"):
        mine[r["tag"]][r["scenario"]["name"]] = r
    out = []
    if "ref" in mine:
        out.append(("PyTorch reference", REF, mine.pop("ref")))
    # the main comparison is bf16 (quantized formats are a separate table): the furthest kernel
    # run, preferring the CUDA-graph run (vLLM uses graphs too), newest on a tie
    bf16 = [t for t in mine if not ({"w8", "w4", "w4awq"} & set(split_tag(t)[1]))]
    if bf16:
        best = max(bf16, key=lambda t: (n_cuda(t), "graph" in split_tag(t)[1], "fused" in split_tag(t)[1],
                                        max(r["env"]["time"] for r in mine[t].values())))
        out.append((f"mine [{short(best)}]", MINE, mine[best]))
    vllm = {r["scenario"]["name"]: r for r in load("vllm_server_*.json")}
    if vllm:
        out.append((f"vLLM {next(iter(vllm.values()))['engine_version']}", VLLM, vllm))
    return out


def hero(engs):
    """The engine whose bars get value labels: your newest run, else the reference."""
    mine = [e for e in engs if e[1] == MINE] or [e for e in engs if e[1] == REF]
    return mine[0][0] if mine else None


def sol_of(engs, sc):
    for _, _, recs in engs:
        if sc in recs:
            return recs[sc]["speed_of_light"]
    return None


def title_and_legend(ax, title, ncol):
    """Title on top, legend directly under it, then the plot."""
    ax.set_title(title, pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, borderaxespad=0.2, handlelength=1.8)


def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return f"plots/{name}.png"


# ---------- charts ----------

def chart_decode(engs):
    """Per-sequence decode speed for every decode scenario, with the speed of light."""
    names = [s.name for s in SCENARIOS if s.output_len > 1]
    names = [n for n in names if any(n in recs for _, _, recs in engs)]
    if not names:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(names) + 1.4))
    h = 0.78 / len(engs)
    top = hero(engs)
    for gi, sc in enumerate(names):
        y0 = len(names) - 1 - gi
        for ei, (label, color, recs) in enumerate(engs):
            r = recs.get(sc)
            v = r and r["summary"].get("decode_tok_s")
            if not v:
                continue
            y = y0 + 0.39 - h * (ei + 0.5)
            ax.barh(y, v, height=h * 0.86, color=color, edgecolor=SURFACE, linewidth=1,
                    label=label if gi == 0 else None)
            if label == top:
                ax.text(v + 0.6, y, f"{v:.1f}  ({r['pct_sol_decode']:.0f}% of SoL)", va="center",
                        fontsize=8, color=INK2)
        sol = sol_of(engs, sc)
        if sol:
            ax.plot([sol["decode_tok_s"]] * 2, [y0 - 0.42, y0 + 0.42], color=SOL, lw=1.6,
                    ls=(0, (2, 1.5)), label="speed of light" if gi == 0 else None)
    ax.set_yticks(range(len(names)), names[::-1])
    ax.set_xlabel("decode tok/s per sequence (higher is better)")
    ax.grid(axis="y", visible=False)
    title_and_legend(ax, "Decode speed by scenario", ncol=4)
    return save(fig, "decode")


def chart_ttft(engs):
    """Time to first token, log scale (32-token to 8K prompts span 30x)."""
    names = [s.name for s in SCENARIOS if any(s.name in recs and recs[s.name]["summary"].get("ttft_ms_p50")
                                               for _, _, recs in engs)]
    if not names:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.4))
    top = hero(engs)
    for label, color, recs in engs:
        xs, ys = [], []
        for gi, sc in enumerate(names):
            v = recs.get(sc, {}).get("summary", {}).get("ttft_ms_p50")
            if v:
                xs.append(v)
                ys.append(len(names) - 1 - gi)
                if label == top:
                    ax.annotate(f"{v:.0f} ms", (v, ys[-1]), xytext=(0, 7), textcoords="offset points",
                                ha="center", fontsize=7.5, color=INK2)
        ax.plot(xs, ys, "o", ms=8, color=color, mec=SURFACE, mew=1.5, label=label, ls="none")
    ax.set_xscale("log")
    ax.set_yticks(range(len(names)), names[::-1])
    ax.set_xlabel("TTFT p50, ms (log scale, lower is better)")
    title_and_legend(ax, "Time to first token by scenario", ncol=3)
    return save(fig, "ttft")


def chart_batch(engs):
    """Total throughput vs batch size."""
    sweep = sorted((s.batch, s.name) for s in SCENARIOS if s.name.startswith("batch_sweep"))
    fig, ax = plt.subplots(figsize=(8, 4))
    any_line = False
    for label, color, recs in engs:
        pts = [(b, recs[n]["summary"]["total_tok_s"]) for b, n in sweep if n in recs]
        if not pts:
            continue
        any_line = True
        ax.plot(*zip(*pts), "-o", lw=2, ms=7, color=color, mec=SURFACE, mew=1.5, label=label)
        ax.annotate(f"{label}  {pts[-1][1]:.0f}", pts[-1], xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
    sol = [(b, sol_of(engs, n)["total_tok_s"]) for b, n in sweep if sol_of(engs, n)]
    if not any_line:
        plt.close(fig)
        return None
    ax.plot(*zip(*sol), color=SOL, lw=1.6, ls=(0, (2, 1.5)), label="speed of light")
    ax.annotate(f"speed of light  {sol[-1][1]:.0f}", sol[-1], xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([b for b, _ in sweep], [str(b) for b, _ in sweep])
    ax.set_xlim(right=sweep[-1][0] * 2.6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("batch size (prompt 128, output 128)")
    ax.set_ylabel("total output tok/s")
    ax.set_title("Throughput vs batch size")
    ax.legend(loc="upper left")
    return save(fig, "batch")


def chart_progress(engs, scenario="chat"):
    """Latest bench_e2e run of `scenario` per ops config from history.jsonl, fewest CUDA ops first."""
    path = RESULTS / "history.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    latest = {}
    for r in sorted((r for r in rows if r["engine"] == "mine" and r["scenario"] == scenario
                     and (r.get("model") or DEFAULT_MODEL) == DEFAULT_MODEL),
                    key=lambda r: r["time"]):
        latest[r["tag"]] = r
    mine = sorted(latest.values(), key=lambda r: n_cuda(r["tag"]))
    if not mine:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = list(range(len(mine)))
    ys = [r["summary"]["decode_tok_s"] for r in mine]
    ax.plot(xs, ys, "-o", lw=2, ms=8, color=MINE, mec=SURFACE, mew=1.5)
    ax.annotate(f"{ys[-1]:.1f} tok/s", (xs[-1], ys[-1]), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=8.5, color=INK)
    vllm = next((recs.get(scenario) for _, c, recs in engs if c == VLLM), None)
    sol = sol_of(engs, scenario)
    for v, color, text in ((vllm and vllm["summary"]["decode_tok_s"], VLLM, "vLLM"),
                           (sol and sol["decode_tok_s"], SOL, "speed of light")):
        if v:
            ax.axhline(v, color=color, lw=1.6, ls=(0, (2, 1.5)))
            ax.annotate(f"{text}  {v:.1f}", (-0.45, v), xytext=(0, 3), textcoords="offset points",
                        ha="left", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(xs, [f"{short(r['tag'])}\n{r['time'][5:16].replace('T', ' ')}".replace(" (", "\n(") for r in mine],
                  fontsize=7.5)
    ax.set_xlim(-0.5, len(xs) - 0.5 + max(0.6, 0.25 * len(xs)))
    ax.set_ylim(0, (sol["decode_tok_s"] if sol else max(ys)) * 1.12)
    ax.set_ylabel(f"decode tok/s ({scenario}, batch 1)")
    ax.set_title(f"Your engine across iterations ({scenario})")
    ax.grid(axis="x", visible=False)
    return save(fig, "progress")


def chart_breakdown(engs):
    """One decode step (context 128) per profiled ops spec: GPU time per op + idle."""
    profs = sorted(load("profile_*_ctx128_pre512.json"),
                   key=lambda p: sum(b == "cuda" for b in (p["ops"] or {}).values()))
    if not profs:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(profs) + 1.6))
    for yi, p in enumerate(profs):
        rows = p["decode"]["rows"]
        ms = defaultdict(float)
        for name, r in rows.items():
            g = name.split("[")[0]
            ms[g if g in OP_GROUPS else "other ops"] += r["gpu_us"] / 1e3
        busy = p["decode"]["busy_us"] / 1e3
        segs = [(g, ms[g], OP_COLORS[g]) for g in (*OP_GROUPS, "other ops")]
        segs.append(("GPU idle", max(0.0, p["decode_unprofiled_ms"] - busy), IDLE))
        left, y = 0.0, len(profs) - 1 - yi
        for g, v, color in segs:
            ax.barh(y, v, left=left, height=0.6, color=color, edgecolor=SURFACE, linewidth=1.5,
                    label=g if yi == 0 else None)
            left += v
        ax.text(left + 0.6, y, f"{p['decode_unprofiled_ms']:.1f} ms", va="center", fontsize=8, color=INK2)
    vllm = next((recs.get("chat") for _, c, recs in engs if c == VLLM), None)
    sol = sol_of(engs, "chat")
    marks = ((vllm and vllm["summary"]["tpot_ms"], VLLM, "vLLM step", len(profs) - 0.3, 4, "left"),
             (sol and 1e3 / sol["decode_tok_s"], SOL, "speed of light", -0.45, -4, "right"))
    for v, color, text, y, dx, ha in marks:
        if v:
            ax.axvline(v, color=color, lw=1.6, ls=(0, (2, 1.5)))
            ax.annotate(f"{text} {v:.1f} ms", (v, y), xytext=(dx, 0), textcoords="offset points",
                        ha=ha, va="center", fontsize=7.5, color=INK2)
    tags = [short(p["args"]["ops"]) if p["ops"] is None else
            ("ref" if all(b == "torch" for b in p["ops"].values()) else
             short("+".join(sorted(n for n, b in p["ops"].items() if b == "cuda")))) for p in profs]
    ax.set_yticks(range(len(profs)), tags[::-1])
    ax.set_xlabel("ms per decode step (batch 1, context 128): GPU time per op, then GPU idle")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(profs) - 0.1)
    title_and_legend(ax, "Where one decode step goes", ncol=6)
    return save(fig, "breakdown")


# ---------- report ----------

def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    engs = engines()
    charts = {
        "Decode speed": chart_decode(engs),
        "Your engine across iterations": chart_progress(engs),
        "Where one decode step goes": chart_breakdown(engs),
        "Throughput vs batch size": chart_batch(engs),
        "Time to first token": chart_ttft(engs),
    }
    order = {s.name: i for i, s in enumerate(SCENARIOS)}
    recs = sorted((r for _, _, rs in engs for r in rs.values()),
                  key=lambda r: (order.get(r["scenario"]["name"], 99), r["engine"] != "mine", r.get("tag") != "ref"))
    table = table_md(recs)

    md = ["# Results", "",
          "Generated by `uv run python -m bench.compare`. Qwen3-4B BF16, speed of light (SoL) from "
          "measured read bandwidth. Charts compare the PyTorch reference, your furthest kernel run "
          "and vLLM (server mode).", ""]
    for title, path in charts.items():
        if path:
            md += [f"## {title}", "", f"![{title}]({path})", ""]
    md += ["## All numbers", "", table, ""]
    (RESULTS / "REPORT.md").write_text("\n".join(md))
    print(table)
    print(f"\nwrote {RESULTS / 'REPORT.md'} and {sum(bool(p) for p in charts.values())} charts in {PLOTS}")


if __name__ == "__main__":
    main()
