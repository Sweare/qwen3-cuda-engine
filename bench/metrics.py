"""Metrics shared by every engine, plus the speed-of-light model and result files.

Standard library only (imported from the project venv and the vLLM environment).

Definitions (all engines):
  TTFT       request start -> first generated token (prefill + first sample)
  ITL        gap between consecutive output tokens; p50 / p90 over all gaps
  TPOT       mean ITL of one request (time per output token after the first)
  e2e        request start -> last token
  decode tok/s  per request: (n_out - 1) / (t_last - t_first)
  total tok/s   all output tokens of a run / wall time of the run
"""
from __future__ import annotations

import json
import statistics
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"


def pct(xs, q):
    """q-th percentile (0-100), linear interpolation."""
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def request_metrics(t_start: float, token_times: list[float]) -> dict:
    """t_start and token_times in seconds on the same clock (time.perf_counter)."""
    gaps = [b - a for a, b in zip(token_times, token_times[1:])]
    n = len(token_times)
    return {
        "output_tokens": n,
        "ttft_ms": (token_times[0] - t_start) * 1e3,
        "e2e_ms": (token_times[-1] - t_start) * 1e3,
        "tpot_ms": statistics.mean(gaps) * 1e3 if gaps else None,
        "decode_tok_s": (n - 1) / (token_times[-1] - token_times[0]) if n > 1 else None,
        "itl_ms": [g * 1e3 for g in gaps],
    }


def run_metrics(requests: list[dict], wall_s: float) -> dict:
    """Aggregate the request_metrics of one run (all requests of one batch)."""
    def vals(key):
        return [r[key] for r in requests if r.get(key) is not None]

    itl = [g for r in requests for g in r.get("itl_ms", [])]
    out = sum(r["output_tokens"] for r in requests)
    return {
        "wall_s": wall_s,
        "output_tokens": out,
        "total_tok_s": out / wall_s,
        "ttft_ms_p50": pct(vals("ttft_ms"), 50),
        "ttft_ms_p90": pct(vals("ttft_ms"), 90),
        "tpot_ms": statistics.mean(vals("tpot_ms")) if vals("tpot_ms") else None,
        "itl_ms_p50": pct(itl, 50),
        "itl_ms_p90": pct(itl, 90),
        "e2e_ms_p50": pct(vals("e2e_ms"), 50),
        "decode_tok_s": statistics.mean(vals("decode_tok_s")) if vals("decode_tok_s") else None,
    }


def summarize(runs: list[dict]) -> dict:
    """Median of every numeric metric across runs."""
    keys = [k for k, v in runs[0].items() if isinstance(v, (int, float))]
    return {k: statistics.median(r[k] for r in runs if r.get(k) is not None)
            if any(r.get(k) is not None for r in runs) else None
            for k in keys}


# ---------- energy ----------

class EnergyMeter:
    """GPU energy between start() and stop() from NVML's cumulative counter (mJ, works on WSL).

    It measures the whole board, so idle power and any other process on the GPU are included:
    compare engines under the same conditions, and read J/token as "what one token costs this
    GPU", not as a property of the kernels alone. None when NVML is unavailable."""

    def __init__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:        # no pynvml / no NVML: energy fields stay None
            self._nv = None
        self._e0 = self._t0 = None

    def start(self):
        if self._nv:
            self._e0 = self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h)
            self._t0 = time.perf_counter()

    def stop(self, tokens: int) -> dict:
        if not self._nv or self._e0 is None:
            return {"energy_j": None, "j_per_token": None, "avg_power_w": None}
        j = (self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h) - self._e0) / 1e3
        dt = time.perf_counter() - self._t0
        return {"energy_j": j, "j_per_token": j / tokens, "avg_power_w": j / dt}


# ---------- speed of light ----------

DEFAULT_MODEL = "Qwen/Qwen3-4B"          # the benchmark model; results of others get a name prefix
# bytes per weight of the layers' linear weights (engine/quant.py); norms, embedding stay bf16
QUANT_BYTES = {None: 2.0, "w8": 1.0, "w4": 0.5 + 2 / 128, "w4awq": 0.5 + 2 / 128}


def model_slug(model: str) -> str:
    """'' for the benchmark model (keeps old result names), else e.g. 'Qwen3-0.6B_'."""
    return "" if model == DEFAULT_MODEL else model.split("/")[-1] + "_"


def model_bytes(cfg: dict, dtype_bytes: int = 2, quant: str | None = None) -> dict:
    """Weight and KV-cache sizes of a Qwen3 dense model from its config.json. quant: layer linear
    weights stored as w8 / w4 (engine/quant.py), scales included."""
    H, L, I, V = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["intermediate_size"], cfg["vocab_size"]
    nq, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim", H // nq)
    linear = (H * nq * hd             # q_proj
              + 2 * H * nkv * hd      # k_proj, v_proj
              + nq * hd * H           # o_proj
              + 3 * H * I)            # gate, up, down
    norms = 2 * H + 2 * hd            # input/post-attn RMSNorm, q_norm, k_norm
    per_layer = linear * QUANT_BYTES[quant] / dtype_bytes + norms   # in units of dtype_bytes
    embed = V * H
    lm_head = 0 if cfg.get("tie_word_embeddings") else V * H
    return {
        "weights": (L * per_layer + embed + lm_head + H) * dtype_bytes,
        # read per decode step: every weight except the embedding table
        # (with tied embeddings the table *is* the LM head, so it is read once)
        "decode_read": (L * per_layer + (lm_head or embed) + H) * dtype_bytes,
        "kv_per_token": 2 * L * nkv * hd * dtype_bytes,
    }


def speed_of_light(cfg: dict, bandwidth_gbs: float, scenario, quant: str | None = None) -> dict:
    """Ideal decode speed if every step only streams weights + KV cache at bandwidth_gbs.
    KV read uses the mean context length during decode (prompt + output / 2)."""
    mb = model_bytes(cfg, quant=quant)
    ctx = scenario.prompt_len + scenario.output_len / 2
    step_bytes = mb["decode_read"] + scenario.batch * ctx * mb["kv_per_token"]
    step_s = step_bytes / (bandwidth_gbs * 1e9)
    return {
        "bandwidth_gbs": bandwidth_gbs,
        "step_gb": step_bytes / 1e9,
        "kv_share": scenario.batch * ctx * mb["kv_per_token"] / step_bytes,
        "decode_tok_s": 1 / step_s,                 # per sequence
        "total_tok_s": scenario.batch / step_s,     # whole batch
    }


def measured_bandwidth_gbs() -> float:
    """Read bandwidth from bench/gpu_report.py's results (decode is a read stream)."""
    return json.loads((RESULTS / "gpu_peaks.json").read_text())["bandwidth"]["read_gbs"]


# ---------- tables ----------

def _fmt(x, spec=".1f"):
    return "-" if x is None else format(x, spec)


def print_table(results: list[dict]):
    print("\n" + table_md(results))


def table_md(results: list[dict]) -> str:
    """Markdown table of result records (one per engine/mode/scenario)."""
    lines = ["| engine | scenario | TTFT p50 ms | TPOT ms | ITL p50/p90 ms | e2e ms | decode tok/s "
             "| total tok/s | SoL decode tok/s | % SoL |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s, sol = r["summary"], r["speed_of_light"]
        who = r["engine"] + (f" {r['mode']}" if r.get("mode") else "") + (f" [{r['tag']}]" if r.get("tag") else "")
        itl = f"{_fmt(s.get('itl_ms_p50'), '.2f')} / {_fmt(s.get('itl_ms_p90'), '.2f')}"
        pct_sol = r.get("pct_sol_decode") or r.get("pct_sol_total")
        lines.append(f"| {who} | {r['scenario']['name']} | {_fmt(s.get('ttft_ms_p50'))} "
                     f"| {_fmt(s.get('tpot_ms'), '.2f')} | {itl} | {_fmt(s.get('e2e_ms_p50') or s.get('e2e_ms'))} "
                     f"| {_fmt(s.get('decode_tok_s'))} | {_fmt(s.get('total_tok_s'))} "
                     f"| {_fmt(sol['decode_tok_s'])} | {_fmt(pct_sol)} |")
    return "\n".join(lines)


# ---------- result files ----------

def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def idle_gpu_util_pct(wait_s: float = 1.5) -> int | None:
    """GPU busy % caused by OTHER processes (on WSL: Windows apps), sampled while we are idle.
    nvidia-smi's utilization is the share of its last sample window (<= 1 s) in which any
    kernel ran, so after our own work is drained and wait_s has passed, it is the background."""
    try:
        import torch
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except ImportError:
        pass
    time.sleep(wait_s)
    out = _run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
    try:
        return int(out)
    except (TypeError, ValueError):
        return None


def environment() -> dict:
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total",
                     "--format=csv,noheader"]),
        # state that changes results: clocks / power cap / temperature drift, P-state
        "gpu_state": _run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.limit,power.draw,"
                           "temperature.gpu,pstate", "--format=csv,noheader"]),
        "torch": torch_versions(),
        "git": _run(["git", "-C", str(PROJECT), "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_run(["git", "-C", str(PROJECT), "status", "--porcelain", "--", "."])),
    }


def torch_versions() -> str:
    try:
        import torch
        return f"torch {torch.__version__} cuda {torch.version.cuda}"
    except ImportError:          # stdlib-only callers
        return ""


def history_row(name: str, record: dict) -> dict:
    """The compact line appended to results/history.jsonl for every scenario result."""
    return {"name": name, "time": record["env"]["time"], "git": record["env"]["git"],
            "engine": record["engine"], "mode": record.get("mode"), "tag": record.get("tag"),
            "model": record.get("model"), "quant": record.get("quant"),
            "scenario": record["scenario"]["name"], "summary": record["summary"],
            "pct_sol_decode": record.get("pct_sol_decode")}


def save_result(name: str, record: dict) -> Path:
    """results/<name>.json (latest run of that name) + one line in results/history.jsonl
    (every run ever, so bench/compare.py can plot progress across iterations)."""
    RESULTS.mkdir(exist_ok=True)
    record = {**record, "env": environment()}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(record, indent=2))
    if "scenario" in record and "summary" in record:
        with open(RESULTS / "history.jsonl", "a") as f:
            f.write(json.dumps(history_row(name, record)) + "\n")
    return path
