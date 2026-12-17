# qwen3-cuda-engine

Standalone Qwen3 inference engine (`0.6B`, `1.7B`, `4B`) built from scratch with **11 custom CUDA kernel files** (`BF16`, per-channel `INT8`, group-128 `INT4` + offline `AWQ`), static CUDA Graph decode capture, Split-K half-warp decode attention, and a full hardware-first benchmark suite against PyTorch and **vLLM 0.32**.

All benchmarks below were measured on an **NVIDIA GeForce RTX 4070 SUPER** (Ada Lovelace `sm_89`, 56 SMs, 12 GB GDDR6X, 48 MB L2, measured sustained DRAM read bandwidth **476.8 GB/s**, BF16 peak **72.3 TFLOPS**, ridge point **152 FLOP/byte**).

---

## Headline Results (Qwen3-4B)

Median of 5 idle runs (`chat`: 128-token prompt, 256 generated tokens, batch 1; speed-of-light % uses the measured **476.8 GB/s** DRAM ceiling):

| Engine / Precision | Weight Size | B=1 Decode | % of SoL (477 GB/s) | 8K Context TPOT | B=32 Throughput | Energy | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager (BF16) | 8.04 GB | 23.1 tok/s | 39.2% | — | — | 4.77 J/tok | 13.66 |
| PyTorch + CUDA graph (BF16) | 8.04 GB | 48.1 tok/s | 81.6% | 34.3 ms | 906 tok/s | 3.59 J/tok | 13.66 |
| vLLM 0.32 (BF16) | 8.04 GB | 53.0 tok/s | 89.9% | 21.7 ms | 1,226 tok/s | 3.41 J/tok | 13.66 |
| **This engine (BF16)** | **8.04 GB** | **54.5 tok/s** | **92.4%** | **22.7 ms** | **1,220 tok/s** | **3.02 J/tok** | **13.66** |
| **This engine (INT8)** | **4.41 GB** | **95.8 tok/s** | **89.4%** | — | — | **2.01 J/tok** | **13.70** |
| vLLM 0.32 (INT4 AWQ / Marlin) | 2.65 GB | 136.8 tok/s | 77.2% | 10.0 ms | **2,277 tok/s** | **1.23 J/tok** | — |
| **This engine (INT4 AWQ)** | **2.65 GB** | **145.7 tok/s** | **82.2%** | **9.4 ms** | 489 tok/s | 1.66 J/tok | **14.35** |

### Key Findings
- **Batch-1 decode:** Reaches **92.4%** of measured DRAM bandwidth in BF16 (`54.5` vs `53.0 tok/s` vLLM) and **145.7 tok/s** in pure INT4 AWQ decode (**+6.5%** faster than vLLM 0.32's Marlin kernel at batch 1; end-to-end throughput including prefill is `111` vs `136 tok/s` because INT4 prefill currently unpacks weights to BF16). Across `0.6B / 1.7B / 4B`, INT4 AWQ runs at **502 / 269 / 145.7 tok/s**.
- **Branchless INT4 dequantization (`linear_w4.cu`):** Replaces integer-to-float (`I2F`) nibble unpacking with IEEE-754 bit manipulation (`as_float(0x4B000000u | q) - (2^23 + 8)`), reaching **457–479 GB/s** on large projections.
- **Split-K half-warp decode attention (`attention.cu`):** 256-token splits across all 56 SMs + 16-lane half-warp `uint4` loads for `hd=128` (4 keys in flight per half-warp) reaches **449 GB/s** at 8K context (**5% faster than PyTorch SDPA** under cold L2, **2.2× faster** at 128 tokens).
- **Speed vs. quality Pareto rule:** Qwen3-4B INT4 AWQ (`145.7 tok/s`, `2.65 GB`, WikiText-2 PPL `14.35`) strictly dominates Qwen3-1.7B BF16 (`121 tok/s`, `3.44 GB`, PPL `16.72`) on speed, VRAM, energy, and accuracy.
- **48 MB L2 layer-sharing cliff:** Redirecting all decoder layers to layer 0 confirms zero gain (`1.00×`) when a layer far exceeds the 48 MB L2 cache (`1.7B BF16` 96 MiB, `4B BF16` 192.5 MiB), direct cache reuse when layers fit inside L2 (`0.6B BF16` 30 MiB: **1.73×**, `1.7B INT4` 24.8 MiB: **1.30×**), and partial L2 cache reuse at `4B INT4` (49.6 MiB: **1.31×**).
- **Honest scaling limits:** At batch sizes 16–32, the CUDA-core INT4 GEMV plateaus at **489 tok/s**, while vLLM's tensor-core Marlin kernel scales to **2,277 tok/s** and uses less INT4 energy (`1.23` vs `1.66 J/tok`). At 8K context, the unquantized BF16 KV cache (`1.13 GiB` / `1.21 GB`) adds ~2.7 ms/step.

![Optimization Ladder](results/figures/fig07_optimization_ladder.png)
![Speed vs Quality](results/figures/fig18_speed_quality.png)
![L2 Layer Sharing](results/figures/fig20_layer_sharing.png)

---

## Custom CUDA Kernels (`kernels/`)

| File | Role | Key Implementation Detail |
|---|---|---|
| `linear.cu` | BF16 GEMV | 1 warp/row, 16-byte `uint4` coalesced loads, hybrid dispatch to cuBLAS for `M > 8` |
| `linear_w8.cu` | INT8 GEMV | Per-channel INT8 → FP32 in registers (`0x4B000000` bit math) |
| `linear_w4.cu` | INT4 GEMV | Group-128 INT4, 8 nibbles/word, branchless `0x4B000000` unpacking, `ROWS_CAP=1` batch-1 template |
| `attention.cu` | Decode Attention | Split-K (256-token chunks) + 16-lane half-warp `hd128` kernel + exact `t / total` merge |
| `rmsnorm.cu` | RMSNorm / QK-Norm | Single-pass warp variance reduction |
| `add_rmsnorm.cu` | Fused Residual + Norm | Fuses `x += r` and RMSNorm in one memory pass |
| `rope.cu` | Rotary Embedding | In-place rotation reading sequence position from GPU `pos_buf` |
| `kv_write.cu` | KV-Cache Append | Writes new `K, V` at GPU-resident `pos_buf` (CUDA-graph compatible) |
| `silu_mul.cu` | SwiGLU MLP | Fuses `SiLU(gate) * up` in one pass |
| `add.cu` | Residual Add | Vectorized BF16 elementwise addition |
| `embedding.cu` | Token Lookup | Fetches embedding row using device token index |

Every kernel is validated against a `float64` oracle (`bench/accuracy.py`) and a **119-test** `pytest` suite (`tests/`), achieving 31–39% lower mean numerical error than PyTorch's BF16-rounded intermediates on quantized linear and attention ops, with `32/32` greedy token agreement on 7 of 9 model/precision configurations and `30/32` on 4B BF16/INT8 (both differences occurring only on BF16 rounding near-ties).

---

## Quickstart

Requires Python 3.11+, a CUDA-capable NVIDIA GPU (tested on CUDA 13.4 / `nvcc` 13.2, PyTorch 2.15), and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Run the full 119-test correctness & numerical accuracy suite
uv run pytest tests -q

# 3. Generate text with custom CUDA kernels + CUDA Graph + INT4 AWQ
uv run python -m engine.generate \
  --model Qwen/Qwen3-4B \
  --ops all=cuda --quant w4awq --graph \
  --prompt "Explain why single-token LLM decode is memory-bandwidth bound."
```

### Reproducing Benchmarks & Figures

```bash
# Hardware ceilings (DRAM BW, L2 cliff, TFLOPS, launch latency)
uv run python bench/gpu_report.py --out-dir results
uv run python -m bench.l2_sweep

# End-to-end benchmarks (per-op backend toggle via --ops)
uv run python -m bench.bench_e2e --ops all=cuda --quant w4awq --graph --scenarios chat

# Per-operator breakdown, kernel accuracy vs float64, cold-L2 attention, L2 layer sharing
uv run python -m bench.profile_step --ops all=cuda
uv run python -m bench.accuracy
uv run python -m bench.attention_sweep
uv run python -m bench.layer_sharing

# Regenerate all 24 plots and CSV tables in results/figures/
uv run python -m bench.figures

# Full reproduction pipeline (add --no-vllm to skip the vLLM baseline)
bash bench/reproduce.sh --no-vllm
```

To run the vLLM baseline in an isolated environment:

```bash
uv run --isolated --no-project --python 3.12 --with vllm==0.32.0 \
  python -m baselines.run_vllm --mode both \
  --kv-cache-memory-bytes 1288490189 --gpu-memory-utilization 0.85
```

---

## Repository Layout

```text
.
├── kernels/          # 11 custom CUDA kernel files + common.cuh + pybind11 bindings.cpp
├── engine/           # Qwen3 loader, hybrid op dispatcher, CUDA graph capture, offline AWQ
├── bench/            # Hardware microbenchmarks, E2E benchmarks, accuracy, quality, plotting
├── baselines/        # vLLM 0.32 offline & streaming-server benchmark runner
├── tests/            # 119 unit, fusion, CUDA-graph, AWQ, and end-to-end correctness tests
├── results/          # Measured JSONs, summary reports, and 24 PNG/PDF figures + CSV tables
├── conftest.py
├── pyproject.toml
└── uv.lock
```
