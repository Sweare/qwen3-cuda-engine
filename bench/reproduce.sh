#!/usr/bin/env bash
# Re-run every result in results/ from scratch, in a fixed order, with checks that would
# otherwise silently spoil the numbers. From project/:
#
#     bash bench/reproduce.sh            # everything (~3.5-4 h on an RTX 4070 SUPER)
#     QUICK=1 bash bench/reproduce.sh    # tests + chat scenario + layer sharing + 0.6B quality
#
# Every result file records git commit, dirty flag, GPU, driver, torch/CUDA, clocks, power and
# temperature (bench/metrics.py environment()), so numbers from different runs can be compared
# or rejected.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Nothing else on the GPU: Windows apps on WSL steal VRAM (8K prefill then spills to system
#    RAM) and launch bandwidth. Over the limit we stop; FORCE=1 runs anyway.
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "$used" -gt "${MAX_USED_MIB:-2500}" ] && [ -z "${FORCE:-}" ]; then
  echo "GPU already has ${used} MiB in use (limit ${MAX_USED_MIB:-2500}). Close GPU apps or set FORCE=1." >&2
  exit 1
fi
# Windows apps also steal memory BANDWIDTH without much VRAM (measured 2026-12-05: 32-42% GPU
# utilization with nothing of ours running made every kernel 15-25% slower). Median of 5 samples.
util=$(for i in 1 2 3 4 5; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1; sleep 1; done | sort -n | sed -n 3p)
if [ "$util" -gt "${MAX_IDLE_UTIL:-10}" ] && [ -z "${FORCE:-}" ]; then
  echo "GPU is ${util}% busy before we start (limit ${MAX_IDLE_UTIL:-10}%). Close GPU apps or set FORCE=1." >&2
  exit 1
fi
echo "GPU idle utilization before start: ${util}% (limit ${MAX_IDLE_UTIL:-10}%)" >&2
if [ -n "$(git status --porcelain -- .)" ]; then
  echo "warning: uncommitted changes; results will be marked git_dirty" >&2
fi

# 2. Correctness first: numbers from a wrong kernel are worthless.
uv run pytest tests -q

SC=all
[ -n "${QUICK:-}" ] && SC=chat
# smaller models: the scenarios the cross-model figures use
SC_SMALL=chat,long_context_decode,first_token
[ -n "${QUICK:-}" ] && SC_SMALL=chat
VLLM="uv run --isolated --no-project --python 3.12 --with vllm==0.32.0 python -m baselines.run_vllm"
# a fixed KV-cache size (1.2 GiB) so vLLM doesn't size it from VRAM Windows happens to leave free
VLLM_FLAGS="--kv-cache-memory-bytes 1288490189 --gpu-memory-utilization 0.85"

# 3. Hardware ceilings (bandwidth, TFLOPS, launch cost) that every speed-of-light number uses,
#    the L2 cliff, and the method checks (kernel error vs float64, attention vs SDPA).
if [ -z "${QUICK:-}" ]; then
  uv run python bench/gpu_report.py --out-dir results
  uv run python -m bench.l2_sweep
  uv run python -m bench.attention_sweep
  uv run python -m bench.accuracy
fi

# 4. End-to-end on the benchmark model (Qwen3-4B): the reference, each milestone, every format.
# the reference keeps transformers' weight layout (--no-fuse): "plain PyTorch"
uv run python -m bench.bench_e2e --ops all=torch --no-fuse --scenarios "$SC"
uv run python -m bench.bench_e2e --ops all=torch --no-fuse --graph --scenarios "$SC"
for ops in "rmsnorm=cuda,rope=cuda" "all=cuda"; do
  uv run python -m bench.bench_e2e --ops "$ops" --scenarios "$SC"
done
for q in w8 w4; do
  uv run python -m bench.bench_e2e --ops all=cuda --quant "$q" --scenarios "$SC"
done
# decode steps as CUDA graph replays (engine/graph.py)
for q in "" w8 w4 w4awq; do
  uv run python -m bench.bench_e2e --ops all=cuda --graph ${q:+--quant "$q"} --scenarios "$SC"
done
# ablation: what weight fusion alone buys, with everything else equal
uv run python -m bench.bench_e2e --ops all=cuda --no-fuse --graph --scenarios "$SC"

# 5. The smaller models: reference and the best configuration of each format.
if [ -z "${QUICK:-}" ]; then
  for m in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B; do
    uv run python -m bench.bench_e2e --model "$m" --ops all=torch --no-fuse --scenarios "$SC_SMALL"
    uv run python -m bench.bench_e2e --model "$m" --ops all=torch --no-fuse --graph --scenarios "$SC_SMALL"
    for q in "" w8 w4 w4awq; do
      uv run python -m bench.bench_e2e --model "$m" --ops all=cuda --graph ${q:+--quant "$q"} --scenarios "$SC_SMALL"
    done
  done
fi

# 6. vLLM on the same scenarios: bf16, and the official AWQ int4 checkpoint (Marlin kernels)
#    against our w4awq. SKIP_VLLM=1 keeps the existing vLLM results.
if [ -z "${SKIP_VLLM:-}" ]; then
  $VLLM --model Qwen/Qwen3-4B --scenarios "$SC" $VLLM_FLAGS
  if [ -z "${QUICK:-}" ]; then
    $VLLM --model Qwen/Qwen3-4B-AWQ --scenarios "$SC" $VLLM_FLAGS
    for m in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B; do
      $VLLM --model "$m" --scenarios "$SC_SMALL" $VLLM_FLAGS
    done
  fi
fi

# 7. Where the time goes (eager profile + CUDA-graph replay of the same step), per format,
#    and the cross-layer weight-sharing experiment on our kernels.
uv run python -m bench.profile_step --ops all=torch --no-fuse
for q in "" w8 w4 w4awq; do
  uv run python -m bench.profile_step --ops all=cuda ${q:+--quant "$q"}
done
uv run python -m bench.layer_sharing --ops all=cuda
uv run python -m bench.layer_sharing --ops all=cuda --quant w4 --models Qwen/Qwen3-1.7B,Qwen/Qwen3-4B

# 8. Quality of the compressed models (deterministic: only re-run with REDO_QUALITY=1 or when
#    a result is missing; ~15 min for 4B).
for m in 0.6B 1.7B 4B; do
  if [ -n "${REDO_QUALITY:-}" ] || [ ! -f "results/quality_Qwen3-$m.json" ]; then
    uv run python -m bench.quality --model "Qwen/Qwen3-$m" --quants none,w8,w4,w4awq ${QUICK:+--max-windows 40}
  fi
done

# 9. Charts, report, thesis figures.
uv run python -m bench.compare
uv run python -m bench.figures
echo "done: results/REPORT.md, results/figures/FIGURES.md"
