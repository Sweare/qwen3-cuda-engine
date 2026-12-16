// GEMV (decode linear layer): y[m, n] = sum_k x[m, k] * w[n, k]          (y = x @ w.T)
//
// WHAT IT DOES IN THE MODEL
// Every "linear" is a weight matrix times the token's vector: q, k, v, o projections, gate, up,
// down, and the LM head. In decode there is ONE token per sequence, so x is a single vector of
// K numbers and the work is N dot products, one per row of w:
//
//     w [N rows, K cols]          x [K]          y [N]
//     row 0: w00 w01 ... w0K  .   x0      ->    y0 = w00*x0 + w01*x1 + ... + w0K*xK
//     row 1: w10 w11 ... w1K  .   x1      ->    y1 = ...
//     ...                         ...
//
// Every weight is read exactly once per token and used for ONE multiply-add. That makes decode
// memory-bound: Qwen3-4B reads 8.04 GB of weights per token, and at 470 GB/s that alone is
// 17.1 ms. This op is 92% of decode GPU time, so its bandwidth decides the final speed.
//
// TOY EXAMPLE (N = 2 outputs, K = 3):
//     w = [ [1, 2, 3],          x = [1, 0, 2]
//           [0, 1, 1] ]
//     y = [ 1*1 + 2*0 + 3*2,  0*1 + 1*0 + 1*2 ] = [ 7, 2 ]
//
// SHAPES (Qwen3-4B, K -> N): q 2560->4096, k/v 2560->1024, o 4096->2560, gate/up 2560->9728,
// down 9728->2560, lm_head 2560->151936. x is [M, K] with M = rows (batch); this kernel is
// used for M <= 8 (engine/ops.py CUDA_WHEN), and cuBLAS takes larger M (prefill).
// Reference: engine/ops.py linear_torch (cuBLAS). Test: tests/test_ops.py -k linear
// (accuracy vs a float64 oracle: a sum of K products in a different order rounds differently).
//
// =============================================================================================
// DEEP DIVE: HOW THIS KERNEL MAPS THE WORK ONTO THE GPU
// =============================================================================================
//
// 1. WHO COMPUTES WHAT: one warp per output column n.
//
//    block 0                          block 1
//    ┌ warp 0 -> w row 0 -> y[:, 0]   ┌ warp 0 -> w row 4 -> y[:, 4]
//    │ warp 1 -> w row 1 -> y[:, 1]   │ ...
//    │ warp 2 -> w row 2 -> y[:, 2]
//    └ warp 3 -> w row 3 -> y[:, 3]
//
//    Inside a warp the 32 lanes split ONE weight row into 16-byte chunks (8 bf16), round robin:
//
//        w row n:  [chunk 0][chunk 1] ... [chunk 31][chunk 32][chunk 33] ...
//        lane:        0        1             31        0         1
//
//    In one loop iteration the 32 lanes read 32 neighbouring chunks = 512 contiguous bytes: a
//    perfectly COALESCED access (the memory system serves it with 16 full 32-byte sectors).
//    Each lane multiplies its 8 weights with the matching 8 numbers of x and adds them to its
//    private partial sum. At the end warp_sum (5 shuffles) folds the 32 partials into y[m, n].
//
//    Why a warp and not a whole block per output (like rmsnorm)? A warp can reduce with
//    shuffles alone: no shared memory, no __syncthreads, no idle threads waiting at a barrier.
//    K = 2560 is 320 chunks: 10 iterations per lane, enough work per warp to be efficient.
//
// 2. BATCH: several rows of x per warp (GEMV_MAX_ROWS = 8).
//    With M = 4 sequences in the batch, a naive kernel would launch 4x as many warps and read
//    every weight 4 times. Here each warp keeps acc[0..7], loads its 8 weights ONCE and uses them
//    for every row of x. The weights (MBs, from DRAM) are read once; the x rows (KBs) are
//    re-read by every warp, but they are tiny and stay in the L1/L2 caches.
//    This is the simplest form of "reuse a byte you already paid for" in the whole engine.
//
// 3. 16-BYTE LOADS (load_bf16x8 in common.cuh).
//    A 2-byte load per weight would need 4x more load instructions for the same bytes. A GEMV
//    does only 2 FLOPs per weight, so the instruction count, not the math, decides whether the
//    SM can keep enough loads in flight to saturate DRAM. Wide loads need 16-byte alignment, so
//    the vector path runs only when K % 8 == 0 and both base pointers are aligned (always true
//    for model weights); otherwise the scalar fallback below handles odd shapes (tests: K = 7).
//
// 4. IS THERE ENOUGH PARALLELISM TO SATURATE DRAM? (Little's law)
//    bytes in flight needed = bandwidth x latency ~ 470 GB/s x ~0.5 us ~ 235 KB for the whole
//    GPU, ~4 KB per SM. One warp-iteration has 512 B in flight; an SM holds up to 48 warps, so
//    ~24 KB in flight per SM when the grid is big enough. q proj (N = 4096) gives 1024 blocks =
//    18 blocks per SM: plenty. k/v proj (N = 1024) is only 256 blocks for 56 SMs, so those
//    calls are short and mostly launch overhead and ramp-up, which is why small layers never
//    reach peak bandwidth (see profile_step: the per-kernel floor ~5 us).
//
// 5. NUMERICS. Each lane accumulates ~K/32 products in fp32, then a tree of 32 in warp_sum: a
//    different order than cuBLAS, so the last bf16 bit can differ. The test therefore checks
//    "at most as far from the float64 truth as cuBLAS (x1.5)", not bit equality.
//
// WHAT v2 WOULD CHANGE (measure first, with profile_step / ncu):
//    - unroll the chunk loop 2-4x so each lane has several 16-byte loads in flight at once
//      (more bytes in flight per warp -> fewer warps needed to hide latency);
//    - for M = 8 and K = 9728 (down proj) the 8 x rows are 155 KB: bigger than L1, so every warp
//      re-reads them from L2. Staging x in shared memory once per block fixes that;
//    - split-K for tall-thin shapes (few N, big K) so more SMs have work;
//    - __ldcs / evict-first hints so streaming weights don't push x out of the cache.
//
// THINGS TO MEASURE AFTER IT PASSES
//    - gate (N = 9728, K = 2560) reads 9728 * 2560 * 2 B = 49.8 MB. Time it in profile_step:
//      GB/s = 49.8 MB / time. What % of the 470 GB/s you measured with bench/peaks?
//    - Same for k/v (5.2 MB): why is the % so much lower? (Hint: point 4 above.)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include "common.cuh"

// x: [M, K], w: [N, K], all bf16, row-major, contiguous. y: [M, N] split into 1-3 parts (out).
// grid = (ceil(N / GEMV_WARPS), ceil(M / GEMV_MAX_ROWS)), block = GEMV_THREADS.
// __launch_bounds__ tells the compiler the block size, so it can budget registers for it.
__global__ void __launch_bounds__(GEMV_THREADS)
linear_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
              GemvOut out, int M, int N, int K) {
    // ---- 1. who am I? -------------------------------------------------------------------------
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n = blockIdx.x * GEMV_WARPS + warp;                // my output column = my row of w
    const int row0 = blockIdx.y * GEMV_MAX_ROWS;                 // first row of x I handle
    const int rows = min(GEMV_MAX_ROWS, M - row0);               // how many (the last group may be short)
    // The last block can have warps past the end of w (N = 77 -> 20 blocks = 80 warps, 3 spare).
    // The whole warp leaves together, and nothing below waits at a __syncthreads, so it's safe.
    if (n >= N) return;

    // 64-bit offsets: lm_head has 151936 * 2560 = 389 M elements (fits int, but only just).
    const __nv_bfloat16* wr = w + (long long)n * K;
    const __nv_bfloat16* xr = x + (long long)row0 * K;

    // One partial sum per row of x, in registers. All indices into acc[] are compile-time
    // constants after unrolling, which is what lets the compiler keep the array in registers
    // (a runtime index would push it to slow "local" memory).
    float acc[GEMV_MAX_ROWS];
#pragma unroll
    for (int m = 0; m < GEMV_MAX_ROWS; m++) acc[m] = 0.f;

    if (K % 8 == 0 && aligned16(x) && aligned16(w)) {
        // ---- 2a. fast path: 16-byte chunks, lane c takes chunks c, c+32, c+64, ... -----------
        const int chunks = K / 8;
        for (int c = lane; c < chunks; c += 32) {
            float wf[8];
            load_bf16x8(wr + c * 8, wf);                         // 8 weights, read ONCE
#pragma unroll
            for (int m = 0; m < GEMV_MAX_ROWS; m++) {
                if (m < rows) {                                  // same for the whole warp: no divergence
                    float xf[8];
                    load_bf16x8(xr + (long long)m * K + c * 8, xf);  // x is small: comes from L1/L2
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[m] = fmaf(xf[i], wf[i], acc[m]);
                }
            }
        }
    } else {
        // ---- 2b. fallback: one element at a time, still coalesced (lane k reads element k) ----
        for (int k = lane; k < K; k += 32) {
            const float wk = __bfloat162float(wr[k]);
#pragma unroll
            for (int m = 0; m < GEMV_MAX_ROWS; m++)
                if (m < rows) acc[m] = fmaf(__bfloat162float(xr[(long long)m * K + k]), wk, acc[m]);
        }
    }

    // ---- 3. fold the 32 lanes, lane 0 writes y[row0 + m, n], rounded to bf16 once ------------
    // (into whichever output part column n belongs to: see GemvOut in common.cuh)
    warp_reduce_rows_and_store(acc, rows, [&](int m, float total) { gemv_store(out, row0 + m, n, total); });
}

// split: empty for one output [..., N]; else the widths of 1-3 outputs (fused weights, e.g.
// w_qkv with split {4096, 1024, 1024} returns q, k, v as three contiguous tensors).
static std::vector<torch::Tensor> linear_impl(torch::Tensor x, torch::Tensor w, std::vector<int64_t> split) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "linear: GPU tensors only");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "linear: bf16 only");
    TORCH_CHECK(w.dim() == 2 && x.size(-1) == w.size(1), "linear: x [..., K] and w [N, K] must share K");

    const int K = w.size(1), N = w.size(0);
    auto xc = x.contiguous().view({-1, K}), wc = w.contiguous();
    const int M = xc.size(0);
    auto [outs, out] = gemv_outputs(x, N, split);
    if (M == 0) return outs;

    const dim3 grid((N + GEMV_WARPS - 1) / GEMV_WARPS, (M + GEMV_MAX_ROWS - 1) / GEMV_MAX_ROWS);
    TORCH_CHECK(grid.y <= 65535, "linear: too many rows for gridDim.y");
    auto bf = [](const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
    linear_kernel<<<grid, GEMV_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(bf(xc), bf(wc), out, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return outs;
}

torch::Tensor linear(torch::Tensor x, torch::Tensor w) { return linear_impl(x, w, {})[0]; }

std::vector<torch::Tensor> linear_split(torch::Tensor x, torch::Tensor w, std::vector<int64_t> split) {
    return linear_impl(x, w, split);
}
