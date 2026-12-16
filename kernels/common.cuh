// Small device helpers shared by the GEMV kernels (linear.cu, linear_w8.cu, linear_w4.cu).
//
// Everything here is `static __forceinline__`: each .cu file is compiled on its own, so every
// file gets its own inlined copy and nothing has to be linked across files.
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

// ---------------------------------------------------------------------------------------------
// Warp-level sum.
//
// The 32 threads of a warp run in lockstep and can read each other's registers with
// __shfl_down_sync (no shared memory, ~1 instruction). Halving the distance each round folds
// 32 values into 1 in log2(32) = 5 steps:
//
//     offset 16: lane 0 += lane 16, lane 1 += lane 17, ... lane 15 += lane 31
//     offset  8: lane 0 += lane 8,  ...                    lane 7  += lane 15
//     offset  4, 2, 1: ...                                 lane 0 now holds the total
//
// Only lane 0's result is the full sum (the other lanes hold partial garbage). Same function as
// in your rmsnorm.cu.
// ---------------------------------------------------------------------------------------------
static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

static __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    return v;
}

// ---------------------------------------------------------------------------------------------
// 16-byte vectorized loads.
//
// A global load instruction can move 1, 2, 4, 8 or 16 bytes per thread. Memory is fetched in
// 32-byte sectors either way, so with 2-byte loads a warp needs 4 instructions to move what one
// 16-byte load moves (32 threads x 16 B = 512 B = 16 sectors, all used). Fewer instructions per
// byte matters here because a GEMV does almost no math per byte: the instruction stream itself
// (load, convert, multiply) is what keeps the memory system busy or not.
//
// Requirement: the address must be a multiple of 16 bytes. Rows of K bf16 start at n * K * 2
// bytes, so that holds when K % 8 == 0 and the tensor's base pointer is 16-byte aligned
// (PyTorch allocations are 256-byte aligned; the wrappers check both and fall back to scalar
// loads otherwise).
// ---------------------------------------------------------------------------------------------

// 8 consecutive bf16 -> 8 floats. uint4 is just "16 bytes" (4 x uint32), nothing to do with int4.
static __device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* p, float f[8]) {
    uint4 u = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);   // 4 pairs
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float2 t = __bfloat1622float2(h[i]);       // converts both halves in one instruction
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

static __device__ __forceinline__ bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

// ---------------------------------------------------------------------------------------------
// GEMV launch shape, shared by linear / linear_w8 / linear_w4:
//
//   * one WARP computes one output column n (one row of the weight matrix): its 32 lanes split
//     the K dimension, each lane keeps a private partial sum, warp_sum folds them at the end.
//   * GEMV_WARPS warps per block -> a block covers GEMV_WARPS consecutive n.
//   * each warp handles up to GEMV_MAX_ROWS rows of x at once (decode batch): it reads every
//     weight ONCE and multiplies it with all those rows. With batch <= 8 the weights are read
//     exactly once per step, which is the whole point in a memory-bound op.
//
//   grid = (ceil(N / GEMV_WARPS), ceil(M / GEMV_MAX_ROWS)),  block = GEMV_THREADS
// ---------------------------------------------------------------------------------------------
constexpr int GEMV_MAX_ROWS = 8;
constexpr int GEMV_WARPS = 4;
constexpr int GEMV_THREADS = GEMV_WARPS * 32;

// Fold each row's 32 lane partials into one number and let lane 0 store it.
// `finish(m, total)` turns the raw dot product into the stored value (e.g. times a scale).
// `m < rows` is the same for every lane of the warp, so all 32 lanes still take part in every
// shuffle they reach (a shuffle with mask 0xffffffff needs all 32 lanes).
template <typename Finish>
static __device__ __forceinline__ void warp_reduce_rows_and_store(float (&acc)[GEMV_MAX_ROWS], int rows,
                                                                  Finish finish) {
#pragma unroll
    for (int m = 0; m < GEMV_MAX_ROWS; m++) {
        if (m < rows) {
            float total = warp_sum(acc[m]);
            if (threadIdx.x % 32 == 0) finish(m, total);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GEMV outputs, possibly SPLIT (fused weights).
//
// Fusing q/k/v (or gate/up) means one weight matrix with the rows of all of them stacked:
//
//     w_qkv = [ wq ]  rows 0    .. 4095        (Qwen3-4B)
//             [ wk ]  rows 4096 .. 5119
//             [ wv ]  rows 5120 .. 6143
//
// One GEMV over w_qkv computes all 6144 outputs in ONE launch instead of three. If it wrote one
// [M, 6144] tensor, q / k / v would be column slices of it: non-contiguous views, which the
// next kernels (rmsnorm, kv_write, silu_mul) would first copy back to contiguous memory,
// adding launches again. So lane 0 instead writes each output column into its own contiguous
// tensor: column n < end0 -> part 0, n < end1 -> part 1, else part 2.
// A plain (unsplit) linear is the same thing with one part.
//
// The fields are scalars, not arrays, on purpose: indexing an array kernel argument with a
// runtime index can force the compiler to copy it to local memory; selects on scalars can't.
// ---------------------------------------------------------------------------------------------
struct GemvOut {
    __nv_bfloat16 *ptr0, *ptr1, *ptr2;   // one contiguous [M, width] tensor per part
    int end0, end1;                      // part 0 = columns [0, end0), part 1 = [end0, end1)
    int w0, w1, w2;                      // widths (row length) of each part
};

static __device__ __forceinline__ void gemv_store(const GemvOut& o, int m, int n, float v) {
    __nv_bfloat16* p = o.ptr0;
    int w = o.w0, n0 = 0;
    if (n >= o.end0) { p = o.ptr1; w = o.w1; n0 = o.end0; }
    if (n >= o.end1) { p = o.ptr2; w = o.w2; n0 = o.end1; }
    p[(long long)m * w + (n - n0)] = __float2bfloat16(v);
}

#include <torch/extension.h>
#include <climits>
#include <vector>

// Host side: allocate the output tensor(s) [..., width] for x [..., K] and describe them.
// split empty -> one output of width N. Otherwise 1-3 widths that add up to N.
static std::pair<std::vector<torch::Tensor>, GemvOut> gemv_outputs(const torch::Tensor& x, int N,
                                                                    std::vector<int64_t> split) {
    if (split.empty()) split = {N};
    TORCH_CHECK(split.size() <= 3, "linear: at most 3 output parts");
    int64_t total = 0;
    for (auto s : split) { TORCH_CHECK(s > 0, "linear: split sizes must be positive"); total += s; }
    TORCH_CHECK(total == N, "linear: split sizes must add up to the number of weight rows");

    std::vector<torch::Tensor> outs;
    __nv_bfloat16* ptr[3] = {nullptr, nullptr, nullptr};
    int width[3] = {0, 0, 0};
    for (size_t p = 0; p < split.size(); p++) {
        auto sizes = x.sizes().vec();
        sizes.back() = split[p];
        outs.push_back(torch::empty(sizes, x.options()));
        ptr[p] = reinterpret_cast<__nv_bfloat16*>(outs.back().data_ptr<at::BFloat16>());
        width[p] = (int)split[p];
    }
    GemvOut o;
    o.ptr0 = ptr[0]; o.ptr1 = ptr[1]; o.ptr2 = ptr[2];
    o.w0 = width[0]; o.w1 = width[1]; o.w2 = width[2];
    o.end0 = split.size() > 1 ? width[0] : INT_MAX;                 // INT_MAX: part never chosen
    o.end1 = split.size() > 2 ? width[0] + width[1] : INT_MAX;
    return {outs, o};
}
