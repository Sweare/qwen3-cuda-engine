// INT4 weight-only GEMV, group-wise scales: y[m, n] = sum_k x[m, k] * (nib[n, k] - 8) * scale[n, k / G]
//
// WHY
// Same argument as linear_w8.cu, pushed further: 4 bits per weight is 1/4 of bf16's bytes
// (plus 2 bytes of scale per 128 weights, ~3%). Qwen3-4B's layers go from 7.3 GB to ~1.9 GB, and
// one Qwen3-1.7B layer (24 MB) or nearly one 4B layer (48 MB) now fits in the 48 MB L2. The price is more
// work per weight: unpack a nibble, subtract 8, convert, multiply by the group's scale.
// Groups of G = 128 weights get their own scale: one outlier only hurts its own group, which is
// why int4 needs groups while int8 gets away with one scale per row.
//
// FORMAT (engine/quant.py, quantize_w4):
//     packed uint8 [N, K / 2]      byte j of row n: LOW nibble = k = 2j, HIGH nibble = k = 2j + 1
//     scale  fp16  [N, K / G]      nibble values 0 .. 15 mean q = nibble - 8 = -8 .. 7
//
// TOY EXAMPLE (one row, K = 4, one group, scale = 0.1):
//     packed bytes = [0x9A, 0x37]
//     byte 0 = 0x9A: low nibble 0xA = 10 -> q = 2  (k = 0);  high 0x9 = 9 -> q = 1  (k = 1)
//     byte 1 = 0x37: low nibble 0x7 = 7  -> q = -1 (k = 2);  high 0x3 = 3 -> q = -5 (k = 3)
//     w = 0.1 * [2, 1, -1, -5] = [0.2, 0.1, -0.1, -0.5]
//     x = [1, 1, 1, 1]  ->  y = -0.3
//
// Shapes: like linear.cu (decode, M <= 8). K must be a multiple of G (all Qwen3 K are).
// Reference: engine/ops.py linear_w4_torch (dequantize, then cuBLAS). Test: tests/test_ops.py -k w4.
//
// =============================================================================================
// DEEP DIVE
// =============================================================================================
//
// MAPPING: same as linear.cu / linear_w8.cu (one warp per output n, up to 8 x rows per warp).
// A 16-byte load now carries 32 weights:
//
//     uint4 = 4 x uint32 "words"; each word = 4 bytes; each byte = 2 weights
//
//     word 0 (u.x), little-endian:    bits 31..24  23..16  15..8   7..0
//                                     byte 3       byte 2  byte 1  byte 0
//     byte b:   bits 7..4 = high nibble -> weight 2b+1,   bits 3..0 = low nibble -> weight 2b
//
//     So inside a chunk, weight i comes from byte i/2 (low nibble if i is even, high if odd),
//     and byte i/2 sits in word (i/2)/4 at bit offset 8 * ((i/2) % 4).
//
// UNPACKING ONE BYTE (integer ops only, a few instructions):
//     lo = (byte & 0xF) - 8         0xF = 0b1111 keeps the lowest 4 bits
//     hi = (byte >> 4) - 8          shifting right by 4 drops the low nibble
// Then int -> float (exact for -8..7).
//
// GROUP SCALES. All 32 weights of a chunk lie in ONE group when G % 32 == 0 (G = 128: a group is
// 4 chunks). So, like w8, the scale is factored out, but per chunk instead of per row:
//     partial = sum_{i<32} x[i] * q[i]          (no scale inside the loop)
//     acc    += scale[group] * partial           (one extra FMA per 32 weights)
// The scale is 2 bytes per 128 weights: lanes of a warp read neighbouring chunks, which share
// groups, so these loads mostly hit in L1.
//
// THE COST SIDE OF "COMPUTE FOR BANDWIDTH"
// Per weight: ~1 AND or SHIFT, 1 SUB, 1 I2F conversion, 1 FMA, versus just 1 FMA (+ a cheap bf16
// convert) for bf16. At full bandwidth each SM receives ~3.4 bytes = ~6.8 int4 weights per clock,
// so ~30 integer/convert instructions per clock per SM: still under the SM's ~128 lanes per clock,
// but no longer "free" (the conversions in particular run at a reduced rate). This is the
// trade-off the thesis asks about, at instruction level. If w4 reaches a lower % of bandwidth
// than w8, this is the reason, and ncu's "issue slot" / pipe-utilization metrics will show it.
//
// v2 OPTIMIZATIONS (implemented below, same stored format, zero weight re-layout):
//   - FP32 magic-number dequantization: OR each 4-bit nibble v in 0..15 into 0x4B000000 (2^23,
//     where float32 ULP == 1.0) and subtract 8388616.0f (2^23 + 8). That gives exact float(v - 8)
//     using LOP3 + FADD on the full-rate FP32/INT32 pipes with ZERO slow I2F conversions.
//   - 8-at-a-time unpacking: instead of holding float wf[32] live across all 4 words (32 registers),
//     unpack one uint32_t word (8 nibbles) at a time and immediately consume it with load_bf16x8.
//   - Specialized M = 1 fast path (ROWS_CAP = 1): eliminates the 7 unused acc[1..7] accumulators
//     and runtime row branches for batch-1 decode, cutting register pressure so occupancy rises.
//
// THINGS TO MEASURE AFTER IT PASSES
//   - packed bytes / time per call vs linear_w8 and bf16: who reaches the highest % of 470 GB/s?
//   - TPOT on 1.7B / 4B: bf16 vs w8 vs w4, next to perplexity (bench/quality.py) and power (W).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "common.cuh"

// Exact float(nibble - 8) for nibble in 0..15 without I2F: 0x4B000000 == 2^23 == 8388608.0f.
static __device__ __forceinline__ float nibble_to_float(uint32_t nibble) {
    return __uint_as_float(nibble | 0x4B000000u) - 8388616.0f;
}

// grid = (ceil(N / GEMV_WARPS), ceil(M / ROWS_CAP)), block = GEMV_THREADS (see common.cuh).
// ROWS_CAP = 1 specializes the common batch-1 decode path (no acc[1..7], lower register pressure).
template <int ROWS_CAP>
__global__ void __launch_bounds__(GEMV_THREADS)
linear_w4_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ packed,
                 const __half* __restrict__ scale, GemvOut out,
                 int M, int N, int K, int G) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n = blockIdx.x * GEMV_WARPS + warp;
    const int row0 = blockIdx.y * ROWS_CAP;
    const int rows = ROWS_CAP == 1 ? 1 : min(ROWS_CAP, M - row0);
    if (n >= N) return;

    const uint8_t* pr = packed + (long long)n * (K / 2);        // row n: K/2 bytes
    const __half* sr = scale + (long long)n * (K / G);          // row n: K/G scales
    const __nv_bfloat16* xr = x + (long long)row0 * K;

    float acc[ROWS_CAP];
#pragma unroll
    for (int m = 0; m < ROWS_CAP; m++) acc[m] = 0.f;

    if (K % 32 == 0 && G % 32 == 0 && aligned16(packed) && aligned16(x)) {
        // ---- fast path: one 16-byte load = 32 weights, all in the same group -----------------
        const int chunks = K / 32;
        const int chunks_per_group = G / 32;
        for (int c = lane; c < chunks; c += 32) {
            const uint4 u = *reinterpret_cast<const uint4*>(pr + (long long)c * 16);
            const uint32_t words[4] = {u.x, u.y, u.z, u.w};
            const float s = __half2float(sr[c / chunks_per_group]);

            if constexpr (ROWS_CAP == 1) {
                const __nv_bfloat16* xp = xr + (long long)c * 32;
                float partial = 0.f;
#pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    float xf[8];
                    load_bf16x8(xp + wi * 8, xf);
                    uint32_t w = words[wi];
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        partial = fmaf(xf[j], nibble_to_float(w & 0xFu), partial);
                        w >>= 4;
                    }
                }
                acc[0] = fmaf(s, partial, acc[0]);               // the scale, once per 32 weights
            } else {
                float partial[ROWS_CAP];
#pragma unroll
                for (int m = 0; m < ROWS_CAP; m++) partial[m] = 0.f;

                // Unpack 8 weights at a time (1 uint32_t word) so wf needs only 8 registers.
#pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    uint32_t w = words[wi];
                    float wf[8];
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        wf[j] = nibble_to_float(w & 0xFu);
                        w >>= 4;
                    }
#pragma unroll
                    for (int m = 0; m < ROWS_CAP; m++) {
                        if (m < rows) {
                            float xf[8];
                            load_bf16x8(xr + (long long)m * K + (long long)c * 32 + wi * 8, xf);
#pragma unroll
                            for (int j = 0; j < 8; j++) partial[m] = fmaf(xf[j], wf[j], partial[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < ROWS_CAP; m++) {
                    if (m < rows) acc[m] = fmaf(s, partial[m], acc[m]);
                }
            }
        }
    } else {
        // ---- fallback: one byte (two weights) per lane per iteration -------------------------
        for (int j = lane; j < K / 2; j += 32) {
            const uint32_t byte = pr[j];
            const float s = __half2float(sr[(2 * j) / G]);       // k = 2j and 2j+1: same group (G even)
            const float lo = nibble_to_float(byte & 0xFu) * s;
            const float hi = nibble_to_float(byte >> 4) * s;
#pragma unroll
            for (int m = 0; m < ROWS_CAP; m++) {
                if (m < rows) {
                    const __nv_bfloat16* xp = xr + (long long)m * K + 2 * j;
                    acc[m] = fmaf(__bfloat162float(xp[0]), lo, acc[m]);
                    acc[m] = fmaf(__bfloat162float(xp[1]), hi, acc[m]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < ROWS_CAP; m++) {
        if (m < rows) {
            float total = warp_sum(acc[m]);
            if (lane == 0) gemv_store(out, row0 + m, n, total);
        }
    }
}

static std::vector<torch::Tensor> linear_w4_impl(torch::Tensor x, torch::Tensor packed, torch::Tensor scale,
                                                 std::vector<int64_t> split) {
    TORCH_CHECK(x.is_cuda() && packed.is_cuda() && scale.is_cuda(), "linear_w4: GPU tensors only");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "linear_w4: x must be bf16");
    TORCH_CHECK(packed.scalar_type() == at::kByte && packed.dim() == 2, "linear_w4: packed must be uint8 [N, K/2]");
    TORCH_CHECK(scale.scalar_type() == at::kHalf && scale.dim() == 2 && scale.size(0) == packed.size(0),
                "linear_w4: scale must be fp16 [N, K/G]");
    const int N = packed.size(0), K = 2 * packed.size(1);
    TORCH_CHECK(K % scale.size(1) == 0, "linear_w4: K must be a multiple of the number of groups");
    const int G = K / scale.size(1);
    TORCH_CHECK(G % 2 == 0, "linear_w4: group size must be even");
    TORCH_CHECK(x.size(-1) == K, "linear_w4: x [..., K] must match packed [N, K/2]");

    auto xc = x.contiguous().view({-1, K}), pc = packed.contiguous(), sc = scale.contiguous();
    const int M = xc.size(0);
    auto [outs, out] = gemv_outputs(x, N, split);
    if (M == 0) return outs;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto xp = reinterpret_cast<__nv_bfloat16*>(xc.data_ptr<at::BFloat16>());
    auto pp = pc.data_ptr<uint8_t>();
    auto sp = reinterpret_cast<__half*>(sc.data_ptr<at::Half>());
    if (M == 1) {
        const dim3 grid((N + GEMV_WARPS - 1) / GEMV_WARPS, 1);
        linear_w4_kernel<1><<<grid, GEMV_THREADS, 0, stream>>>(xp, pp, sp, out, M, N, K, G);
    } else {
        const dim3 grid((N + GEMV_WARPS - 1) / GEMV_WARPS, (M + GEMV_MAX_ROWS - 1) / GEMV_MAX_ROWS);
        TORCH_CHECK(grid.y <= 65535, "linear_w4: too many rows for gridDim.y");
        linear_w4_kernel<GEMV_MAX_ROWS><<<grid, GEMV_THREADS, 0, stream>>>(xp, pp, sp, out, M, N, K, G);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return outs;
}

torch::Tensor linear_w4(torch::Tensor x, torch::Tensor packed, torch::Tensor scale) {
    return linear_w4_impl(x, packed, scale, {})[0];
}

std::vector<torch::Tensor> linear_w4_split(torch::Tensor x, torch::Tensor packed, torch::Tensor scale,
                                           std::vector<int64_t> split) {
    return linear_w4_impl(x, packed, scale, split);
}
