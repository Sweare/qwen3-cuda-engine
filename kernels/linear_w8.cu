// INT8 weight-only GEMV: y[m, n] = scale[n] * sum_k x[m, k] * q[n, k]
//
// WHY (the research question in one kernel)
// Decode reads every weight once per token and does ONE multiply-add with it: about
// 1 FLOP per byte, while this GPU could do ~150 FLOP per byte before compute becomes the limit
// (70 TFLOPS / 470 GB/s). So spending extra instructions to make each weight SMALLER is almost
// free: int8 halves the bytes read, so the GEMV can be up to 2x faster even though every weight
// now needs a conversion int8 -> float and a multiply by a scale.
//
// FORMAT (engine/quant.py, quantize_w8): symmetric per output row.
//     q     int8 [N, K]     q[n, k] in -127 .. 127
//     scale fp16 [N]        w[n, k] ~ q[n, k] * scale[n]
//
// TOY EXAMPLE (N = 1, K = 3):
//     w = [0.50, -0.25, 0.10]   -> absmax 0.5, scale = 0.5 / 127 = 0.003937
//     q = round(w / scale) = [127, -64, 25]
//     x = [1, 2, 3]
//     y = scale * (127*1 + (-64)*2 + 25*3) = 0.003937 * 74 = 0.2913     (exact w.x = 0.30)
// Note the scale is the SAME for the whole row, so it moves out of the sum: one multiply per
// output instead of one per weight.
//
// Shapes: like linear.cu (decode, M <= 8 rows of x). Reference: engine/ops.py linear_w8_torch
// (dequantize to bf16, then cuBLAS). Test: tests/test_ops.py -k w8 (accuracy vs float64, like
// linear).
//
// =============================================================================================
// DEEP DIVE: WHAT CHANGES COMPARED TO linear.cu
// =============================================================================================
//
// The mapping is identical (read linear.cu's deep dive first): one warp per output n, lanes
// split the row into 16-byte chunks, up to 8 rows of x per warp, warp_sum at the end.
// Only the LOAD side changes:
//
//                     bytes per 16-B chunk   weights per chunk   x bytes needed per chunk
//     bf16 (linear)        16                     8                  16  (8 bf16)
//     int8 (this)          16                    16                  32  (16 bf16 = 2 loads)
//
// So per byte fetched from DRAM there are now twice as many weights to process. A warp's
// iteration still reads 512 contiguous bytes (coalesced), but that's 512 weights instead of 256.
//
// UNPACKING. A uint4 is 16 raw bytes. Reinterpreting it as int8_t[16] costs nothing (it's just
// how we name the register bytes); converting each int8 to float is one instruction (I2F).
//
// THE SCALE IS FACTORED OUT. w[n, k] * x[k] = scale[n] * q[n, k] * x[k], and scale[n] is the
// same for every k, so:   y = scale[n] * (sum_k q[n, k] * x[k])
// The loop works with raw integers-as-floats and the scale is applied ONCE in finish(). The
// reference does dequantize-then-matmul, which rounds every q * scale to bf16 first; we don't, so
// this kernel is actually closer to the float64 truth than the reference.
//
// IS THE EXTRA WORK REALLY FREE? (arithmetic per byte)
//   At 470 GB/s spread over 56 SMs at ~2.5 GHz, each SM receives ~3.4 bytes per clock. With int8
//   that's 3.4 weights/clock/SM, each needing 1 conversion + 1 FMA. An SM can do 128 FMAs and
//   16-64 conversions per clock, so compute stays well under its limit: the kernel should still
//   be bandwidth-bound, now with half the bytes. Your measurement decides if that's true.
//
// v2 OPTIMIZATIONS (implemented below, same stored format):
//   - FP32 magic-number int8 -> float conversion: XOR each byte with 0x80 (maps -128..127 to
//     0..255), OR into 0x4B000000 (2^23), and subtract 8388736.0f (2^23 + 128). Exact with zero I2F.
//   - 8-at-a-time unpacking (half a 16-byte chunk at a time) + specialized ROWS_CAP = 1 fast path
//     for batch-1 decode to halve register pressure.
//
// THINGS TO MEASURE AFTER IT PASSES
//   - profile_step --quant w8: gate/up/down GB/s counting the int8 bytes. Same % of 470 GB/s as
//     bf16? If lower, the kernel is no longer purely bandwidth-bound: instruction-bound.
//   - end-to-end TPOT bf16 vs w8 on 4B: is it close to 2x? Why not exactly? (Hint: attention,
//     norms, kernel count are NOT halved.)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "common.cuh"

// Exact float(signed int8) from an already-XORed (b ^ 0x80) byte in 0..255 without I2F.
static __device__ __forceinline__ float biased_i8_to_float(uint32_t u) {
    return __uint_as_float(u | 0x4B000000u) - 8388736.0f;
}

// grid = (ceil(N / GEMV_WARPS), ceil(M / ROWS_CAP)), block = GEMV_THREADS (see common.cuh).
template <int ROWS_CAP>
__global__ void __launch_bounds__(GEMV_THREADS)
linear_w8_kernel(const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ q,
                 const __half* __restrict__ scale, GemvOut out, int M, int N, int K) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n = blockIdx.x * GEMV_WARPS + warp;
    const int row0 = blockIdx.y * ROWS_CAP;
    const int rows = ROWS_CAP == 1 ? 1 : min(ROWS_CAP, M - row0);
    if (n >= N) return;

    const int8_t* qr = q + (long long)n * K;                    // row n: K bytes (bf16 was 2K)
    const __nv_bfloat16* xr = x + (long long)row0 * K;

    float acc[ROWS_CAP];
#pragma unroll
    for (int m = 0; m < ROWS_CAP; m++) acc[m] = 0.f;

    if (K % 16 == 0 && aligned16(q) && aligned16(x)) {
        // ---- fast path: one 16-byte load = 16 weights ----------------------------------------
        const int chunks = K / 16;
        for (int c = lane; c < chunks; c += 32) {
            const uint4 u = *reinterpret_cast<const uint4*>(qr + (long long)c * 16);
            // Flip the sign bit of all 16 signed bytes at once: [-128..127] -> [0..255].
            const uint32_t words[4] = {u.x ^ 0x80808080u, u.y ^ 0x80808080u,
                                       u.z ^ 0x80808080u, u.w ^ 0x80808080u};
            if constexpr (ROWS_CAP == 1) {
                const __nv_bfloat16* xp = xr + (long long)c * 16;
#pragma unroll
                for (int half_i = 0; half_i < 2; half_i++) {
                    float xf[8];
                    load_bf16x8(xp + half_i * 8, xf);
                    uint32_t w0 = words[2 * half_i], w1 = words[2 * half_i + 1];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        acc[0] = fmaf(xf[j], biased_i8_to_float(w0 & 0xFFu), acc[0]);
                        w0 >>= 8;
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        acc[0] = fmaf(xf[4 + j], biased_i8_to_float(w1 & 0xFFu), acc[0]);
                        w1 >>= 8;
                    }
                }
            } else {
#pragma unroll
                for (int half_i = 0; half_i < 2; half_i++) {
                    float wf[8];
                    uint32_t w0 = words[2 * half_i], w1 = words[2 * half_i + 1];
#pragma unroll
                    for (int j = 0; j < 4; j++) { wf[j] = biased_i8_to_float(w0 & 0xFFu); w0 >>= 8; }
#pragma unroll
                    for (int j = 0; j < 4; j++) { wf[4 + j] = biased_i8_to_float(w1 & 0xFFu); w1 >>= 8; }
#pragma unroll
                    for (int m = 0; m < ROWS_CAP; m++) {
                        if (m < rows) {
                            float xf[8];
                            load_bf16x8(xr + (long long)m * K + (long long)c * 16 + half_i * 8, xf);
#pragma unroll
                            for (int j = 0; j < 8; j++) acc[m] = fmaf(xf[j], wf[j], acc[m]);
                        }
                    }
                }
            }
        }
    } else {
        // ---- fallback: one weight per lane per iteration (32 consecutive bytes per warp) ------
        for (int k = lane; k < K; k += 32) {
            const float wk = (float)qr[k];
#pragma unroll
            for (int m = 0; m < ROWS_CAP; m++)
                if (m < rows) acc[m] = fmaf(__bfloat162float(xr[(long long)m * K + k]), wk, acc[m]);
        }
    }

    // The row's scale, applied once to the finished dot product (it was factored out of the sum).
    const float s = __half2float(scale[n]);
#pragma unroll
    for (int m = 0; m < ROWS_CAP; m++) {
        if (m < rows) {
            float total = warp_sum(acc[m]);
            if (lane == 0) gemv_store(out, row0 + m, n, total * s);
        }
    }
}

static std::vector<torch::Tensor> linear_w8_impl(torch::Tensor x, torch::Tensor q, torch::Tensor scale,
                                                 std::vector<int64_t> split) {
    TORCH_CHECK(x.is_cuda() && q.is_cuda() && scale.is_cuda(), "linear_w8: GPU tensors only");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "linear_w8: x must be bf16");
    TORCH_CHECK(q.scalar_type() == at::kChar && q.dim() == 2, "linear_w8: q must be int8 [N, K]");
    TORCH_CHECK(scale.scalar_type() == at::kHalf && scale.dim() == 1 && scale.size(0) == q.size(0),
                "linear_w8: scale must be fp16 [N]");
    const int N = q.size(0), K = q.size(1);
    TORCH_CHECK(x.size(-1) == K, "linear_w8: x [..., K] must match q [N, K]");

    auto xc = x.contiguous().view({-1, K}), qc = q.contiguous(), sc = scale.contiguous();
    const int M = xc.size(0);
    auto [outs, out] = gemv_outputs(x, N, split);
    if (M == 0) return outs;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto xp = reinterpret_cast<__nv_bfloat16*>(xc.data_ptr<at::BFloat16>());
    auto qp = qc.data_ptr<int8_t>();
    auto sp = reinterpret_cast<__half*>(sc.data_ptr<at::Half>());
    if (M == 1) {
        const dim3 grid((N + GEMV_WARPS - 1) / GEMV_WARPS, 1);
        linear_w8_kernel<1><<<grid, GEMV_THREADS, 0, stream>>>(xp, qp, sp, out, M, N, K);
    } else {
        const dim3 grid((N + GEMV_WARPS - 1) / GEMV_WARPS, (M + GEMV_MAX_ROWS - 1) / GEMV_MAX_ROWS);
        TORCH_CHECK(grid.y <= 65535, "linear_w8: too many rows for gridDim.y");
        linear_w8_kernel<GEMV_MAX_ROWS><<<grid, GEMV_THREADS, 0, stream>>>(xp, qp, sp, out, M, N, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return outs;
}

torch::Tensor linear_w8(torch::Tensor x, torch::Tensor q, torch::Tensor scale) {
    return linear_w8_impl(x, q, scale, {})[0];
}

std::vector<torch::Tensor> linear_w8_split(torch::Tensor x, torch::Tensor q, torch::Tensor scale,
                                           std::vector<int64_t> split) {
    return linear_w8_impl(x, q, scale, split);
}
