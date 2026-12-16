// Fused residual add + RMSNorm:  s = x + r  (the new residual),  out = rmsnorm(s) * w
//
// WHY
// In the model every add is immediately followed by a norm of its result:
//     x = add(x, attn_out);   h = rmsnorm(x, post_norm)
//     x = add(x, mlp_out);    h = rmsnorm(x, next layer's input_norm)
// Separately that is 2 launches, and s is written to memory by add and read straight back by
// rmsnorm. Fused, s stays in the block that computed it: one launch, one less read of s.
// It's the simplest example of "reducing memory traffic by changing how ops map to the GPU".
//
// TOY EXAMPLE (one row, D = 4, w = 1, eps ignored):
//     x = [1, 2, 3, 4]    r = [1, 0, -1, 0]
//     s = [2, 2, 2, 4]                           (written out: it's the residual for later layers)
//     mean(s^2) = (4 + 4 + 4 + 16) / 4 = 7,   rsqrt(7) = 0.378
//     out = s * 0.378 = [0.756, 0.756, 0.756, 1.512]
//
// Shapes: x, r [rows, D] bf16 (D = 2560 on Qwen3-4B), w [D]. Returns (s, out).
// Reference: engine/ops.py add_rmsnorm_torch. Test: tests/test_ops.py -k add_rmsnorm
// (s EXACT; out with the rmsnorm tolerance).
//
// =============================================================================================
// DEEP DIVE
// =============================================================================================
//
// MAPPING: one block (256 threads) per row, exactly like rmsnorm.cu. Thread t handles elements
// t, t+256, t+512, ... (D = 2560: 10 each). Neighbouring threads touch neighbouring elements, so
// every load and store is coalesced.
//
//   pass 1  s = bf16(x + r), store s, sum += s^2           (each thread, its own elements)
//   reduce  warp_sum -> 8 warp sums in shared -> warp 0 adds them -> inv = rsqrt(mean + eps)
//   pass 2  out = bf16(w * bf16(s * inv))                   (each thread, the SAME elements)
//
// ROUNDING, STEP BY STEP (why the test can demand s to be bit-exact):
//   - the reference computes s = x + r in bf16, i.e. float add then ONE rounding to bf16. We do
//     the same, so s is identical bit for bit. It has to be: s is the residual stream that every
//     later layer adds to, so a 1-bit difference here would propagate through the whole model.
//   - the norm squares the ROUNDED s (that's what rmsnorm sees in the reference), in fp32.
//   - rmsnorm_torch rounds twice: s * inv -> bf16, then w * that -> bf16. Same here.
//   The only remaining difference is the ORDER of the D additions in the sum of squares, which
//   can move inv by ~1 ulp of fp32 and occasionally flip the last bf16 bit of out: hence
//   assert_close for out.
//
// PASS 2 READS s BACK WITHOUT A BARRIER. Is that safe? Thread t wrote s_out[i] for exactly the
// indices i it reads now (same start, same stride), and a thread always sees its own writes.
// The __syncthreads inside the reduction is there for the shared array, not for s_out.
// The read hits in L1 or L2 (the row is 5 KB, written microseconds ago), not DRAM.
//
// WHAT FUSION SAVES (Qwen3-4B decode, batch 1):
//   2 fused calls per layer x 36 layers = 72 calls per token instead of 144 (add + rmsnorm):
//   72 fewer launches. Each launch costs ~5 us of GPU time in this regime (PLAN.md finding 2),
//   so that's up to ~0.35 ms per token, far more than the bytes saved (s is 5 KB per call:
//   72 x 5 KB = 0.37 MB per token, under 1 us of bandwidth). Small-model decode is bound by
//   kernel count, not bytes, and this kernel is the cleanest demonstration of that.
//
// WHAT v2 WOULD CHANGE: hold the row in registers between pass 1 and pass 2 (10 values per
// thread at D = 2560) instead of re-reading s; bf16x2 loads. Both are tiny wins here: the
// launch is the cost, not the work. The bigger win is fusing more (e.g. the norm into the next
// GEMV, which needs a different kernel design: all of x before the first output).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <tuple>
#include "common.cuh"

constexpr int NORM_THREADS = 256;

// one block per row, NORM_THREADS threads
__global__ void __launch_bounds__(NORM_THREADS)
add_rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ r,
                   const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ s_out,
                   __nv_bfloat16* __restrict__ out, int rows, int D, float eps) {
    const long long base = (long long)blockIdx.x * D;          // prefill: 2048 rows x 2560
    const __nv_bfloat16* xr = x + base;
    const __nv_bfloat16* rr = r + base;
    __nv_bfloat16* sr = s_out + base;
    __nv_bfloat16* orow = out + base;

    // ---- pass 1: residual add (rounded like the reference), store it, sum its squares --------
    float sumsq = 0.f;
    for (int i = threadIdx.x; i < D; i += NORM_THREADS) {
        const __nv_bfloat16 s = __float2bfloat16(__bfloat162float(xr[i]) + __bfloat162float(rr[i]));
        sr[i] = s;                                              // the new residual stream
        const float sf = __bfloat162float(s);                   // square the ROUNDED value
        sumsq = fmaf(sf, sf, sumsq);
    }

    // ---- block reduction: 256 partials -> 1, then inv = 1 / rms --------------------------------
    __shared__ float warp_sums[NORM_THREADS / 32];
    __shared__ float inv;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    sumsq = warp_sum(sumsq);
    if (lane == 0) warp_sums[warp] = sumsq;
    __syncthreads();
    if (warp == 0) {
        float t = lane < NORM_THREADS / 32 ? warp_sums[lane] : 0.f;
        t = warp_sum(t);
        if (lane == 0) inv = rsqrtf(t / D + eps);
    }
    __syncthreads();                                            // everyone needs inv
    const float k = inv;

    // ---- pass 2: normalize and scale, two roundings exactly like rmsnorm_torch -----------------
    for (int i = threadIdx.x; i < D; i += NORM_THREADS) {
        const float sf = __bfloat162float(sr[i]);               // my own write from pass 1
        const float normed = __bfloat162float(__float2bfloat16(sf * k));
        orow[i] = __float2bfloat16(__bfloat162float(w[i]) * normed);
    }
}

std::tuple<torch::Tensor, torch::Tensor> add_rmsnorm(torch::Tensor x, torch::Tensor r, torch::Tensor w, double eps) {
    for (auto* t : {&x, &r, &w})
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16, "add_rmsnorm: bf16 GPU tensors only");
    TORCH_CHECK(x.sizes() == r.sizes(), "add_rmsnorm: x and r must have the same shape");
    const int D = x.size(-1);
    TORCH_CHECK(w.dim() == 1 && w.size(0) == D, "add_rmsnorm: w must be [D]");

    auto xc = x.contiguous(), rc = r.contiguous(), wc = w.contiguous();
    auto s = torch::empty_like(xc), out = torch::empty_like(xc);
    const int rows = xc.numel() / D;
    if (rows == 0) return {s, out};

    auto bf = [](const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
    add_rmsnorm_kernel<<<rows, NORM_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf(xc), bf(rc), bf(wc), bf(s), bf(out), rows, D, (float)eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {s, out};
}
