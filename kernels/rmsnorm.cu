// RMSNorm: out[r, i] = bf16( w[i] * bf16( x[r, i] * rsqrt(mean_i(x[r, i]^2) + eps) ) )
//
// Used for the input/post-attention/final norms (D = 2560 on Qwen3-4B, 1 row per token)
// and for QK-norm (D = 128, one row per head: 32 rows/token for q, 8 for k).
// Reference: engine/ops.py rmsnorm_torch. Test: tests/test_ops.py. Pattern: row reduction.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

__device__ float warpReduce(float val){
    for(int offset=16;offset>0;offset/=2){
        val+= __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}
// v1 launch: one block per row, 256 threads per block (see the host wrapper below).
//
// x, out: [rows, D] row-major, contiguous. w: [D]. All bf16. Accumulate in fp32.
__global__ void rmsnorm_kernel(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int rows, int D, float eps) {
    // One block per row; 64-bit base offset avoids int32 overflow on large prefill tensors.
    const long long base = (long long)blockIdx.x * D;
    const __nv_bfloat16* xr = x + base;
    __nv_bfloat16* outr     = out + base;

    // Pass 1: coalesced stride by blockDim.x, accumulate sum of squares in fp32.
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum += v * v;
    }

    // Two-stage block reduction: warp shuffle -> shared warp_sums[8] -> warp 0 final shuffle.
    int warpId = threadIdx.x / 32;
    int laneId = threadIdx.x % 32;

    __shared__ float warp_sums[8];
    __shared__ float s_inv;

    float total = warpReduce(sum);
    if (laneId == 0) {
        warp_sums[warpId] = total;
    }
    __syncthreads();

    if (warpId == 0) {
        total = (laneId < 8) ? warp_sums[laneId] : 0.0f;
        total = warpReduce(total);
    }

    if (threadIdx.x == 0) {
        s_inv = rsqrtf(total / D + eps);
    }
    __syncthreads();

    // Pass 2: normalize and scale with the same two bf16 roundings as transformers' Qwen3RMSNorm.
    const float inv = s_inv;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xf = __bfloat162float(xr[i]);
        __nv_bfloat16 n = __float2bfloat16(xf * inv);
        outr[i] = __float2bfloat16(__bfloat162float(w[i]) * __bfloat162float(n));
    }
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "rmsnorm: tensors must be on the GPU");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
                "rmsnorm: bf16 only");
    const int D = x.size(-1);
    TORCH_CHECK(w.dim() == 1 && w.size(0) == D, "rmsnorm: weight must be [D]");

    auto xc = x.contiguous();      // the final norm gets a strided view (x[:, -1:])
    auto wc = w.contiguous();
    auto out = torch::empty_like(xc);
    const int rows = xc.numel() / D;
    if (rows == 0) return out;

    const int threads = 256;
    const int blocks = rows;       // one block per row
    auto stream = at::cuda::getCurrentCUDAStream();
    rmsnorm_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        rows, D, static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
