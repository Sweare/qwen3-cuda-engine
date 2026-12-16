// Residual add: out[j] = a[j] + b[j]
//
// WHAT IT DOES IN THE MODEL
// Every layer adds its result back onto the running hidden state ("residual stream"):
//     x = x + attention_output        x = x + mlp_output
// so each token's 2560 numbers pass through all 36 layers getting nudged, never replaced.
//
// TOY EXAMPLE (one token, hidden size 4):
//     a = x       = [ 1.5, -2.0, 0.25, 8.0 ]
//     b = mlp out = [ 0.5,  1.0, 0.25, -1.0 ]
//     out         = [ 2.0, -1.0, 0.5,  7.0 ]
//
// Shapes (Qwen3-4B): a, b, out [B, T, 2560] bf16, same shape. Treated as one flat array of n numbers.
// Reference: engine/ops.py add_torch. Test: tests/test_ops.py -k add (EXACT equality).
// Pattern: map, the simplest one: this is your vector add with bf16 instead of float.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// v1 launch: one thread per element, 256 threads per block.
__global__ void add_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                           __nv_bfloat16* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    // Add in fp32 and round once to bf16, matching PyTorch bitwise.
    float at = __bfloat162float(a[idx]);
    float bt = __bfloat162float(b[idx]);
    out[idx] = __float2bfloat16(at + bt);
}

torch::Tensor add(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "add: GPU tensors only");
    TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "add: bf16 only");
    TORCH_CHECK(a.sizes() == b.sizes(), "add: a and b must have the same shape");
    TORCH_CHECK(a.numel() <= INT_MAX, "add: too many elements for int indexing");

    auto ac = a.contiguous(), bc = b.contiguous();
    auto out = torch::empty_like(ac);
    const int n = ac.numel();
    if (n == 0) return out;

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    auto bf = [](const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
    add_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(bf(ac), bf(bc), bf(out), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
