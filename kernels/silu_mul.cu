// SwiGLU activation: out[j] = silu(gate[j]) * up[j],   silu(x) = x / (1 + e^(-x))
//
// WHAT IT DOES IN THE MODEL
// The MLP of every layer is:
//     gate = h @ W_gate      up = h @ W_up         (2560 -> 9728 numbers each)
//     m    = silu(gate) * up                        <- this kernel
//     out  = m @ W_down                             (9728 -> 2560)
// silu is a smooth "gate": big positive x passes through (silu(3) ~ 2.86), big negative x
// is squashed to ~0 (silu(-5) ~ -0.03). Multiplying by `up` lets the gate decide, number by
// number, how much of `up` gets through.
//
// TOY EXAMPLE (4 numbers):
//     gate        = [ -2.0,   0.0,  1.0,   3.0  ]
//     silu(gate)  = [ -0.238, 0.0,  0.731, 2.858 ]
//     up          = [  1.0,   2.0,  2.0,   0.5  ]
//     out         = [ -0.238, 0.0,  1.462, 1.429 ]
//
// Shapes (Qwen3-4B): gate, up, out [B, T, 9728] bf16. Treated as one flat array of n numbers.
// Reference: engine/ops.py silu_mul_torch = F.silu(gate) * up. Test: tests/test_ops.py -k silu
// (EXACT equality, including a test over every possible bf16 gate value).
// Pattern: map.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// v1 launch: one thread per element, 256 threads per block.
__global__ void silu_mul_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                __nv_bfloat16* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    // Use accurate expf and match PyTorch's two bf16 roundings (F.silu then multiply).
    float s = g / (1.0f + expf(-g));
    __nv_bfloat16 s_bf = __float2bfloat16(s);
    out[idx] = __float2bfloat16(__bfloat162float(s_bf) * u);
}

torch::Tensor silu_mul(torch::Tensor gate, torch::Tensor up) {
    TORCH_CHECK(gate.is_cuda() && up.is_cuda(), "silu_mul: GPU tensors only");
    TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && up.scalar_type() == at::kBFloat16, "silu_mul: bf16 only");
    TORCH_CHECK(gate.sizes() == up.sizes(), "silu_mul: gate and up must have the same shape");
    TORCH_CHECK(gate.numel() <= INT_MAX, "silu_mul: too many elements for int indexing");

    auto gc = gate.contiguous(), uc = up.contiguous();
    auto out = torch::empty_like(gc);
    const int n = gc.numel();
    if (n == 0) return out;

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    auto bf = [](const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
    silu_mul_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(bf(gc), bf(uc), bf(out), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
