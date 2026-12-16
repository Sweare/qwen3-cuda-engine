// RoPE (rotate_half convention) on q and k in ONE launch.
//
// For each head vector x of length hd (h = hd / 2), with c = cos[t, i], s = sin[t, i]:
//     out[i]     = x[i]     * c - x[i + h] * s        i < h
//     out[i + h] = x[i + h] * c + x[i]     * s
// so element i only ever pairs with element i + h. Position t is the token's index within this
// step: the model already sliced cos/sin to positions pos .. pos + T - 1.
//
// Shapes (Qwen3-4B): q [B, T, 32, 128], k [B, T, 8, 128], cos/sin [T, 128], all bf16.
// Reference: engine/ops.py rope_torch. Test: tests/test_ops.py (EXACT equality, see below).
// Pattern: map (every pair is independent: no reduction, no shared memory, no __syncthreads).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <tuple>

// v1 launch: one thread per (head row, pair i). A "head row" is one head of one token:
// q has q_rows = B*T*nq of them, k has k_rows = B*T*nkv. Rows 0 .. q_rows-1 are q,
// rows q_rows .. q_rows+k_rows-1 are k. Total threads = (q_rows + k_rows) * hd/2.
__global__ void rope_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                            __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
                            const __nv_bfloat16* __restrict__ cos, const __nv_bfloat16* __restrict__ sin,
                            int q_rows, int k_rows, int nq, int nkv, int T, int hd) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long pairs = (long long)(q_rows + k_rows) * (hd / 2);
    if (idx >= pairs) return;

    // Pair index i changes fastest so neighbouring threads coalesce loads and stores.
    const long long row = idx / (hd / 2);
    const int i = (int)(idx % (hd / 2));

    const __nv_bfloat16* src;
    __nv_bfloat16* dst;
    int heads;
    long long local_row;

    if (row < q_rows) {
        src = q;   dst = q_out;   heads = nq;    local_row = row;
    } else {
        src = k;   dst = k_out;   heads = nkv;   local_row = row - q_rows;
    }
    const int t = (int)((local_row / heads) % T);

    const __nv_bfloat16* x   = src + local_row * hd;
    __nv_bfloat16*       out = dst + local_row * hd;
    const __nv_bfloat16* cs  = cos + (long long)t * hd;
    const __nv_bfloat16* sn  = sin + (long long)t * hd;

    float x1 = __bfloat162float(x[i]);
    float x2 = __bfloat162float(x[i + hd / 2]);
    float c  = __bfloat162float(cs[i]);
    float s  = __bfloat162float(sn[i]);

    // Round to bf16 after each product and after the sum to match PyTorch bitwise.
    float a  = __bfloat162float(__float2bfloat16(x1 * c));
    float b  = __bfloat162float(__float2bfloat16(-x2 * s));
    out[i] = __float2bfloat16(a + b);
    float a2 = __bfloat162float(__float2bfloat16(x2 * c));
    float b2 = __bfloat162float(__float2bfloat16(x1 * s));
    out[i + hd / 2] = __float2bfloat16(a2 + b2);
}

std::tuple<torch::Tensor, torch::Tensor> rope(torch::Tensor q, torch::Tensor k,
                                              torch::Tensor cos, torch::Tensor sin) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && cos.is_cuda() && sin.is_cuda(), "rope: GPU tensors only");
    for (auto* t : {&q, &k, &cos, &sin})
        TORCH_CHECK(t->scalar_type() == at::kBFloat16, "rope: bf16 only");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4, "rope: q, k must be [B, T, heads, head_dim]");
    const int B = q.size(0), T = q.size(1), nq = q.size(2), hd = q.size(3), nkv = k.size(2);
    TORCH_CHECK(k.size(0) == B && k.size(1) == T && k.size(3) == hd, "rope: q/k shape mismatch");
    TORCH_CHECK(hd % 2 == 0, "rope: head_dim must be even");
    TORCH_CHECK(cos.size(0) == T && cos.size(1) == hd && sin.sizes() == cos.sizes(), "rope: cos/sin must be [T, head_dim]");

    auto qc = q.contiguous(), kc = k.contiguous(), cc = cos.contiguous(), sc = sin.contiguous();
    auto q_out = torch::empty_like(qc), k_out = torch::empty_like(kc);
    const int q_rows = B * T * nq, k_rows = B * T * nkv;
    const long long pairs = (long long)(q_rows + k_rows) * (hd / 2);
    if (pairs == 0) return {q_out, k_out};

    const int threads = 256;
    const int blocks = (int)((pairs + threads - 1) / threads);
    auto bf = [](torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
    rope_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf(qc), bf(kc), bf(q_out), bf(k_out), bf(cc), bf(sc), q_rows, k_rows, nq, nkv, T, hd);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, k_out};
}
