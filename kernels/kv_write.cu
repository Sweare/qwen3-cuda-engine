// KV-cache write: copy this step's k and v into the cache at positions pos .. pos+T-1.
//     k_cache[b, h, pos + t, d] = k[b, t, h, d]        (same for v)
//
// WHAT IT DOES IN THE MODEL
// Attention needs the keys and values of EVERY earlier token. Instead of recomputing them each
// step, the model keeps them in the KV cache and adds the new tokens' k and v at the end.
// The cache stores heads OUTSIDE positions ([B][head][position][d]), so each head's history is
// one contiguous block that attention can read in order. The new k arrives as [B][t][head][d].
// So this is a copy that also REORDERS the dimensions (t and head swap places).
//
// TOY EXAMPLE (B = 1, T = 2 new tokens, nkv = 2 heads, hd = 3, cache length S = 4, pos = 1):
//     k  (token, head): t0h0 = [a b c]  t0h1 = [d e f]  t1h0 = [g h i]  t1h1 = [j k l]
//     k_cache head 0:   position 0: [old]   1: [a b c]   2: [g h i]   3: [unused]
//     k_cache head 1:   position 0: [old]   1: [d e f]   2: [j k l]   3: [unused]
//     Positions outside pos .. pos+T-1 must stay exactly as they were.
//
// Shapes (Qwen3-4B): k, v [B, T, 8, 128]; k_cache, v_cache [B, 8, S, 128] (one layer's
// cache); all bf16. In place: nothing is returned.
// Reference: engine/ops.py kv_write_torch. Test: tests/test_ops.py -k kv_write (EXACT).
// Pattern: map with 4-D index math (RoPE needed 2-D; this is the general version).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// v1 launch: one thread per element of k (B*T*nkv*hd threads); each thread copies one k
// number AND the matching v number (same index, so k and v share one launch).
__global__ void kv_write_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                                __nv_bfloat16* __restrict__ k_cache, __nv_bfloat16* __restrict__ v_cache,
                                int B, int T, int nkv, int hd, int S, int pos,
                                const int64_t* __restrict__ pos_dev) {
    // CUDA GRAPH SUPPORT: a captured graph replays the exact launch it recorded, including the
    // VALUE of every int argument. A `pos` passed as an int would be frozen at its capture-time
    // value. So in graph mode the wrapper passes pos_dev, a pointer to a 1-element GPU tensor
    // that the host overwrites before every replay; the kernel reads the current value here.
    // (Eager calls pass pos_dev = nullptr and keep using the int.)
    if (pos_dev) pos = (int)pos_dev[0];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * nkv * hd) return;

    // Decode flat [B][T][nkv][hd] index -> (b, t, h, d), with d fastest for coalesced writes.
    int d = idx % hd;
    int rest = idx / hd;
    int h = rest % nkv;
    rest /= nkv;
    int t = rest % T;
    int b = rest / T;

    // Guard both bounds in graph mode (the host cannot validate GPU-side pos).
    if (pos + t < 0 || pos + t >= S) return;
    long long dst = ((long long)(b * nkv + h) * S + (pos + t)) * hd + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

static void kv_write_launch(torch::Tensor k, torch::Tensor v, torch::Tensor k_cache, torch::Tensor v_cache, int64_t pos,
                            const int64_t* pos_dev) {
    for (auto* t : {&k, &v, &k_cache, &v_cache}) {
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16, "kv_write: bf16 GPU tensors only");
        TORCH_CHECK(t->dim() == 4, "kv_write: 4-D tensors only");
    }
    TORCH_CHECK(k.sizes() == v.sizes(), "kv_write: k and v must have the same shape");
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes(), "kv_write: caches must have the same shape");
    // the cache is written in place, so it can't be silently copied to a contiguous tensor
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "kv_write: caches must be contiguous");
    const int B = k.size(0), T = k.size(1), nkv = k.size(2), hd = k.size(3), S = k_cache.size(2);
    TORCH_CHECK(k_cache.size(0) == B && k_cache.size(1) == nkv && k_cache.size(3) == hd,
                "kv_write: cache must be [B, nkv, S, hd] matching k [B, T, nkv, hd]");
    if (!pos_dev) TORCH_CHECK(pos >= 0 && pos + T <= S, "kv_write: pos + T exceeds the cache length");
    TORCH_CHECK(k.numel() <= INT_MAX, "kv_write: too many elements for int indexing");

    auto kc = k.contiguous(), vc = v.contiguous();
    const int n = kc.numel();
    if (n == 0) return;

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    auto bf = [](const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
    kv_write_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf(kc), bf(vc), bf(k_cache), bf(v_cache), B, T, nkv, hd, S, (int)pos, pos_dev);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// eager: pos is a Python int
void kv_write(torch::Tensor k, torch::Tensor v, torch::Tensor k_cache, torch::Tensor v_cache, int64_t pos) {
    kv_write_launch(k, v, k_cache, v_cache, pos, nullptr);
}

// CUDA graph: pos is an int64 GPU tensor [1], read by the kernel at run time
void kv_write(torch::Tensor k, torch::Tensor v, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor pos) {
    TORCH_CHECK(pos.is_cuda() && pos.scalar_type() == at::kLong && pos.numel() == 1, "kv_write: pos tensor must be int64 [1] on the GPU");
    kv_write_launch(k, v, k_cache, v_cache, 0, pos.data_ptr<int64_t>());
}
