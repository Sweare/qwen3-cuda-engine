// Embedding lookup: out[r, :] = table[ids[r], :]
//
// WHAT IT DOES IN THE MODEL
// The very first op. A token id (a number like 785 for " The") picks one ROW of the
// embedding table; that row (2560 numbers) becomes the token's starting hidden state.
// There's no math at all: it's a copy, but WHICH row to copy comes from another array.
// Reading through an index like this is called a "gather".
//
// TOY EXAMPLE (vocab 5, hidden 4):
//     table = [ [0.1, 0.2, 0.3, 0.4],     <- row 0
//               [1.1, 1.2, 1.3, 1.4],     <- row 1
//               [2.1, 2.2, 2.3, 2.4],     <- row 2
//               [3.1, 3.2, 3.3, 3.4],     <- row 3
//               [4.1, 4.2, 4.3, 4.4] ]    <- row 4
//     ids   = [3, 0, 3]                   (3 tokens)
//     out   = [ [3.1, 3.2, 3.3, 3.4],
//               [0.1, 0.2, 0.3, 0.4],
//               [3.1, 3.2, 3.3, 3.4] ]
//
// Shapes (Qwen3-4B): ids [B, T] int64, table [151936, 2560] bf16, out [B, T, 2560] bf16.
// Reference: engine/ops.py embedding_torch. Test: tests/test_ops.py -k embedding (EXACT).
// Pattern: map (one thread per OUTPUT number) with a gather on the read side.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

// v1 launch: one thread per output number: rows * H threads, 256 per block.
// rows = B * T (number of tokens), H = hidden size.
__global__ void embedding_kernel(const int64_t* __restrict__ ids, const __nv_bfloat16* __restrict__ table,
                                 __nv_bfloat16* __restrict__ out, int rows, int H, int V) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * H) return;

    int r = idx / H;
    int col = idx % H;
    long long tok = ids[r];
    if (tok < 0 || tok >= V) return;
    out[idx] = table[tok * H + col];
}

torch::Tensor embedding(torch::Tensor ids, torch::Tensor table) {
    TORCH_CHECK(ids.is_cuda() && table.is_cuda(), "embedding: GPU tensors only");
    TORCH_CHECK(ids.scalar_type() == at::kLong, "embedding: ids must be int64");
    TORCH_CHECK(table.scalar_type() == at::kBFloat16 && table.dim() == 2, "embedding: table must be bf16 [V, H]");
    TORCH_CHECK(ids.numel() * table.size(1) <= INT_MAX, "embedding: too many elements for int indexing");

    auto idc = ids.contiguous(), tc = table.contiguous();
    const int rows = idc.numel(), V = tc.size(0), H = tc.size(1);
    auto sizes = idc.sizes().vec();
    sizes.push_back(H);
    auto out = torch::empty(sizes, tc.options());
    if (rows == 0) return out;

    const int threads = 256;
    const int blocks = (int)(((long long)rows * H + threads - 1) / threads);
    embedding_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        idc.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16*>(tc.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), rows, H, V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
