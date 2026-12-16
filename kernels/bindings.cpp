// Python bindings for every kernel in kernels/*.cu. The name given to m.def must match the
// op name in engine/ops.py: that's how --ops <name>=cuda finds the kernel.
#include <torch/extension.h>
#include <tuple>
#include <vector>
#include <pybind11/stl.h>

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps);
std::tuple<torch::Tensor, torch::Tensor> rope(torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin);
torch::Tensor add(torch::Tensor a, torch::Tensor b);
torch::Tensor silu_mul(torch::Tensor gate, torch::Tensor up);
torch::Tensor embedding(torch::Tensor ids, torch::Tensor table);
void kv_write(torch::Tensor k, torch::Tensor v, torch::Tensor k_cache, torch::Tensor v_cache, int64_t pos);
void kv_write(torch::Tensor k, torch::Tensor v, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor pos);
torch::Tensor linear(torch::Tensor x, torch::Tensor w);
torch::Tensor attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, int64_t pos);
torch::Tensor attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor pos);
torch::Tensor linear_w8(torch::Tensor x, torch::Tensor q, torch::Tensor scale);
torch::Tensor linear_w4(torch::Tensor x, torch::Tensor packed, torch::Tensor scale);
std::vector<torch::Tensor> linear_split(torch::Tensor x, torch::Tensor w, std::vector<int64_t> split);
std::vector<torch::Tensor> linear_w8_split(torch::Tensor x, torch::Tensor q, torch::Tensor scale, std::vector<int64_t> split);
std::vector<torch::Tensor> linear_w4_split(torch::Tensor x, torch::Tensor packed, torch::Tensor scale, std::vector<int64_t> split);
std::tuple<torch::Tensor, torch::Tensor> add_rmsnorm(torch::Tensor x, torch::Tensor r, torch::Tensor w, double eps);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm", &rmsnorm, "RMSNorm over the last dim (bf16)", py::arg("x"), py::arg("w"), py::arg("eps"));
    m.def("rope", &rope, "RoPE (rotate_half) on q and k in one launch (bf16)",
          py::arg("q"), py::arg("k"), py::arg("cos"), py::arg("sin"));
    m.def("add", &add, "Elementwise a + b (bf16)", py::arg("a"), py::arg("b"));
    m.def("silu_mul", &silu_mul, "silu(gate) * up (bf16)", py::arg("gate"), py::arg("up"));
    m.def("embedding", &embedding, "Row gather table[ids] (bf16 table, int64 ids)", py::arg("ids"), py::arg("table"));
    // kv_write and attention have two overloads: pos as a Python int (eager) or as an int64 GPU
    // tensor [1] (CUDA graph, read by the kernel at run time). pybind11 tries overloads in
    // order, so the Tensor one comes first: a tensor matches it, an int falls through to the next.
    using KvT = void (*)(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
    using KvI = void (*)(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t);
    m.def("kv_write", static_cast<KvT>(&kv_write), "Copy k, v [B,T,nkv,hd] into caches [B,nkv,S,hd] at pos (GPU tensor)",
          py::arg("k"), py::arg("v"), py::arg("k_cache"), py::arg("v_cache"), py::arg("pos"));
    m.def("kv_write", static_cast<KvI>(&kv_write), "Copy k, v [B,T,nkv,hd] into caches [B,nkv,S,hd] at pos (in place)",
          py::arg("k"), py::arg("v"), py::arg("k_cache"), py::arg("v_cache"), py::arg("pos"));
    m.def("linear", &linear, "GEMV y = x @ w.T for few rows of x (bf16)", py::arg("x"), py::arg("w"));
    using AttT = torch::Tensor (*)(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
    using AttI = torch::Tensor (*)(torch::Tensor, torch::Tensor, torch::Tensor, int64_t);
    m.def("attention", static_cast<AttT>(&attention), "Decode attention, pos as a GPU tensor (CUDA graph)",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("pos"));
    m.def("attention", static_cast<AttI>(&attention), "Decode attention, one new token, GQA (bf16)",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("pos"));
    m.def("linear_w8", &linear_w8, "INT8 weight-only GEMV, per-row fp16 scale", py::arg("x"), py::arg("q"), py::arg("scale"));
    m.def("linear_w4", &linear_w4, "INT4 weight-only GEMV, group-wise fp16 scales",
          py::arg("x"), py::arg("packed"), py::arg("scale"));
    // Fused weights (w_qkv, w_gate_up): one GEMV launch, 1-3 contiguous outputs of the given widths.
    // engine/ops.py linear(..., split=...) picks these; they share the backend switch of their op.
    m.def("linear_split", &linear_split, "GEMV with the output split into contiguous parts (fused weights)",
          py::arg("x"), py::arg("w"), py::arg("split"));
    m.def("linear_w8_split", &linear_w8_split, "INT8 GEMV, output split into contiguous parts",
          py::arg("x"), py::arg("q"), py::arg("scale"), py::arg("split"));
    m.def("linear_w4_split", &linear_w4_split, "INT4 GEMV, output split into contiguous parts",
          py::arg("x"), py::arg("packed"), py::arg("scale"), py::arg("split"));
    m.def("add_rmsnorm", &add_rmsnorm, "Fused residual add + RMSNorm, returns (x + r, norm)",
          py::arg("x"), py::arg("r"), py::arg("w"), py::arg("eps"));
}
