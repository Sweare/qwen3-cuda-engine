"""Each CUDA kernel vs its PyTorch reference in engine/ops.py.

    uv run pytest tests/test_ops.py -v              (from project/)
    uv run pytest tests/test_ops.py -k rmsnorm

Shapes: the real Qwen3-4B call sites (decode and prefill) plus awkward ones.
Tolerance: torch.testing's BF16 default (rtol 1.6e-2, about 1 bf16 ulp). A kernel that sums in a
different order than PyTorch may round a value to the neighbouring bf16; anything bigger is a bug.
"""
import pytest
import torch

from engine import cuda_ext, ops

DEV = "cuda"


def kernel(name):
    impl = cuda_ext.get(name)
    if impl is None:
        pytest.skip(f"no CUDA kernel for {name} yet")
    return impl


# ---------- rmsnorm ----------

RMSNORM_SHAPES = [
    # (x shape, note)
    ((1, 1, 2560), "decode: input/post/final norm"),
    ((1, 1, 32, 128), "decode: q_norm"),
    ((1, 1, 8, 128), "decode: k_norm"),
    ((1, 2048, 2560), "prefill 2048: input/post norm"),
    ((1, 2048, 32, 128), "prefill 2048: q_norm"),
    ((32, 1, 2560), "decode batch 32"),
    ((3, 7, 1000), "D not a multiple of 32 / 8"),
    ((5, 129), "D = 129"),
    ((1, 3), "D smaller than a warp"),
    ((1, 8192), "D larger than the block"),
]


@pytest.mark.parametrize("shape,note", RMSNORM_SHAPES, ids=[n for _, n in RMSNORM_SHAPES])
def test_rmsnorm_matches_reference(shape, note):
    impl = kernel("rmsnorm")
    g = torch.Generator(device=DEV).manual_seed(0)
    x = torch.randn(shape, generator=g, device=DEV).mul(3).to(torch.bfloat16)
    w = (1 + 0.5 * torch.randn(shape[-1], generator=g, device=DEV)).to(torch.bfloat16)
    ref = ops.rmsnorm_torch(x, w, 1e-6)
    got = impl(x, w, 1e-6)
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, ref)


def test_rmsnorm_strided_input():
    """The final norm gets x[:, -1:], a non-contiguous view."""
    impl = kernel("rmsnorm")
    x = torch.randn(2, 5, 2560, device=DEV).to(torch.bfloat16)[:, -1:]
    w = torch.randn(2560, device=DEV).to(torch.bfloat16)
    torch.testing.assert_close(impl(x, w, 1e-6), ops.rmsnorm_torch(x, w, 1e-6))


def test_rmsnorm_real_weights():
    """Real Qwen3-0.6B norm weights and a real hidden state scale (activations reach ~100s)."""
    impl = kernel("rmsnorm")
    from engine.model import Qwen3Model
    m = Qwen3Model.from_pretrained("Qwen/Qwen3-0.6B")
    x = (torch.randn(4, 1024, device=DEV) * 40).to(torch.bfloat16)
    for w in (m.w.layers[0].input_norm, m.w.layers[10].post_norm, m.w.final_norm):
        torch.testing.assert_close(impl(x, w, 1e-6), ops.rmsnorm_torch(x, w, 1e-6))
    q = torch.randn(4, 16, 128, device=DEV).to(torch.bfloat16)
    w = m.w.layers[0].q_norm
    torch.testing.assert_close(impl(q, w, 1e-6), ops.rmsnorm_torch(q, w, 1e-6))


# ---------- rope ----------

ROPE_SHAPES = [
    # (B, T, nq, nkv, hd, start position, note)
    (1, 1, 32, 8, 128, 127, "decode at position 127"),
    (1, 1, 32, 8, 128, 8191, "decode at position 8191"),
    (32, 1, 32, 8, 128, 127, "decode batch 32"),
    (1, 2048, 32, 8, 128, 0, "prefill 2048"),
    (2, 7, 32, 8, 128, 0, "prefill batch 2, 7 tokens"),
    (1, 5, 16, 8, 128, 3, "0.6B head counts"),
    (1, 3, 4, 4, 64, 0, "head_dim 64, no GQA"),
    (1, 1, 1, 1, 2, 0, "smallest: one pair"),
]


@pytest.mark.parametrize("B,T,nq,nkv,hd,pos,note", ROPE_SHAPES, ids=[s[-1] for s in ROPE_SHAPES])
def test_rope_exact(B, T, nq, nkv, hd, pos, note):
    """Bitwise equal: RoPE has no reduction, so rounding exactly like PyTorch is possible
    (bf16 after x*cos, after rot*sin, after the sum)."""
    from engine.model import rope_tables
    impl = kernel("rope")
    g = torch.Generator(device=DEV).manual_seed(0)
    q = torch.randn(B, T, nq, hd, generator=g, device=DEV).mul(3).to(torch.bfloat16)
    k = torch.randn(B, T, nkv, hd, generator=g, device=DEV).mul(3).to(torch.bfloat16)
    cos, sin = rope_tables(hd, 1_000_000.0, pos + T)
    cos, sin = cos[pos:pos + T], sin[pos:pos + T]
    rq, rk = ops.rope_torch(q, k, cos, sin)
    gq, gk = impl(q, k, cos, sin)
    assert gq.shape == rq.shape and gk.shape == rk.shape
    for got, ref, name in ((gq, rq, "q"), (gk, rk, "k")):
        bad = got != ref
        assert not bad.any(), (f"{name}: {int(bad.sum())} of {bad.numel()} elements differ, first at "
                               f"{tuple(int(i) for i in bad.nonzero()[0])}: got {got[bad][0].item()} "
                               f"want {ref[bad][0].item()}")


def test_rope_does_not_modify_inputs():
    from engine.model import rope_tables
    impl = kernel("rope")
    q = torch.randn(1, 4, 32, 128, device=DEV).to(torch.bfloat16)
    k = torch.randn(1, 4, 8, 128, device=DEV).to(torch.bfloat16)
    q0, k0 = q.clone(), k.clone()
    cos, sin = rope_tables(128, 1_000_000.0, 4)
    impl(q, k, cos, sin)
    assert torch.equal(q, q0) and torch.equal(k, k0)


# ---------- exact-match helpers (ops with no reduction: add, silu_mul, embedding, kv_write) ----------

def assert_exact(got, ref, name="out"):
    assert got.shape == ref.shape, f"{name}: shape {tuple(got.shape)} != {tuple(ref.shape)}"
    assert got.dtype == ref.dtype, f"{name}: dtype {got.dtype} != {ref.dtype}"
    bad = (got != ref) & ~(got.isnan() & ref.isnan()) if got.is_floating_point() else got != ref
    assert not bad.any(), (f"{name}: {int(bad.sum())} of {bad.numel()} elements differ, first at "
                           f"{tuple(int(i) for i in bad.nonzero()[0])}: got {got[bad][0].item()} "
                           f"want {ref[bad][0].item()}")


def bf16_randn(shape, scale=1.0, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(shape, generator=g, device=DEV).mul(scale).to(torch.bfloat16)


# ---------- add ----------

ADD_SHAPES = [
    ((1, 1, 2560), "decode"),
    ((32, 1, 2560), "decode batch 32"),
    ((1, 2048, 2560), "prefill 2048"),
    ((3, 7, 1000), "odd sizes"),
    ((1, 1), "one element"),
    ((257,), "one more than a block"),
]


@pytest.mark.parametrize("shape,note", ADD_SHAPES, ids=[n for _, n in ADD_SHAPES])
def test_add_exact(shape, note):
    impl = kernel("add")
    a = bf16_randn(shape, 40, seed=1)     # residual stream values reach ~100s
    b = bf16_randn(shape, 3, seed=2)
    assert_exact(impl(a, b), ops.add_torch(a, b))


# ---------- silu_mul ----------

SILU_SHAPES = [
    ((1, 1, 9728), "decode"),
    ((32, 1, 9728), "decode batch 32"),
    ((1, 2048, 9728), "prefill 2048"),
    ((5, 333), "odd sizes"),
    ((1, 1), "one element"),
]


@pytest.mark.parametrize("shape,note", SILU_SHAPES, ids=[n for _, n in SILU_SHAPES])
def test_silu_mul_exact(shape, note):
    impl = kernel("silu_mul")
    gate = bf16_randn(shape, 3, seed=1)
    up = bf16_randn(shape, 2, seed=2)
    assert_exact(impl(gate, up), ops.silu_mul_torch(gate, up))


def test_silu_mul_every_bf16_gate():
    """Every finite bf16 value as the gate (65280 of them): catches expf vs __expf and
    one-rounding vs two-rounding on the values random tests rarely hit."""
    impl = kernel("silu_mul")
    gate = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(DEV)
    gate = gate[torch.isfinite(gate)].contiguous()
    up = bf16_randn(gate.shape, 2, seed=3)
    assert_exact(impl(gate, up), ops.silu_mul_torch(gate, up))


# ---------- embedding ----------

EMBEDDING_CASES = [
    # (ids shape, vocab, hidden, note)
    ((1, 1), 1000, 2560, "decode"),
    ((32, 1), 1000, 2560, "decode batch 32"),
    ((1, 2048), 1000, 2560, "prefill 2048"),
    ((2, 7), 1000, 1000, "odd hidden size"),
    ((4, 64), 151936, 64, "full Qwen3 vocab"),
]


@pytest.mark.parametrize("ids_shape,V,H,note", EMBEDDING_CASES, ids=[c[-1] for c in EMBEDDING_CASES])
def test_embedding_exact(ids_shape, V, H, note):
    impl = kernel("embedding")
    g = torch.Generator(device=DEV).manual_seed(0)
    ids = torch.randint(0, V, ids_shape, generator=g, device=DEV)
    ids.view(-1)[0], ids.view(-1)[-1] = 0, V - 1       # first and last table rows
    table = bf16_randn((V, H), seed=1)
    assert_exact(impl(ids, table), ops.embedding_torch(ids, table))


# ---------- kv_write ----------

KV_CASES = [
    # (B, T, nkv, hd, S cache length, pos, note)
    (1, 1, 8, 128, 300, 127, "decode at position 127"),
    (1, 1, 8, 128, 8448, 8447, "decode into the last slot"),
    (32, 1, 8, 128, 256, 100, "decode batch 32"),
    (1, 2048, 8, 128, 2176, 0, "prefill 2048"),
    (2, 7, 4, 64, 20, 5, "batch 2, 7 tokens, mid-cache"),
    (1, 2, 2, 3, 4, 1, "toy example from kv_write.cu"),
]


@pytest.mark.parametrize("B,T,nkv,hd,S,pos,note", KV_CASES, ids=[c[-1] for c in KV_CASES])
def test_kv_write_exact(B, T, nkv, hd, S, pos, note):
    """The whole cache must match: the new positions written, every other position untouched."""
    impl = kernel("kv_write")
    k, v = bf16_randn((B, T, nkv, hd), seed=1), bf16_randn((B, T, nkv, hd), seed=2)
    k_cache, v_cache = bf16_randn((B, nkv, S, hd), seed=3), bf16_randn((B, nkv, S, hd), seed=4)
    rk, rv = k_cache.clone(), v_cache.clone()
    ops.kv_write_torch(k, v, rk, rv, pos)
    assert impl(k, v, k_cache, v_cache, pos) is None
    assert_exact(k_cache, rk, "k_cache")
    assert_exact(v_cache, rv, "v_cache")


def test_kv_write_into_layer_view():
    """The model passes self.k_cache[i], a view of one layer of the [L, B, nkv, S, hd] cache."""
    impl = kernel("kv_write")
    cache_k, cache_v = bf16_randn((3, 1, 8, 64, 128), seed=1), bf16_randn((3, 1, 8, 64, 128), seed=2)
    ref_k, ref_v = cache_k.clone(), cache_v.clone()
    k, v = bf16_randn((1, 1, 8, 128), seed=3), bf16_randn((1, 1, 8, 128), seed=4)
    impl(k, v, cache_k[1], cache_v[1], 10)
    ops.kv_write_torch(k, v, ref_k[1], ref_v[1], 10)
    assert_exact(cache_k, ref_k, "k_cache (all layers)")
    assert_exact(cache_v, ref_v, "v_cache (all layers)")


# ---------- as-accurate-as-PyTorch check (long sums: linear, attention) ----------

def assert_as_accurate(got, ref, exact, slack=1.5):
    """Sums of thousands of products have outputs near 0 (big terms cancelling), where any bf16
    result, PyTorch's included, is off by far more than assert_close's atol of 1e-5. So both are
    measured against the float64 answer `exact`: my error may be at most `slack` x PyTorch's,
    both the worst element and the average. A real bug (wrong row, wrong head, missing scale,
    overflow) is 10-1000x off, not 1.5x."""
    assert got.shape == ref.shape and got.dtype == ref.dtype
    eg, er = (got.double() - exact).abs(), (ref.double() - exact).abs()
    assert not got.isnan().any(), "NaN in output"
    assert eg.max() <= slack * er.max(), f"worst error {eg.max():.3g} vs PyTorch's {er.max():.3g}"
    assert eg.mean() <= slack * er.mean(), f"mean error {eg.mean():.3g} vs PyTorch's {er.mean():.3g}"


def linear_exact(x, w):
    return x.double() @ w.double().T


def attention_exact(q, k_cache, v_cache, pos):
    B, _, nh, hd = q.shape
    g = nh // k_cache.shape[1]
    k = k_cache[:, :, :pos + 1].double().repeat_interleave(g, dim=1)      # [B, nh, L, hd]
    v = v_cache[:, :, :pos + 1].double().repeat_interleave(g, dim=1)
    s = torch.einsum("bhd,bhld->bhl", q[:, 0].double(), k) * hd ** -0.5
    return torch.einsum("bhl,bhld->bhd", s.softmax(-1), v).reshape(B, 1, nh * hd)


# ---------- linear (GEMV, decode) ----------

LINEAR_CASES = [
    # (M rows of x, K, N, note)
    (1, 2560, 4096, "q proj"),
    (1, 2560, 1024, "k/v proj"),
    (1, 4096, 2560, "o proj"),
    (1, 2560, 9728, "gate/up"),
    (1, 9728, 2560, "down"),
    (1, 2560, 151936, "lm_head"),
    (8, 2560, 4096, "8 rows (largest M routed to this kernel)"),
    (3, 1000, 77, "odd sizes"),
    (1, 7, 5, "K smaller than a warp"),
]


@pytest.mark.parametrize("M,K,N,note", LINEAR_CASES, ids=[c[-1] for c in LINEAR_CASES])
def test_linear_matches_reference(M, K, N, note):
    impl = kernel("linear")
    x = bf16_randn((M, 1, K), seed=1)              # [B, T=1, K] like decode
    w = bf16_randn((N, K), 0.02, seed=2)           # real weights are ~N(0, 0.02)
    got = impl(x, w)
    assert got.shape == (M, 1, N)
    assert_as_accurate(got, ops.linear_torch(x, w), linear_exact(x, w))


def test_linear_real_weights():
    impl = kernel("linear")
    from engine.model import Qwen3Model
    m = Qwen3Model.from_pretrained("Qwen/Qwen3-0.6B", fuse=False)     # the separate wq, w_gate
    x = bf16_randn((1, 1, 1024), 2, seed=1)
    for w in (m.w.layers[0].wq, m.w.layers[5].w_gate, m.w.layers[27].w_down[:, :1024].contiguous(), m.w.lm_head):
        assert_as_accurate(impl(x, w), ops.linear_torch(x, w), linear_exact(x, w))


# ---------- attention (decode) ----------

ATTN_CASES = [
    # (B, nh, nkv, hd, S cache capacity, pos, note)
    (1, 32, 8, 128, 300, 127, "decode at position 127"),
    (1, 32, 8, 128, 8448, 8191, "8K context"),
    (1, 32, 8, 128, 64, 0, "first token: attends only to itself"),
    (4, 32, 8, 128, 256, 200, "batch 4"),
    (32, 32, 8, 128, 256, 100, "batch 32"),
    (1, 16, 8, 128, 64, 40, "0.6B head counts"),
    (1, 4, 4, 64, 20, 19, "head_dim 64, no GQA, cache full"),
    (2, 8, 2, 128, 100, 37, "GQA group of 4, batch 2"),
]


def attn_inputs(B, nh, nkv, hd, S, pos, q_scale=1.0):
    q = bf16_randn((B, 1, nh, hd), q_scale, seed=1)
    k_cache, v_cache = bf16_randn((B, nkv, S, hd), seed=2), bf16_randn((B, nkv, S, hd), seed=3)
    # positions after pos are not valid yet: fill them with junk the kernel must never read
    k_cache[:, :, pos + 1:] = 1e4
    v_cache[:, :, pos + 1:] = float("nan")
    return q, k_cache, v_cache


@pytest.mark.parametrize("B,nh,nkv,hd,S,pos,note", ATTN_CASES, ids=[c[-1] for c in ATTN_CASES])
def test_attention_matches_reference(B, nh, nkv, hd, S, pos, note):
    impl = kernel("attention")
    q, k_cache, v_cache = attn_inputs(B, nh, nkv, hd, S, pos)
    got = impl(q, k_cache, v_cache, pos)
    assert got.shape == (B, 1, nh * hd)
    assert_as_accurate(got, ops.attention_torch(q, k_cache, v_cache, pos), attention_exact(q, k_cache, v_cache, pos))


def test_attention_large_scores():
    """Scores in the hundreds: exp() overflows to inf unless the max is subtracted first."""
    impl = kernel("attention")
    q, k_cache, v_cache = attn_inputs(1, 32, 8, 128, 512, 300, q_scale=40.0)
    assert_as_accurate(impl(q, k_cache, v_cache, 300), ops.attention_torch(q, k_cache, v_cache, 300),
                       attention_exact(q, k_cache, v_cache, 300))


# ---------- quantization format (engine/quant.py) ----------

from engine.quant import quantize_w4, quantize_w8  # noqa: E402


def test_quant_w8_error_bound():
    """Round-to-nearest: every weight is within half a step (scale / 2) of its original."""
    w = bf16_randn((256, 2560), 0.02, seed=1)
    qw = quantize_w8(w)
    step = qw.scale.double()[:, None]
    err = (qw.q.double() * step - w.double()).abs()           # the format's values, exactly
    # half a step from rounding; the fp16 scale can be a hair below absmax / 127, so the
    # largest weight may be clamped a little more: 0.57 steps covers that
    assert (err <= 0.57 * step).all()
    assert qw.q.dtype == torch.int8 and qw.q.abs().max() <= 127


def test_quant_w4_error_bound_and_packing():
    w = bf16_randn((64, 1024), 0.02, seed=2)
    qw = quantize_w4(w)
    assert qw.q.shape == (64, 512) and qw.scale.shape == (64, 8)
    step = qw.scale.double().repeat_interleave(128, dim=1)
    err = (_w4_values(qw.q).double() * step - w.double()).abs()
    assert (err <= 0.57 * step).all()
    # packing, checked independently of dequant: low nibble = even k, high nibble = odd k
    q = torch.round(w.float().view(64, 8, 128) / qw.scale.float()[:, :, None]).clamp(-8, 7).view(64, 1024)
    assert torch.equal(_w4_values(qw.q).float(), q)
    b0, q0, q1 = int(qw.q[0, 0]), int(q[0, 0]), int(q[0, 1])
    assert b0 == ((q1 + 8) << 4) | (q0 + 8)


# ---------- linear_w8 / linear_w4 (quantized GEMV, decode) ----------

QLINEAR_CASES = [
    # (M, K, N, note): K must be a multiple of 128 for w4
    (1, 2560, 4096, "q proj"),
    (1, 2560, 9728, "gate/up"),
    (1, 9728, 2560, "down"),
    (8, 2560, 1024, "8 rows"),
    (3, 1024, 77, "odd N"),
    (1, 128, 1, "one group, one output"),
]


@pytest.mark.parametrize("fmt", ["w8", "w4"])
@pytest.mark.parametrize("M,K,N,note", QLINEAR_CASES, ids=[c[-1] for c in QLINEAR_CASES])
def test_quantized_linear_matches_reference(fmt, M, K, N, note):
    impl = kernel(f"linear_{fmt}")
    x = bf16_randn((M, 1, K), seed=1)
    qw = (quantize_w8 if fmt == "w8" else quantize_w4)(bf16_randn((N, K), 0.02, seed=2))
    ref = getattr(ops, f"linear_{fmt}_torch")(x, qw.q, qw.scale)
    # exact answer for THESE quantized weights (q * scale in float64): the kernel must compute
    # the quantized model correctly; how good the quantization itself is, is a separate question
    exact = x.double() @ (qw.q.double() if fmt == "w8" else _w4_values(qw.q).double()).mul(
        qw.scale.double()[:, None] if fmt == "w8" else qw.scale.double().repeat_interleave(128, 1)).T
    got = impl(x, qw.q, qw.scale)
    assert got.shape == (M, 1, N)
    assert_as_accurate(got, ref, exact)


def _w4_values(packed):
    lo = (packed & 0xF).to(torch.int16) - 8
    hi = (packed >> 4).to(torch.int16) - 8
    return torch.stack((lo, hi), dim=2).view(packed.shape[0], -1)


# ---------- add_rmsnorm (fused) ----------

ADD_RMSNORM_SHAPES = [
    ((1, 1, 2560), "decode"),
    ((32, 1, 2560), "decode batch 32"),
    ((1, 2048, 2560), "prefill 2048"),
    ((3, 7, 1000), "D not a multiple of 32"),
    ((1, 3), "D smaller than a warp"),
]


@pytest.mark.parametrize("shape,note", ADD_RMSNORM_SHAPES, ids=[n for _, n in ADD_RMSNORM_SHAPES])
def test_add_rmsnorm(shape, note):
    impl = kernel("add_rmsnorm")
    x, r = bf16_randn(shape, 40, seed=1), bf16_randn(shape, 3, seed=2)
    w = (1 + 0.5 * torch.randn(shape[-1], device=DEV)).to(torch.bfloat16)
    s, out = impl(x, r, w, 1e-6)
    rs, rout = ops.add_rmsnorm_torch(x, r, w, 1e-6)
    assert_exact(s, rs, "s (the new residual)")
    torch.testing.assert_close(out, rout)          # same tolerance as the rmsnorm tests


# ---------- pos as a GPU tensor (CUDA-graph decode, engine/graph.py) ----------
# In graph mode kv_write and attention read pos from a 1-element int64 GPU tensor, and attention
# launches slices for the whole cache capacity S (the extra ones exit at once). Both must give
# BIT-IDENTICAL results to the int-pos path: same slices, same order, same arithmetic.

def gpu_pos(pos):
    return torch.tensor([pos], dtype=torch.long, device=DEV)


@pytest.mark.parametrize("B,T,nkv,hd,S,pos,note", [c for c in KV_CASES if c[1] == 1],
                         ids=[c[-1] for c in KV_CASES if c[1] == 1])
def test_kv_write_gpu_pos(B, T, nkv, hd, S, pos, note):
    impl = kernel("kv_write")
    k, v = bf16_randn((B, T, nkv, hd), seed=1), bf16_randn((B, T, nkv, hd), seed=2)
    k_cache, v_cache = bf16_randn((B, nkv, S, hd), seed=3), bf16_randn((B, nkv, S, hd), seed=4)
    rk, rv, tk, tv = k_cache.clone(), v_cache.clone(), k_cache.clone(), v_cache.clone()
    ops.kv_write_torch(k, v, rk, rv, pos)
    ops.kv_write_torch(k, v, tk, tv, gpu_pos(pos))        # the reference's tensor path too
    impl(k, v, k_cache, v_cache, gpu_pos(pos))
    assert_exact(tk, rk, "reference k_cache, tensor pos")
    assert_exact(tv, rv, "reference v_cache, tensor pos")
    assert_exact(k_cache, rk, "k_cache")
    assert_exact(v_cache, rv, "v_cache")


GPU_POS_ATTN_CASES = [
    # (B, nh, nkv, hd, S, pos, note): S > 256 means slices past pos are launched and must exit
    (1, 32, 8, 128, 4096, 127, "short context in a big cache: 1 real slice of 16"),
    (1, 32, 8, 128, 4096, 1000, "4 real slices of 16"),
    (1, 32, 8, 128, 1024, 1023, "cache full"),
    (1, 16, 8, 128, 256, 40, "cache fits one slice: no merge kernel"),
    (4, 32, 8, 128, 600, 300, "batch 4"),
    (1, 4, 4, 64, 520, 257, "head_dim 64, slice boundary"),
]


@pytest.mark.parametrize("B,nh,nkv,hd,S,pos,note", GPU_POS_ATTN_CASES, ids=[c[-1] for c in GPU_POS_ATTN_CASES])
def test_attention_gpu_pos(B, nh, nkv, hd, S, pos, note):
    impl = kernel("attention")
    q, k_cache, v_cache = attn_inputs(B, nh, nkv, hd, S, pos)      # junk (1e4 / NaN) after pos
    eager = impl(q, k_cache, v_cache, pos)
    graph = impl(q, k_cache, v_cache, gpu_pos(pos))
    assert torch.equal(graph, eager), "GPU-pos result differs from the int-pos result"
    exact = attention_exact(q, k_cache, v_cache, pos)
    # The reference's graph path is a MASKED softmax over the whole cache: masked slots get weight
    # 0, but 0 * NaN = NaN, so it needs finite junk (true in the model: alloc_cache zero-fills).
    # Our kernel never loads those slots at all, which is what the NaN junk above checks.
    ref_t = ops.attention_torch(q, k_cache, v_cache.nan_to_num(1e4), gpu_pos(pos))
    assert_as_accurate(ref_t, ops.attention_torch(q, k_cache, v_cache, pos), exact)
    assert_as_accurate(graph, ops.attention_torch(q, k_cache, v_cache, pos), exact)


# ---------- fused weights: one GEMV, outputs split into contiguous parts ----------
# Each output is its own dot product with its own weight row, so a fused GEMV must be
# BIT-IDENTICAL to separate GEMVs, in every format (w8/w4 scales are per row, so quantizing
# the stacked matrix gives the same rows as quantizing each part).

SPLIT_CASES = [
    # (M, K, split, note)
    (1, 2560, (4096, 1024, 1024), "4B qkv"),
    (1, 2560, (9728, 9728), "4B gate_up"),
    (8, 1024, (2048, 1024, 1024), "0.6B qkv, 8 rows"),
    (3, 1024, (77, 5, 130), "odd widths"),
]


@pytest.mark.parametrize("fmt", ["bf16", "w8", "w4"])
@pytest.mark.parametrize("M,K,split,note", SPLIT_CASES, ids=[c[-1] for c in SPLIT_CASES])
def test_linear_split_equals_separate(fmt, M, K, split, note):
    name = "linear" if fmt == "bf16" else f"linear_{fmt}"
    one, fused = kernel(name), kernel(f"{name}_split")
    x = bf16_randn((M, 1, K), seed=1)
    parts = [bf16_randn((n, K), 0.02, seed=2 + i) for i, n in enumerate(split)]
    if fmt == "bf16":
        outs = fused(x, torch.cat(parts), list(split))
        refs = [one(x, w) for w in parts]
    else:
        quant = quantize_w8 if fmt == "w8" else quantize_w4
        qw, qparts = quant(torch.cat(parts)), [quant(w) for w in parts]
        assert torch.equal(qw.q, torch.cat([p.q for p in qparts])), "quantize(cat) != cat(quantize)"
        assert torch.equal(qw.scale, torch.cat([p.scale for p in qparts]))
        outs = fused(x, qw.q, qw.scale, list(split))
        refs = [one(x, p.q, p.scale) for p in qparts]
    assert len(outs) == len(split)
    for o, r, n in zip(outs, refs, split):
        assert o.shape == (M, 1, n) and o.is_contiguous()
        assert torch.equal(o, r), f"part of width {n} differs from the separate GEMV"


def test_linear_split_dispatch_reference():
    """ops.linear(split=...) on the torch backend: views of one cuBLAS GEMM, same values as F.linear."""
    ops.set_ops("all=torch")
    x = bf16_randn((1, 1, 256), seed=1)
    w = bf16_randn((96, 256), 0.02, seed=2)
    q, k, v = ops.linear(x, w, split=(64, 16, 16))
    full = ops.linear_torch(x, w)
    assert torch.equal(torch.cat([q, k, v], -1), full)
