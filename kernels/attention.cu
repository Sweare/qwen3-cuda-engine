// Decode attention: one new token's query looks at every cached key, then averages the values.
//
// WHAT IT DOES IN THE MODEL
// For one head of one sequence, with L cached tokens (positions 0 .. pos, including this one):
//     1. scores:   s[j] = (q . k[j]) / sqrt(hd)        how relevant is token j to me?
//     2. softmax:  p[j] = exp(s[j] - max) / sum        turn scores into weights that add up to 1
//     3. output:   out  = sum_j p[j] * v[j]            weighted average of the values
// Subtracting the max in step 2 doesn't change p (it cancels in the division) but keeps exp()
// from overflowing: exp(90) is inf in fp32, exp(90 - 90) = 1 is fine.
//
// TOY EXAMPLE (L = 3 cached tokens, hd = 2, ignoring the 1/sqrt(hd) scale):
//     q = [1, 0]      k = [[1, 0], [0, 1], [2, 0]]     v = [[1, 1], [0, 2], [3, 0]]
//     s   = [1, 0, 2]                        (q . each k)
//     max = 2,  exp(s - 2) = [0.368, 0.135, 1.0],  sum = 1.503
//     p   = [0.245, 0.090, 0.665]            (token 2 matters most: its key matches q best)
//     out = 0.245*[1,1] + 0.090*[0,2] + 0.665*[3,0] = [2.240, 0.425]
//
// GQA (grouped-query attention): Qwen3-4B has 32 query heads but only 8 KV heads. Each KV head
// is shared by 32 / 8 = 4 query heads: query heads 0-3 read KV head 0, 4-7 read KV head 1, ...
//
// SHAPES (Qwen3-4B): q [B, 1, 32, 128]; k_cache, v_cache [B, 8, S, 128] (one layer, S = cache
// capacity, only the first L = pos + 1 positions are valid); out [B, 1, 32 * 128]. All bf16.
// Used for decode only (T = 1, engine/ops.py CUDA_WHEN); prefill keeps PyTorch's SDPA.
// Reference: engine/ops.py attention_torch (SDPA). Test: tests/test_ops.py -k attention
// (accuracy vs float64; junk after position pos must never be read).
//
// =============================================================================================
// DEEP DIVE
// =============================================================================================
//
// 1. SPLIT THE KEYS ACROSS BLOCKS ("split-K", the FlashDecoding idea, Dao et al. 2023)
//
//    Decode attention has very little natural parallelism: batch 1 on Qwen3-4B is 32 query
//    heads. One block per head = 32 blocks for 56 SMs: 24 SMs idle, and the 32 busy ones each
//    wait on DRAM latency alone. So each head's L keys are cut into slices of ATT_CHUNK = 256:
//
//        grid = (heads, batch, splits)      splits = ceil(L / 256)
//        L = 128  ->  1 split  ->   32 blocks   (short context: one kernel, nothing to merge)
//        L = 8192 -> 32 splits -> 1024 blocks   (every SM busy, many blocks each)
//
//    Each block runs the full softmax recipe on ITS slice only, and a second tiny kernel merges
//    the slices (section 5). With one split the first kernel writes the final output directly.
//
// 2. INSIDE A BLOCK: 8 warps, four phases separated by barriers
//
//    phase 1  SCORES     warp w takes runs of 8 keys of the slice; WARP PER KEY: the 32 lanes
//                        split the 128 numbers of key j, warp_sum gives q . k[j] -> sc[] (shared)
//    phase 2  MAX        all 256 threads scan sc[], block-wide max
//    phase 3  EXP + SUM  sc[j] = exp(sc[j] - max), block-wide sum
//    phase 4  OUTPUT     same runs of 8 value rows per warp; lane l accumulates its dims;
//                        8 warps' partial outputs -> shared memory -> added up
//
//    WHY "WARP PER KEY" AND NOT "THREAD PER KEY"? Coalescing. Key j is 128 bf16 = 256
//    contiguous bytes. If thread j read key j, the 32 threads of a warp would each read a
//    different 256-byte row: 32 separate memory transactions per load instruction. With warp
//    per key, lanes 0..31 read 32 neighbouring bf16 pairs = 128 contiguous bytes per
//    instruction; 2 instructions cover the whole key.
//
//    Q IN REGISTERS. Lane l always handles the same dims (pairs l, l+32, ...) of every key, so
//    it only ever needs those dims of q: loaded once into registers (qv[]), never re-read.
//
// 3. LOADS IN FLIGHT: THE LESSON OF THE FIRST VERSIONS (measured, 4B shapes, batch 1)
//
//    version 1: 4 warps, one block per head, one key per loop iteration:
//        load key j -> wait ~0.6 us for DRAM -> dot, warp_sum, store -> load key j+4 -> ...
//    A GPU issues instructions IN ORDER, so the next load only started after the shuffles,
//    which needed the previous load's data: ONE 256-byte key in flight per warp, ~32 KB on the
//    whole GPU. Little's law (bytes in flight = bandwidth x latency) says 470 GB/s needs
//    ~235 KB in flight. Result: ~45 GB/s at every context length.
//
//    version 2: each warp first ISSUES the loads for a run of ATT_UNROLL = 8 keys (independent,
//    nothing waits in between), then uses them; 8 warps per block. Same arithmetic, different
//    ORDER of instructions: 3.8x faster at 8K. Still 32 blocks, though.
//
//    version 3 (this one): version 2 + split-K, so there are enough blocks for every SM.
//
//        per layer, L = 8192 (33.6 MB of K/V):   v1 808 us (42 GB/s)   v2 212 us (158 GB/s)
//
//        v3 vs SDPA, CUDA-graph timing, a different cache per layer (no L2 reuse between calls):
//        L      K+V per layer   v3 (this file)      SDPA (PyTorch)
//        128      0.5 MB          6.3 us              10.7 us
//        1024     4.2 MB         18.0 us  232 GB/s    21.4 us
//        4096    16.8 MB         58.4 us  287 GB/s    56.6 us
//        8192    33.6 MB        108.8 us  308 GB/s    95.0 us  353 GB/s
//    Still ~65% of the 470 GB/s peak at long context: headroom for v4 (see below).
//
//    The single most important idea for memory-bound kernels: latency is hidden by having many
//    independent requests outstanding, from many warps (occupancy / enough blocks) or from many
//    loads per warp (instruction-level parallelism). You need both here.
//
// 4. SHARED MEMORY: sc[256] scores of my slice (1 KB) + po[8][hd] partial outputs (4 KB). With
//    the slice fixed at 256 keys, it no longer grows with L: no 48 KB context limit.
//
// 5. MERGING SLICES: SOFTMAX IS "DECOMPOSABLE"
//    Slice s reports three things about its keys: its max m_s, its sum l_s = sum exp(score - m_s)
//    and its UNnormalized output o_s = sum exp(score - m_s) * v. They used different maxes, so
//    rescale everything to the global max M = max_s m_s (exp(a - M) = exp(a - m_s) * exp(m_s - M)):
//        sum = sum_s exp(m_s - M) * l_s           out = sum_s exp(m_s - M) * o_s / sum
//    TOY (the example above, keys {0, 1} in slice A and {2} in slice B):
//        A: m = 1, exp(s - 1) = [1, 0.368], l = 1.368
//           o = 1 * [1, 1] + 0.368 * [0, 2] = [1, 1.736]
//        B: m = 2, exp(s - 2) = [1], l = 1, o = [3, 0]
//        merge, M = 2: A is rescaled by exp(1 - 2) = 0.368, B by exp(2 - 2) = 1
//           sum = 0.368 * 1.368 + 1 * 1 = 1.503                     (same as the full softmax)
//           out = (0.368 * [1, 1.736] + [3, 0]) / 1.503 = [3.368, 0.639] / 1.503 = [2.240, 0.425]
//    Identical to one softmax over all three keys. FlashAttention uses the same identity to
//    process keys tile by tile ("online softmax").
//
// 6. GQA AND THE L2: the 4 query heads sharing a KV head read the SAME K/V bytes. Their blocks
//    have neighbouring blockIdx.x and run at about the same time, so most repeat reads hit in
//    the 48 MB L2: DRAM traffic stays ~1x the KV size, not 4x. A v4 could make the reuse
//    explicit: one block per KV head computing all 4 query heads.
//
// 7. JUNK AFTER pos: every loop is bounded by the slice end <= L = pos + 1, so cache rows after
//    pos (the test fills them with 1e4 and NaN) are never loaded.
//
// 8. CUDA GRAPHS: a captured graph replays its launches exactly, grid size and int arguments
//    included, so neither `pos` nor anything derived from it (L, number of slices) may be a
//    launch parameter. Graph mode therefore:
//      - passes pos_dev, a pointer to a 1-element GPU tensor the host updates before each replay;
//      - launches ceil(S / 256) slices for the cache CAPACITY S, not for L. Slices that start at
//        or after L return immediately (an empty block costs ~nothing);
//      - always runs the merge, which reads L too and only merges the ceil(L / 256) real slices.
//    Eager calls pass pos_dev = nullptr and size the grid by L as before. Both paths compute the
//    same slices in the same order, so their results are bit-identical (the one-slice path
//    divides o / l exactly like the merge does, for that reason).
//
// v4 OPTIMIZATION (hd == 128 specialization):
//   - Half-warp (16 threads) per key with 16-byte uint4 loads (8 bf16 per thread -> 256 B = 1 key
//     in ONE coalesced load instruction instead of two 4-byte loads).
//   - Eliminates the unused ATT_MAX_PAIRS = 4 register/FMA overhead for hd = 128 and halves shared
//     memory (po[8][128] = 4 KB vs 8 KB) by folding the two half-warps of each warp via shfl_xor.
//   - Merges slice weights expf(m_s - M) once per slice in shared memory in attention_merge_kernel.
//
// THINGS TO MEASURE: time per call vs L (128 .. 8K) against SDPA; GB/s = 2 * nkv * L * hd * 2 B
// / time; with ncu, DRAM bytes per call (~1x or ~4x the KV size? i.e. does GQA reuse hit L2?).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <math.h>
#include "common.cuh"

constexpr int ATT_THREADS = 256;
constexpr int ATT_WARPS = ATT_THREADS / 32;
constexpr int ATT_MAX_PAIRS = 4;          // dim pairs per lane: hd <= 2 * 32 * 4 = 256
constexpr int ATT_UNROLL = 8;             // keys per warp whose loads are in flight together
constexpr int ATT_HW_UNROLL = 4;          // keys per half-warp in flight for hd == 128 (= 8/warp)
constexpr int ATT_CHUNK = 256;            // keys per block (one slice)

// Block-wide max (IS_MAX) or sum of one float per thread; every thread gets the result.
// The two instantiations (max / sum) have separate __shared__ arrays, so calling one right after
// the other can't race on the same slots.
template <bool IS_MAX>
static __device__ __forceinline__ float block_allreduce(float v) {
    __shared__ float red[ATT_WARPS];
    __shared__ float result;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    v = IS_MAX ? warp_max(v) : warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();                                  // all warp results are in red[]
    if (threadIdx.x == 0) {
        float t = red[0];
        for (int w = 1; w < ATT_WARPS; w++) t = IS_MAX ? fmaxf(t, red[w]) : t + red[w];
        result = t;
    }
    __syncthreads();                                  // result is visible to everyone
    return result;
}

// grid (nh, B, splits), ATT_THREADS threads, static shared memory only.
// splits == 1: writes the final bf16 output.  splits > 1: writes (o[hd], m, l) per slice to
// `part` [B, nh, splits, hd + 2] fp32, merged by attention_merge_kernel.
__global__ void __launch_bounds__(ATT_THREADS)
attention_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
                 const __nv_bfloat16* __restrict__ v_cache, __nv_bfloat16* __restrict__ out,
                 float* __restrict__ part, int nh, int nkv, int S, int hd, int L, float scale,
                 const int64_t* __restrict__ pos_dev) {
    __shared__ float sc[ATT_CHUNK];                   // my slice's scores, later exp weights
    __shared__ float po[ATT_WARPS][2 * 32 * ATT_MAX_PAIRS];   // per-warp partial outputs

    // ---- 0. who am I? -------------------------------------------------------------------------
    const int h = blockIdx.x, b = blockIdx.y, split = blockIdx.z, splits = gridDim.z;
    const int kvh = h / (nh / nkv);                   // GQA: 4 query heads per KV head on 4B
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int pairs = hd / 2;                         // a key row = hd/2 bf16 pairs (4 bytes each)
    if (pos_dev) L = min((int)pos_dev[0] + 1, S);    // graph mode: the current position (section 8),
                                                      // clamped: the host can't check it for us
    const int start = split * ATT_CHUNK;              // my slice: keys start .. end-1
    // Graph mode launches slices for the whole cache; the ones past L have nothing to do.
    // The whole block returns together, before any __syncthreads, so this is safe.
    if (start >= L) return;
    const int n = min(ATT_CHUNK, L - start);          // keys in my slice (>= 1 here)

    const __nv_bfloat162* qh = reinterpret_cast<const __nv_bfloat162*>(q + ((long long)b * nh + h) * hd);
    const long long kv_off = (((long long)b * nkv + kvh) * S + start) * hd;   // my KV head, my slice
    const __nv_bfloat162* K = reinterpret_cast<const __nv_bfloat162*>(k_cache + kv_off);
    const __nv_bfloat162* V = reinterpret_cast<const __nv_bfloat162*>(v_cache + kv_off);
    // slice key j (0 .. n-1): its pairs are K[j * pairs + p], p = 0 .. pairs-1
    const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.f);

    // ---- 1. scores: warp per key, lane l owns pairs l, l+32, ... ------------------------------
    float2 qv[ATT_MAX_PAIRS];                         // my slice of q's dims, in registers
#pragma unroll
    for (int i = 0; i < ATT_MAX_PAIRS; i++) {
        const int p = lane + 32 * i;                  // hd = 128: i = 0, 1 active; hd = 64: i = 0
        qv[i] = p < pairs ? __bfloat1622float2(qh[p]) : make_float2(0.f, 0.f);
    }

    // Warp w handles keys j0 .. j0+7 with j0 = w*8, w*8 + 64, ... (8 warps x 8 keys per round)
    for (int j0 = warp * ATT_UNROLL; j0 < n; j0 += ATT_WARPS * ATT_UNROLL) {
        // (a) ISSUE all the loads of the run first. None depends on another and no instruction
        //     here needs their data, so all 8 requests are in flight together.
        __nv_bfloat162 kr[ATT_UNROLL][ATT_MAX_PAIRS];
#pragma unroll
        for (int u = 0; u < ATT_UNROLL; u++) {
#pragma unroll
            for (int i = 0; i < ATT_MAX_PAIRS; i++) {
                const int p = lane + 32 * i;
                kr[u][i] = (j0 + u < n && p < pairs) ? K[(long long)(j0 + u) * pairs + p] : zero2;
            }
        }
        // (b) USE them. The first dot product waits for its data; by then the other 7 are
        //     arriving too, so the 8 waits overlap instead of adding up.
#pragma unroll
        for (int u = 0; u < ATT_UNROLL; u++) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < ATT_MAX_PAIRS; i++) {   // unused pairs are 0 in qv and kr: add 0
                const float2 kf = __bfloat1622float2(kr[u][i]);
                dot = fmaf(qv[i].x, kf.x, dot);
                dot = fmaf(qv[i].y, kf.y, dot);
            }
            dot = warp_sum(dot);                      // lane 0 now has q . k[j]
            if (lane == 0 && j0 + u < n) sc[j0 + u] = dot * scale;
        }
    }
    __syncthreads();                                  // all scores written before anyone reads them

    // ---- 2. max of my slice -------------------------------------------------------------------
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += ATT_THREADS) mx = fmaxf(mx, sc[j]);
    mx = block_allreduce<true>(mx);

    // ---- 3. exp weights and their sum ---------------------------------------------------------
    // Each thread rewrites only the sc[j] it reads itself (same j pattern as phase 2): no race.
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += ATT_THREADS) {
        const float p = expf(sc[j] - mx);             // <= 1: no overflow, the largest is exactly 1
        sc[j] = p;
        sum += p;
    }
    sum = block_allreduce<false>(sum);                // its barriers also make all sc[j] visible

    // ---- 4. output: same runs of 8 rows per warp, same "issue all loads, then use" order ------
    float2 acc[ATT_MAX_PAIRS];
#pragma unroll
    for (int i = 0; i < ATT_MAX_PAIRS; i++) acc[i] = make_float2(0.f, 0.f);

    for (int j0 = warp * ATT_UNROLL; j0 < n; j0 += ATT_WARPS * ATT_UNROLL) {
        __nv_bfloat162 vr[ATT_UNROLL][ATT_MAX_PAIRS];
#pragma unroll
        for (int u = 0; u < ATT_UNROLL; u++) {
#pragma unroll
            for (int i = 0; i < ATT_MAX_PAIRS; i++) {
                const int p = lane + 32 * i;
                vr[u][i] = (j0 + u < n && p < pairs) ? V[(long long)(j0 + u) * pairs + p] : zero2;
            }
        }
#pragma unroll
        for (int u = 0; u < ATT_UNROLL; u++) {
            // weight of key j; past the end it's 0 (and its v was never loaded: no NaN * 0)
            const float w = j0 + u < n ? sc[j0 + u] : 0.f;   // same address for all lanes: broadcast
#pragma unroll
            for (int i = 0; i < ATT_MAX_PAIRS; i++) {
                const float2 vf = __bfloat1622float2(vr[u][i]);
                acc[i].x = fmaf(w, vf.x, acc[i].x);
                acc[i].y = fmaf(w, vf.y, acc[i].y);
            }
        }
    }
    // each warp saw 1/8 of the slice's keys: park the partial outputs, then add the 8 up
#pragma unroll
    for (int i = 0; i < ATT_MAX_PAIRS; i++) {
        const int p = lane + 32 * i;
        if (p < pairs) {
            po[warp][2 * p] = acc[i].x;
            po[warp][2 * p + 1] = acc[i].y;
        }
    }
    __syncthreads();

    // ---- 5. write: final output (one slice) or this slice's (o, m, l) for the merge ----------
    if (splits == 1) {
        __nv_bfloat16* o = out + ((long long)b * nh + h) * hd;
        for (int d = threadIdx.x; d < hd; d += ATT_THREADS) {
            float t = 0.f;
#pragma unroll
            for (int w = 0; w < ATT_WARPS; w++) t += po[w][d];
            o[d] = __float2bfloat16(t / sum);         // the softmax division (same op as the merge)
        }
    } else {
        float* pp = part + (((long long)b * nh + h) * splits + split) * (hd + 2);
        for (int d = threadIdx.x; d < hd; d += ATT_THREADS) {
            float t = 0.f;
#pragma unroll
            for (int w = 0; w < ATT_WARPS; w++) t += po[w][d];
            pp[d] = t;                                // UNnormalized: divided in the merge
        }
        if (threadIdx.x == 0) { pp[hd] = mx; pp[hd + 1] = sum; }
    }
}

// Fast path for hd == 128 (all Qwen3 models): 16 threads (a half-warp) per key with 16-byte uint4
// loads (16 x 16 B = 256 B = one full key row in one coalesced instruction). Halves register and
// shared-memory usage compared to the generic ATT_MAX_PAIRS = 4 kernel above.
__global__ void __launch_bounds__(ATT_THREADS)
attention_hd128_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
                       const __nv_bfloat16* __restrict__ v_cache, __nv_bfloat16* __restrict__ out,
                       float* __restrict__ part, int nh, int nkv, int S, int L, float scale,
                       const int64_t* __restrict__ pos_dev) {
    constexpr int HD = 128;
    __shared__ float sc[ATT_CHUNK];
    __shared__ float po[ATT_WARPS][HD];

    const int h = blockIdx.x, b = blockIdx.y, split = blockIdx.z, splits = gridDim.z;
    const int kvh = h / (nh / nkv);
    const int warp = threadIdx.x / 32;
    const int hw = threadIdx.x / 16, hlane = threadIdx.x % 16;   // 16 half-warps of 16 lanes
    if (pos_dev) L = min((int)pos_dev[0] + 1, S);
    const int start = split * ATT_CHUNK;
    if (start >= L) return;
    const int n = min(ATT_CHUNK, L - start);

    const __nv_bfloat16* qh = q + ((long long)b * nh + h) * HD;
    const long long kv_off = (((long long)b * nkv + kvh) * S + start) * HD;
    const __nv_bfloat16* K = k_cache + kv_off;
    const __nv_bfloat16* V = v_cache + kv_off;

    // ---- 1. scores: half-warp per key, hlane owns 8 consecutive bf16 (16 bytes) ---------------
    float qv[8];
    load_bf16x8(qh + hlane * 8, qv);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    // Each half-warp (16 lanes) may run a different number of tail iterations when n is not a
    // multiple of 8, so shuffle only within the active half-warp's 16-lane mask (never 0xffffffff).
    const uint32_t hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;

    for (int j0 = hw * ATT_HW_UNROLL; j0 < n; j0 += 16 * ATT_HW_UNROLL) {
        uint4 kr[ATT_HW_UNROLL];
#pragma unroll
        for (int u = 0; u < ATT_HW_UNROLL; u++) {
            kr[u] = (j0 + u < n) ? *reinterpret_cast<const uint4*>(K + (long long)(j0 + u) * HD + hlane * 8) : zero4;
        }
#pragma unroll
        for (int u = 0; u < ATT_HW_UNROLL; u++) {
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kr[u]);
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 kf = __bfloat1622float2(kp[i]);
                dot = fmaf(qv[2 * i], kf.x, dot);
                dot = fmaf(qv[2 * i + 1], kf.y, dot);
            }
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1)
                dot += __shfl_down_sync(hw_mask, dot, offset, 16);
            if (hlane == 0 && j0 + u < n) sc[j0 + u] = dot * scale;
        }
    }
    __syncthreads();

    // ---- 2. max of my slice -------------------------------------------------------------------
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += ATT_THREADS) mx = fmaxf(mx, sc[j]);
    mx = block_allreduce<true>(mx);

    // ---- 3. exp weights and their sum ---------------------------------------------------------
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += ATT_THREADS) {
        const float p = expf(sc[j] - mx);
        sc[j] = p;
        sum += p;
    }
    sum = block_allreduce<false>(sum);

    // ---- 4. output: same half-warp runs of 4 rows with 16-byte loads --------------------------
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j0 = hw * ATT_HW_UNROLL; j0 < n; j0 += 16 * ATT_HW_UNROLL) {
        uint4 vr[ATT_HW_UNROLL];
#pragma unroll
        for (int u = 0; u < ATT_HW_UNROLL; u++) {
            vr[u] = (j0 + u < n) ? *reinterpret_cast<const uint4*>(V + (long long)(j0 + u) * HD + hlane * 8) : zero4;
        }
#pragma unroll
        for (int u = 0; u < ATT_HW_UNROLL; u++) {
            const float w = j0 + u < n ? sc[j0 + u] : 0.f;
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vr[u]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 vf = __bfloat1622float2(vp[i]);
                acc[2 * i] = fmaf(w, vf.x, acc[2 * i]);
                acc[2 * i + 1] = fmaf(w, vf.y, acc[2 * i + 1]);
            }
        }
    }
    // Fold the two half-warps of each warp in registers before writing 8 warp partials to shared.
#pragma unroll
    for (int d = 0; d < 8; d++) acc[d] += __shfl_xor_sync(0xffffffffu, acc[d], 16);
    if ((hw & 1) == 0) {
#pragma unroll
        for (int d = 0; d < 8; d++) po[warp][hlane * 8 + d] = acc[d];
    }
    __syncthreads();

    // ---- 5. write: final output (one slice) or this slice's (o, m, l) for the merge ----------
    if (splits == 1) {
        if (threadIdx.x < HD) {
            float t = 0.f;
#pragma unroll
            for (int w = 0; w < ATT_WARPS; w++) t += po[w][threadIdx.x];
            out[((long long)b * nh + h) * HD + threadIdx.x] = __float2bfloat16(t / sum);
        }
    } else {
        float* pp = part + (((long long)b * nh + h) * splits + split) * (HD + 2);
        if (threadIdx.x < HD) {
            float t = 0.f;
#pragma unroll
            for (int w = 0; w < ATT_WARPS; w++) t += po[w][threadIdx.x];
            pp[threadIdx.x] = t;
        }
        if (threadIdx.x == 0) { pp[HD] = mx; pp[HD + 1] = sum; }
    }
}

// Merge the slices of one (head, sequence): section 5 of the deep dive.
// grid (nh, B), one thread per output dim (loop if hd > blockDim).
// `splits` is the stride of `part` (slices launched); only the first `used` hold results.
__global__ void attention_merge_kernel(const float* __restrict__ part, __nv_bfloat16* __restrict__ out,
                                       int nh, int hd, int splits, int L, const int64_t* __restrict__ pos_dev) {
    const int h = blockIdx.x, b = blockIdx.y;
    if (pos_dev) L = (int)pos_dev[0] + 1;
    const int used = min((L + ATT_CHUNK - 1) / ATT_CHUNK, splits);   // slices that had keys (section 8)
    if (used <= 0) return;
    const float* pp = part + ((long long)b * nh + h) * splits * (hd + 2);   // slice s at pp + s*(hd+2)

    constexpr int SM_WEIGHTS = 256;
    __shared__ float sm_w[SM_WEIGHTS];
    __shared__ float sm_total;

    if (used <= SM_WEIGHTS) {
        // Compute global max, per-slice rescale weight expf(m_s - M), and total once per block.
        if (threadIdx.x == 0) {
            float M = -INFINITY;
            for (int s = 0; s < used; s++) M = fmaxf(M, pp[s * (hd + 2) + hd]);
            float total = 0.f;
            for (int s = 0; s < used; s++) {
                float w = expf(pp[s * (hd + 2) + hd] - M);
                sm_w[s] = w;
                total += w * pp[s * (hd + 2) + hd + 1];
            }
            sm_total = total;
        }
        __syncthreads();
        const float total = sm_total;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            float t = 0.f;
            for (int s = 0; s < used; s++) t = fmaf(sm_w[s], pp[s * (hd + 2) + d], t);
            out[((long long)b * nh + h) * hd + d] = __float2bfloat16(t / total);
        }
    } else {
        float M = -INFINITY;
        for (int s = 0; s < used; s++) M = fmaxf(M, pp[s * (hd + 2) + hd]);
        float total = 0.f;
        for (int s = 0; s < used; s++) total += expf(pp[s * (hd + 2) + hd] - M) * pp[s * (hd + 2) + hd + 1];
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            float t = 0.f;
            for (int s = 0; s < used; s++) t += expf(pp[s * (hd + 2) + hd] - M) * pp[s * (hd + 2) + d];
            out[((long long)b * nh + h) * hd + d] = __float2bfloat16(t / total);
        }
    }
}

static torch::Tensor attention_launch(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, int64_t pos,
                                      const int64_t* pos_dev) {
    for (auto* t : {&q, &k_cache, &v_cache})
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->dim() == 4,
                    "attention: 4-D bf16 GPU tensors only");
    const int B = q.size(0), T = q.size(1), nh = q.size(2), hd = q.size(3);
    const int nkv = k_cache.size(1), S = k_cache.size(2);
    TORCH_CHECK(T == 1, "attention: decode only (one new token per sequence)");
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes() && k_cache.size(0) == B && k_cache.size(3) == hd,
                "attention: caches must be [B, nkv, S, hd] matching q [B, 1, nh, hd]");
    TORCH_CHECK(nh % nkv == 0, "attention: query heads must be a multiple of KV heads");
    TORCH_CHECK(hd % 2 == 0 && hd <= 2 * 32 * ATT_MAX_PAIRS, "attention: head_dim must be even and <= 256");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "attention: caches must be contiguous");
    // eager: slices for the L valid keys; graph: slices for the whole cache (pos unknown here)
    const int L = pos_dev ? S : (int)pos + 1;
    if (!pos_dev) TORCH_CHECK(pos >= 0 && L <= S, "attention: pos outside the cache");
    const int splits = (L + ATT_CHUNK - 1) / ATT_CHUNK;
    TORCH_CHECK(splits <= 65535, "attention: context too long for gridDim.z");

    auto qc = q.contiguous();
    auto out = torch::empty({B, 1, nh * hd}, q.options());
    // scratch for the slices' partial results (only when there is something to merge)
    torch::Tensor part;
    if (splits > 1) part = torch::empty({B, nh, splits, hd + 2}, q.options().dtype(at::kFloat));
    auto bf = [](const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
    auto stream = at::cuda::getCurrentCUDAStream();

    auto qp = bf(qc), kp = bf(k_cache), vp = bf(v_cache), op = bf(out);
    float* pp = splits > 1 ? part.data_ptr<float>() : nullptr;
    const float sc = 1.0f / sqrtf((float)hd);
    const bool aligned = ((reinterpret_cast<uintptr_t>(qp) | reinterpret_cast<uintptr_t>(kp) |
                           reinterpret_cast<uintptr_t>(vp)) & 15) == 0;
    if (hd == 128 && aligned) {
        attention_hd128_kernel<<<dim3(nh, B, splits), ATT_THREADS, 0, stream>>>(
            qp, kp, vp, op, pp, nh, nkv, S, L, sc, pos_dev);
    } else {
        attention_kernel<<<dim3(nh, B, splits), ATT_THREADS, 0, stream>>>(
            qp, kp, vp, op, pp, nh, nkv, S, hd, L, sc, pos_dev);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        attention_merge_kernel<<<dim3(nh, B), 128, 0, stream>>>(part.data_ptr<float>(), op, nh, hd, splits, L, pos_dev);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

// eager: pos is a Python int
torch::Tensor attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, int64_t pos) {
    return attention_launch(q, k_cache, v_cache, pos, nullptr);
}

// CUDA graph: pos is an int64 GPU tensor [1], read by the kernels at run time
torch::Tensor attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor pos) {
    TORCH_CHECK(pos.is_cuda() && pos.scalar_type() == at::kLong && pos.numel() == 1,
                "attention: pos tensor must be int64 [1] on the GPU");
    return attention_launch(q, k_cache, v_cache, 0, pos.data_ptr<int64_t>());
}
