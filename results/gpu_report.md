# GPU report: NVIDIA GeForce RTX 4070 SUPER

Generated 2026-12-09T09:59:49 · driver 621.01 · torch 2.15.0+cu134 (CUDA 13.4) · WSL

## Device

| Property | Value |
| --- | --- |
| compute_capability | 8.9 |
| sm_count | 56 |
| l2_cache_mb | 48.0 |
| vram_gb | 11.99 |
| memory_bus_width_bits | 192 |
| max_sm_clock_mhz | 3105 |
| max_mem_clock_mhz | 10501 |
| power_limit_w | 220.0 |
| pcie_max_gen | 4 |
| pcie_max_width | 16 |

## Memory bandwidth (1 GB buffers)

Memory clock under load: 10251 MHz, ceiling at that clock 492.0 GB/s, spec 504.2 GB/s.

| Test | GB/s | % of spec | % of clock ceiling |
| --- | --- | --- | --- |
| Copy (read + write) | 433.3 | 85.9 | 88.1 |
| Read only (sum) | 476.8 | 94.6 | 96.9 |
| Write only (fill) | 468.5 | 92.9 | 95.2 |

Copy sweep:

| MB | GB/s |
| --- | --- |
| 1 | 66.1 |
| 2 | 132.1 |
| 4 | 201.0 |
| 8 | 468.1 |
| 16 | 963.8 |
| 32 | 481.9 |
| 64 | 431.2 |
| 128 | 433.3 |
| 256 | 434.0 |
| 512 | 433.1 |
| 1024 | 433.9 |

## Compute (8192x8192 matmul)

| Run | TFLOPS | % of spec | SM MHz under load | % of spec at that clock | Intensity | Hardware | Kernel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp32_cuda_cores | 21.0 | 59.2 | 1920 | 76.3 | 1,365 | CUDA cores | `void cutlass::Kernel2<cutlass_80_simt_sgemm_256x128_8x4_nn_align1>(cutlass_80_simt_sgemm_256x128_8x4_nn_align1::Params)` |
| tf32_tensor | 36.3 | 102.3 | 2595 | 97.6 | 1,365 | tensor cores | `void cutlass::Kernel2<cutlass_80_tensorop_s1688gemm_256x128_16x3_nn_align4>(cutlass_80_tensorop_s1688gemm_256x128_16x3_nn_align4::Params)` |
| fp16_tensor | 71.5 | 100.8 | 2610 | 95.6 | 2,731 | tensor cores | `ampere_fp16_s16816gemm_fp16_256x128_ldg8_f2f_stages_32x3_nn` |
| bf16_tensor | 72.4 | 102.0 | 2640 | 95.6 | 2,731 | tensor cores | `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nn` |

## Ridge points (using read bandwidth)

| Precision | FLOP/byte |
| --- | --- |
| fp32_cuda_cores | 44 |
| tf32_tensor | 76 |
| fp16_tensor | 150 |
| bf16_tensor | 152 |

## Roofline sweep (square FP16 matmul)

| N | Intensity | Predicted TFLOPS | Measured TFLOPS | us/call | Bound |
| --- | --- | --- | --- | --- | --- |
| 128 | 43 | 20.3 | 0.1 | 32.3 | memory |
| 256 | 85 | 40.7 | 1.1 | 31.2 | memory |
| 512 | 171 | 71.5 | 7.4 | 36.2 | compute |
| 1024 | 341 | 71.5 | 50.4 | 42.6 | compute |
| 2048 | 683 | 71.5 | 66.0 | 260.3 | compute |
| 4096 | 1365 | 71.5 | 69.0 | 1992.8 | compute |
| 8192 | 2731 | 71.5 | 72.8 | 15097.0 | compute |

## Decode shape: (B x 4096) @ (4096 x 16384) FP16

| B | Intensity | Predicted TFLOPS | Measured TFLOPS | Effective GB/s | us/call |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.0 | 0.48 | 0.46 | 459 | 292.6 |
| 2 | 2.0 | 0.95 | 0.91 | 454 | 295.9 |
| 4 | 4.0 | 1.91 | 1.80 | 450 | 298.8 |
| 8 | 8.0 | 3.81 | 3.55 | 445 | 302.2 |
| 16 | 15.9 | 7.59 | 6.94 | 436 | 309.3 |
| 32 | 31.7 | 15.11 | 14.67 | 463 | 292.9 |
| 64 | 62.8 | 29.93 | 28.17 | 449 | 304.9 |
| 128 | 123.2 | 58.74 | 53.14 | 431 | 323.3 |
| 256 | 237.4 | 71.52 | 64.31 | 271 | 534.3 |
| 512 | 442.8 | 71.52 | 65.05 | 147 | 1056.4 |
| 1024 | 780.2 | 71.52 | 68.84 | 88 | 1996.6 |

## Launch cost (tiny in-place add, per op)

| Path | us/op |
| --- | --- |
| CPU-only dispatch | 1.83 |
| Eager, GPU events | 14.66 |
| Eager, wall clock | 14.53 |
| CUDA graph replay | 0.71 |

## Sustained run

| Test | First 5 s | Sustained | Worst slice | Peak C | Avg W | SM MHz | Energy | Efficiency | Throttle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| matmul_fp16 | 71.5 TFLOPS | 71.1 TFLOPS | 70.8 | 80 | 220 | 2595-2625 | 13,193 J | 325.0 GFLOP/J | ['sw_power_cap'] |
| copy | 429.1 GB/s | 428.9 GB/s | 418.3 | 57 | 126 | 2730-2730 | 7,611 J | 3.4 GB/J | [] |

## Host <-> GPU (256 MB)

| Direction | Memory | GB/s |
| --- | --- | --- |
| RAM -> GPU | pageable | 17.3 |
| RAM -> GPU | pinned | 26.6 |
| GPU -> RAM | pageable | 16.0 |
| GPU -> RAM | pinned | 26.1 |

PCIe under load: gen 4 x16 (theoretical 31.5 GB/s). VRAM is 17.9x faster than pinned RAM->GPU.

## Model capacity (free VRAM 11.43 GB, usable 10.29 GB, bandwidth 477 GB/s)

| Model | Precision | Weights GB | KV KB/token | Max context | Max tok/s (short ctx) | Max tok/s (4k ctx) | Est. tok/s with RAM offload |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | fp16 | 0.98 | 12 | 757,597 | 487 | 463 | n/a |
| Qwen2.5-0.5B | int4 | 0.24 | 12 | 817,412 | 1,946 | 1,615 | n/a |
| Llama-3.2-1B | fp16 | 2.48 | 32 | 238,322 | 192 | 182 | n/a |
| Llama-3.2-1B | int4 | 0.62 | 32 | 295,085 | 769 | 632 | n/a |
| Llama-3.2-3B | fp16 | 6.42 | 112 | 33,738 | 74 | 69 | n/a |
| Llama-3.2-3B | int4 | 1.60 | 112 | 75,721 | 297 | 230 | n/a |
| Llama-3.1-8B | fp16 | 16.06 | 128 | 0 | n/a | n/a | 3.9 |
| Llama-3.1-8B | int4 | 4.01 | 128 | 47,869 | 119 | 105 | n/a |

Max tok/s is an upper bound: bandwidth / bytes read per token (batch 1, no launch overhead).
