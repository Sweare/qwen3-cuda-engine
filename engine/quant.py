"""Weight-only quantization formats for the decode GEMV kernels.

    w8: int8, symmetric, one fp16 scale per output row     w[n, k] ~ q[n, k] * scale[n]
    w4: int4, symmetric, one fp16 scale per group of G=128 consecutive k in a row
        w[n, k] ~ (nibble - 8) * scale[n, k // G], two weights per byte:
        byte j of row n holds k = 2j in the LOW nibble and k = 2j + 1 in the HIGH nibble.

Round-to-nearest (RTN) with absmax scales: the simplest baseline. Better methods only change
how q and scale are chosen; the stored format and the kernels stay. One is implemented:
"w4awq" (engine/awq.py) rescales and clips the bf16 weights using calibration data, then
stores them with quantize_w4 below.

Bytes per weight: bf16 2, w8 1 + 2/K (scale), w4 0.5 + 2/128 = 0.516.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

GROUP = 128


@dataclass
class QWeight:
    """A quantized [N, K] linear weight. `bits` picks the op: linear_w8 / linear_w4."""
    q: torch.Tensor          # w8: int8 [N, K]   w4: uint8 [N, K // 2] (packed nibbles)
    scale: torch.Tensor      # w8: fp16 [N]      w4: fp16 [N, K // GROUP]
    bits: int

    @property
    def shape(self):
        N = self.q.shape[0]
        return (N, self.q.shape[1] * (2 if self.bits == 4 else 1))

    def nbytes(self) -> int:
        return self.q.numel() * self.q.element_size() + self.scale.numel() * self.scale.element_size()

    def dequant(self) -> torch.Tensor:
        return dequant_w8(self.q, self.scale) if self.bits == 8 else dequant_w4(self.q, self.scale)


def quantize_w8(w: torch.Tensor) -> QWeight:
    wf = w.float()
    scale = (wf.abs().amax(dim=1) / 127).clamp(min=1e-8).half()
    q = torch.round(wf / scale.float()[:, None]).clamp(-127, 127).to(torch.int8)
    return QWeight(q=q.contiguous(), scale=scale.contiguous(), bits=8)


def quantize_w4(w: torch.Tensor, group: int = GROUP) -> QWeight:
    N, K = w.shape
    assert K % group == 0 and K % 2 == 0, f"K={K} must be a multiple of the group size {group}"
    wg = w.float().view(N, K // group, group)
    scale = (wg.abs().amax(dim=2) / 7).clamp(min=1e-8).half()                  # [N, K/G]
    q = torch.round(wg / scale.float()[:, :, None]).clamp(-8, 7).view(N, K)   # -8 .. 7
    u = (q + 8).to(torch.uint8)                                               # 0 .. 15
    packed = u[:, 0::2] | (u[:, 1::2] << 4)                                   # low = even k
    return QWeight(q=packed.contiguous(), scale=scale.contiguous(), bits=4)


def dequant_w8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.float() * scale.float()[:, None]).to(torch.bfloat16)


def dequant_w4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    N, Kh = packed.shape
    K, G = 2 * Kh, 2 * Kh // scale.shape[1]
    lo = (packed & 0xF).to(torch.int16) - 8
    hi = (packed >> 4).to(torch.int16) - 8
    q = torch.stack((lo, hi), dim=2).view(N, K).float()                       # interleave back
    return (q.view(N, K // G, G) * scale.float()[:, :, None]).view(N, K).to(torch.bfloat16)


def quantize(w: torch.Tensor, fmt: str) -> QWeight:
    return {"w8": quantize_w8, "w4": quantize_w4}[fmt](w)
