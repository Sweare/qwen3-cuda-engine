"""JIT-build kernels/*.cu (+ bindings.cpp) into one PyTorch extension.

Each kernel file exposes a host function that takes/returns torch.Tensor; bindings.cpp
registers them with pybind11 under the op name (e.g. "rmsnorm"). ops.py asks get(name)
and falls back to the PyTorch reference when it returns None.

Build output is cached under ~/.cache/torch_extensions; it rebuilds when a source changes.
"""
from __future__ import annotations

import os
from functools import cache
from pathlib import Path

KERNELS = Path(__file__).resolve().parents[1] / "kernels"


@cache
def lib():
    """The compiled extension, or None if there is nothing to build yet."""
    sources = sorted(str(p) for p in KERNELS.glob("*.cu"))
    if not sources:
        return None
    bindings = KERNELS / "bindings.cpp"
    if bindings.exists():
        sources.append(str(bindings))
    from torch.utils.cpp_extension import load
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")  # RTX 4070 SUPER; avoids building for every arch
    return load(
        name="qwen3_kernels",
        sources=sources,
        extra_include_paths=[str(KERNELS)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=bool(os.environ.get("VERBOSE_BUILD")),
    )


def get(name: str):
    """The CUDA implementation of op `name`, or None if not written yet."""
    l = lib()
    return getattr(l, name, None) if l is not None else None
