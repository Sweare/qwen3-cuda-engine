"""One decode step recorded once as a CUDA graph, then replayed for every token.

WHY
A decode step of Qwen3-4B launches ~550 kernels. Launched one by one from Python, each costs
CPU time (Python, PyTorch dispatch, the driver call; on WSL also the Windows driver path), and
the GPU sits idle whenever the CPU falls behind: profile_step measured the GPU idle for
46-59% of an eager step. A CUDA graph records the whole sequence of launches once; a replay
submits all of them with ONE call, and the GPU runs them back to back.

WHAT A GRAPH FREEZES (and how this file deals with each)
Replay repeats the recorded launches exactly: same kernels, same grid sizes, same POINTERS,
same int arguments. Anything that changes between steps must therefore live in GPU memory at
a fixed address, and be overwritten before each replay:
  - the input token ids        -> self.ids   [B, 1] int64, copied in before each replay
  - the position `pos`         -> self.pos   [1] int64, filled before each replay; every op that
                                  needs it reads it on the GPU (model.forward, kv_write.cu,
                                  attention.cu section 8)
  - the output logits          -> self.logits, the SAME tensor every step: use it (argmax / sample)
                                  before the next replay overwrites it
  - temporary tensors          -> allocated during capture from a private memory pool; replays
                                  reuse the same addresses
Things baked in at capture: the KV cache and rope tables (alloc_cache replaces them), the
weights, and which backend each op uses (ops.set_ops). The runner remembers those and
re-captures if any of them changed.

WHAT IT CAN'T DO: prefill. Its T (prompt length) changes per request, and shapes are frozen.
Prefill is one big step anyway: a few hundred launches spread over tens of milliseconds of
GPU work, so launch overhead hardly matters there.

    runner = DecodeGraph.for_model(model, batch)    # cached on the model
    runner.prepare(first_decode_pos)                # optional: capture before the clock starts
    logits = runner(tok, pos)                       # tok [B] or [B, 1] on the GPU, pos an int
"""
from __future__ import annotations

import torch

from engine import ops


class DecodeGraph:
    def __init__(self, model, batch: int):
        self.model, self.batch = model, batch
        dev = model.device
        self.ids = torch.zeros((batch, 1), dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.graph = self.logits = self.key = None

    @classmethod
    def for_model(cls, model, batch: int) -> "DecodeGraph":
        runner = getattr(model, "_decode_graph", None)
        if runner is None or runner.batch != batch:
            runner = model._decode_graph = cls(model, batch)
        return runner

    def _state(self):
        """Everything the recorded launches depend on besides ids and pos."""
        m = self.model
        return (m.k_cache.data_ptr(), m.v_cache.data_ptr(), m.k_cache.shape, m.cos.data_ptr(),
                tuple(sorted(ops.active().items())))

    @torch.inference_mode()
    def _capture(self):
        self.graph = self.logits = None              # free the old graph's memory pool first
        fwd = lambda: self.model.forward(self.ids, self.pos)
        # Warm-up on a side stream, as PyTorch recommends: the first calls do one-time work
        # (cuBLAS handles and workspaces, lazy initialization) that must not end up inside
        # the graph. It runs the real step at the current pos, so its KV-cache write is the
        # same one the replay will do.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fwd()
        torch.cuda.current_stream().wait_stream(s)
        # Capture: kernels are RECORDED, not run. Inside, no host syncs are allowed (no .item(),
        # .tolist(), printing a GPU tensor), which is why pos had to become a tensor.
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = fwd()
        self.key = self._state()

    @torch.inference_mode()
    def prepare(self, pos: int):
        """Capture now if needed (warm-up + recording cost ~0.1-0.3 s), so it isn't paid inside a
        timed request: vLLM likewise captures at startup. The warm-up runs a real step at `pos`
        with token 0 and writes that KV-cache slot; the first real decode step at `pos`
        overwrites it before anything reads it, so call this with the first decode position."""
        if self.graph is None or self.key != self._state():
            self.ids.zero_()
            self.pos.fill_(pos)
            self._capture()

    @torch.inference_mode()
    def __call__(self, tok: torch.Tensor, pos: int) -> torch.Tensor:
        """Logits [B, 1, V] for token ids tok at position pos. The returned tensor is reused by
        the next call: consume it first."""
        assert 0 <= pos < self.model.k_cache.shape[3], "pos outside the KV cache"
        self.ids.copy_(tok.view(self.batch, 1))      # GPU -> GPU copy, no host sync
        self.pos.fill_(pos)                          # one tiny kernel with pos as its argument
        if self.graph is None or self.key != self._state():
            self._capture()
        self.graph.replay()
        return self.logits
