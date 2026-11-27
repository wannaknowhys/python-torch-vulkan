"""CPU torch backend (Step 5).

The same manual-loop driver as backends.torch_cuda.TorchBackend, on CPU in
float32. This is the 0.8B FP32 eager path the step8 / GRPO CPU recompute
already ran -- no new model code, only the device + dtype change. It is
slow (one full 24-layer forward per token, no GPU) and is meant for short
tasks / offline analysis / the three-backend conformance check, not for
the 22-task pilot: long generations (2048 tokens) are not dispatched to
CPU (see dispatch/queue.py backend_hint rules).

Date note (2026-11-27): implemented in Step 5 as the parametrized torch
backend rather than left as NotImplementedError, because the cuda backend
already carries the whole manual loop and the CPU change is device +
dtype only. If the CPU conformance run shows a systematic (non-numerical)
divergence, that is recorded as the cpu result -- see the conformance
report, not this file.
"""

from __future__ import annotations

import torch

from .torch_cuda import TorchBackend

__all__ = ["CpuBackend"]


class CpuBackend(TorchBackend):
    """CPU torch backend (name 'cpu')."""

    name = "cpu"
    device = "cpu"
    torch_dtype = torch.float32
