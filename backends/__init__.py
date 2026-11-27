"""backends -- per-device dumb drivers (Step 5).

The job imports this package (never the other way round): the job is the
composition root -- it imports core and backends and wires them together.
No module in this package imports core.

    from backends import get_backend
    backend = get_backend("vulkan", backend_dir)  # or "cuda" / "cpu"
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from .base import Backend

__all__ = ["Backend", "get_backend"]

_MODULES = {
    "vulkan": ("backends.ggml_vulkan", "VulkanBackend"),
    "cuda": ("backends.torch_cuda", "CudaBackend"),
    "cpu": ("backends.torch_cpu", "CpuBackend"),
}


def get_backend(name: str, backend_dir: Path | str | None = None) -> Backend:
    """Build a backend by name ('vulkan' | 'cuda' | 'cpu').

    `backend_dir` is the python-torch-vulkan repo dir; when given it is put
    first on sys.path so `import backends...` resolves here. The returned
    backend is unloaded -- the caller still calls load().
    """
    if name not in _MODULES:
        raise ValueError(f"unknown backend {name!r} (want one of {sorted(_MODULES)})")
    if backend_dir is not None:
        bd = str(Path(backend_dir))
        if bd not in sys.path:
            sys.path.insert(0, bd)
    mod_name, cls_name = _MODULES[name]
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)()
