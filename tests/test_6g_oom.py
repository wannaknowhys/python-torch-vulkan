"""Unit test for the 6g mid-task OOM predicate (dispatch/worker.py).

Runs on CPU with no GPU and no torch: is_oom_error is message /
class-name based (the worker never imports a backend module), so the
torch OutOfMemoryError case is exercised with a same-named stand-in
class, and the ggml alloc-failure messages with plain RuntimeErrors.

Run from the python-torch-vulkan repo root:

    python tests/test_6g_oom.py

Exit 0 = all pass. The mid-task OOM path (re-probe + report + exit so
the supervisor migrates the row) is exercised live only through the
predicate: a live OOM is not triggered (it would destabilise the host),
so the re-probe + exit wiring is verified by the serve() code path
reading, not by a live OOM -- see the 6g phase record.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dispatch.worker import is_oom_error

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


class OutOfMemoryError(Exception):
    """Stand-in for torch.OutOfMemoryError (same class name)."""


class CUDAOutOfMemoryError(Exception):
    """Stand-in for torch.cuda.OutOfMemoryError (same class name)."""


def test_torch_oom():
    check("oom: torch OutOfMemoryError (by class name)",
          is_oom_error(OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB")))
    check("oom: torch.cuda OutOfMemoryError (by class name)",
          is_oom_error(CUDAOutOfMemoryError("CUDA out of memory")))
    check("oom: CUDA out of memory message (any type)",
          is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 15.77 GiB total capacity)")))
    check("oom: out of memory (lowercase, any type)",
          is_oom_error(RuntimeError("Out of memory while allocating tensor")))


def test_host_and_ggml_oom():
    check("oom: host MemoryError", is_oom_error(MemoryError("cannot allocate memory")))
    check("oom: ggml alloc_ctx_tensors returned NULL",
          is_oom_error(RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")))
    check("oom: ggml_init returned NULL",
          is_oom_error(RuntimeError("ggml_init returned NULL")))
    check("oom: ggml_new_tensor_2d returned NULL",
          is_oom_error(RuntimeError("ggml_new_tensor_2d returned NULL")))
    check("oom: ggml_new_tensor_3d returned NULL",
          is_oom_error(RuntimeError("ggml_new_tensor_3d returned NULL")))


def test_not_oom():
    check("not-oom: plain RuntimeError",
          not is_oom_error(RuntimeError("something went wrong")))
    check("not-oom: ValueError", not is_oom_error(ValueError("bad value")))
    check("not-oom: ggml graph_compute failure is not an OOM",
          not is_oom_error(RuntimeError("graph_compute status 5 at pos 1234")))
    check("not-oom: non-finite logits error is not an OOM",
          not is_oom_error(RuntimeError("non-finite logits (vulkan tok=7 pos=16384)")))
    check("not-oom: feed validation failure is not an OOM",
          not is_oom_error(RuntimeError("DECODE_VALIDATION_FAIL")))
    check("not-oom: 'returned NULL' without an alloc word is not an OOM",
          not is_oom_error(RuntimeError("some_callback returned NULL")))


def main() -> int:
    print("== 6g OOM-predicate test (no model, no GPU) ==")
    test_torch_oom()
    test_host_and_ggml_oom()
    test_not_oom()
    if FAILURES:
        print(f"\n6g OOM TEST FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print(f"\n6g OOM TEST GREEN: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
