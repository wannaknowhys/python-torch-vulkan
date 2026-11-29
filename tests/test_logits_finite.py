"""Unit tests for the logits finiteness check (backends/base.py).

Runs on CPU with no GPU and no torch: it imports only backends.base
(numpy + stdlib) and reads the two backend modules as source text for
the wiring check. Run from the python-torch-vulkan repo root:

    python tests/test_logits_finite.py

Exit 0 = all pass. The check was added for the Vulkan large-ctx NaN
(2026-11-29, ggml soft_max_large max-reduction bug): all 248,320
logits NaN at the first decode step, silently completing before.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from backends.base import Backend, NonFiniteLogitsError, check_logits_finite


def test_finite_passes():
    logits = np.zeros(248320, dtype=np.float32)
    assert check_logits_finite(logits, backend_name="vulkan", tok_id=1, pos=0) is None
    logits = np.random.default_rng(0).normal(size=248320).astype(np.float32)
    assert check_logits_finite(logits, backend_name="vulkan", tok_id=1, pos=0) is None


def test_nan_raises():
    logits = np.zeros(248320, dtype=np.float32)
    logits[12345] = np.nan
    try:
        check_logits_finite(logits, backend_name="vulkan", tok_id=7, pos=16384)
    except NonFiniteLogitsError as exc:
        msg = str(exc)
        assert "vulkan" in msg and "tok=7" in msg and "pos=16384" in msg
        assert "1/248320" in msg and "12345" in msg
    else:
        raise AssertionError("NaN logits did not raise")


def test_inf_raises():
    for val in (np.inf, -np.inf):
        logits = np.zeros(100, dtype=np.float32)
        logits[3] = val
        try:
            check_logits_finite(logits, backend_name="cuda", tok_id=2, pos=5)
        except NonFiniteLogitsError:
            pass
        else:
            raise AssertionError("inf logits did not raise")


def test_all_nan_like_the_bug():
    # The real bug: all 248,320 logits NaN at the first decode step.
    logits = np.full(248320, np.nan, dtype=np.float32)
    try:
        check_logits_finite(logits, backend_name="vulkan", tok_id=0, pos=0)
    except NonFiniteLogitsError as exc:
        assert "248320/248320" in str(exc)
    else:
        raise AssertionError("all-NaN logits did not raise")


class _FakeBackend(Backend):
    """Minimal backend whose decode_step calls the check, like the real ones."""

    name = "fake"

    def load(self, model_dir, config=None):
        pass

    def prepare(self, ctx):
        pass

    def prefill(self, prompt_ids):
        raise NotImplementedError

    def decode_step(self, tok_id, pos):
        logits = np.full(248320, np.nan, dtype=np.float32)
        check_logits_finite(logits, backend_name=self.name,
                            tok_id=int(tok_id), pos=int(pos))
        raise AssertionError("unreachable: check must raise first")

    def set_steer(self, layer, vec_or_zero):
        pass

    def reset(self):
        pass

    def unprepare(self):
        pass

    def close(self):
        pass


def test_fake_backend_decode_step_raises():
    be = _FakeBackend()
    try:
        be.decode_step(0, 0)
    except NonFiniteLogitsError as exc:
        assert "fake" in str(exc)
    else:
        raise AssertionError("fake decode_step did not raise on NaN logits")


def test_real_backends_call_the_check():
    # Static wiring proof (no GPU): each real backend's decode_step
    # must contain a call to check_logits_finite.
    import ast
    for rel in ("backends/ggml_vulkan.py", "backends/torch_cuda.py"):
        src = (REPO / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "decode_step":
                calls = [n for n in ast.walk(node)
                         if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Name)
                         and n.func.id == "check_logits_finite"]
                assert calls, rel + ": decode_step does not call check_logits_finite"
                break
        else:
            raise AssertionError(rel + ": no decode_step found")


def main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS " + fn.__name__)
    print(str(len(tests)) + " PASS / 0 FAIL")


if __name__ == "__main__":
    main()
