# weight_residency_vk.py — weight-resident, graph-reused mm on RX 590 Vulkan
# Standalone (shares the GgmlVk loader with fp16_probe_vk.py, copied here so
# each probe file runs on its own). No model is loaded. F32 first; F16 resident
# is attempted as a second variant and reported honestly if it fails.
#
# Design (vs custom_op_mm_vk.py, which rebuilt ctx+graph+buffer per call):
#   - One backend, one ggml ctx (no_alloc), one graph, one buffer, created once.
#   - Weight tensor A is tensor_set ONCE and stays in the Vulkan buffer.
#   - Per call only: tensor_set B (activation HtoD), graph_compute,
#     tensor_get C (DtoH). No re-init, no re-alloc, no re-build.
#   - Timing: warmup 3 calls (shader compile), then 10 timed calls;
#     median/mean/min reported, plus a per-phase breakdown (set/compute/get)
#     and a per-call-rebuild baseline measured in the SAME process for fairness.
#   - VRAM: weight bytes + B/C bytes recorded; device free/total read before
#     and after creating the resident instance (note: ggml suballocates in
#     1 GiB blocks by default, so the free-delta may be block-granular or 0).
import config  # local paths (see config.py)
import ctypes
import os
import statistics
import sys
import time

import numpy as np

BIN_DIR = str(config.GGML_BIN_DIR)
GGML_F32 = 0  # ggml.h:390
GGML_F16 = 1  # ggml.h:391

os.environ.setdefault("GGML_VK_VISIBLE_DEVICES", "0")


class GgmlInitParams(ctypes.Structure):
    _fields_ = [
        ("mem_size", ctypes.c_size_t),
        ("mem_buffer", ctypes.c_void_p),
        ("no_alloc", ctypes.c_bool),
    ]


def _load(name):
    return ctypes.CDLL(os.path.join(BIN_DIR, name))


class GgmlVk:
    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("this script targets the Windows host (ggml Vulkan DLLs)")
        os.add_dll_directory(BIN_DIR)
        self.base = _load("ggml-base.dll")
        try:
            self.ggml_dll = _load("ggml.dll")
        except OSError as e:
            print(f"[warn] ggml.dll failed to load (not needed): {e}")
            self.ggml_dll = None
        self.vk = _load("ggml-vulkan.dll")
        b = self.base
        b.ggml_version.restype = ctypes.c_char_p
        b.ggml_version.argtypes = []
        b.ggml_init.restype = ctypes.c_void_p
        b.ggml_init.argtypes = [GgmlInitParams]
        b.ggml_free.restype = None
        b.ggml_free.argtypes = [ctypes.c_void_p]
        b.ggml_new_tensor_2d.restype = ctypes.c_void_p
        b.ggml_new_tensor_2d.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                         ctypes.c_int64, ctypes.c_int64]
        b.ggml_mul_mat.restype = ctypes.c_void_p
        b.ggml_mul_mat.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_new_graph.restype = ctypes.c_void_p
        b.ggml_new_graph.argtypes = [ctypes.c_void_p]
        b.ggml_build_forward_expand.restype = None
        b.ggml_build_forward_expand.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_backend_alloc_ctx_tensors.restype = ctypes.c_void_p
        b.ggml_backend_alloc_ctx_tensors.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_backend_tensor_set.restype = None
        b.ggml_backend_tensor_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                              ctypes.c_size_t, ctypes.c_size_t]
        b.ggml_backend_tensor_get.restype = None
        b.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                              ctypes.c_size_t, ctypes.c_size_t]
        b.ggml_backend_graph_compute.restype = ctypes.c_int
        b.ggml_backend_graph_compute.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_backend_supports_op.restype = ctypes.c_bool
        b.ggml_backend_supports_op.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_backend_free.restype = None
        b.ggml_backend_free.argtypes = [ctypes.c_void_p]
        try:
            b.ggml_backend_buffer_free.restype = None
            b.ggml_backend_buffer_free.argtypes = [ctypes.c_void_p]
            self._buffer_free = b.ggml_backend_buffer_free
        except AttributeError:
            self._buffer_free = None
        v = self.vk
        v.ggml_backend_vk_init.restype = ctypes.c_void_p
        v.ggml_backend_vk_init.argtypes = [ctypes.c_size_t]
        v.ggml_backend_vk_get_device_count.restype = ctypes.c_int
        v.ggml_backend_vk_get_device_count.argtypes = []
        v.ggml_backend_vk_get_device_description.restype = None
        v.ggml_backend_vk_get_device_description.argtypes = [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        v.ggml_backend_vk_get_device_memory.restype = None
        v.ggml_backend_vk_get_device_memory.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        v.ggml_backend_is_vk.restype = ctypes.c_bool
        v.ggml_backend_is_vk.argtypes = [ctypes.c_void_p]

        self.ggml_version = b.ggml_version().decode()
        self.device_count = v.ggml_backend_vk_get_device_count()
        desc = ctypes.create_string_buffer(256)
        v.ggml_backend_vk_get_device_description(0, desc, 256)
        self.device_desc = desc.value.decode(errors="replace")
        self.backend = v.ggml_backend_vk_init(0)
        if not self.backend:
            raise RuntimeError("ggml_backend_vk_init(0) returned NULL")
        self.is_vk = bool(v.ggml_backend_is_vk(self.backend))
        self.last_supports_op = None

    def device_memory(self):
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.vk.ggml_backend_vk_get_device_memory(
            0, ctypes.byref(free_b), ctypes.byref(total_b))
        return free_b.value, total_b.value

    def mm_once(self, p, q, p_type, q_type):
        """Per-call rebuild baseline (same as custom_op_mm_vk.py)."""
        p = np.ascontiguousarray(p)
        q = np.ascontiguousarray(q)
        P, Q = p.shape
        Q2, R = q.shape
        b = self.base
        params = GgmlInitParams(4 * 1024 * 1024, None, True)
        ctx = b.ggml_init(params)
        buf = None
        try:
            A = b.ggml_new_tensor_2d(ctx, q_type, Q, R)
            B = b.ggml_new_tensor_2d(ctx, p_type, Q, P)
            C = b.ggml_mul_mat(ctx, A, B)
            self.last_supports_op = bool(b.ggml_backend_supports_op(self.backend, C))
            if not self.last_supports_op:
                raise RuntimeError("supports_op(mul_mat) == false")
            graph = b.ggml_new_graph(ctx)
            b.ggml_build_forward_expand(graph, C)
            buf = b.ggml_backend_alloc_ctx_tensors(ctx, self.backend)
            q_t = np.ascontiguousarray(q.T)
            b.ggml_backend_tensor_set(A, q_t.ctypes.data_as(ctypes.c_void_p), 0, q_t.nbytes)
            b.ggml_backend_tensor_set(B, p.ctypes.data_as(ctypes.c_void_p), 0, p.nbytes)
            status = b.ggml_backend_graph_compute(self.backend, graph)
            if status != 0:
                raise RuntimeError(f"graph_compute status {status}")
            out = np.empty((P, R), dtype=np.float32)
            b.ggml_backend_tensor_get(C, out.ctypes.data_as(ctypes.c_void_p), 0, out.nbytes)
            return out
        finally:
            if buf and self._buffer_free is not None:
                self._buffer_free(buf)
            b.ggml_free(ctx)


class ResidentMm:
    """Weight-resident mm: A (weight) uploaded once; B/C/graph/buffer reused."""

    def __init__(self, vk, weight, w_type):
        """weight: torch-semantics W (K,N) numpy, dtype per w_type.
        Stored in ggml as A with data = W.T contiguous."""
        self.vk = vk
        self.w_type = w_type
        b = vk.base
        K, N = weight.shape
        self.K, self.N = K, N
        self.weight_bytes = int(weight.nbytes)
        self.ctx = b.ggml_init(GgmlInitParams(4 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        try:
            # A_ggml ne=[K, N], row-major data (N,K) == W.T
            self.A = b.ggml_new_tensor_2d(self.ctx, w_type, K, N)
            # B placeholder: activation X (M,K); M is fixed at construction.
            self.B = None
            self.C = None
            self.graph = None
            self._weight_t = np.ascontiguousarray(weight.T)
        except Exception:
            b.ggml_free(self.ctx)
            raise

    def bind_activation_shape(self, M):
        """Create B (M,K), C = mul_mat(A,B), graph, and allocate once."""
        b = self.vk.base
        self.M = M
        self.B = b.ggml_new_tensor_2d(self.ctx, GGML_F32, self.K, M)
        self.C = b.ggml_mul_mat(self.ctx, self.A, self.B)
        if not (self.B and self.C):
            raise RuntimeError("ggml_new_tensor_2d / ggml_mul_mat returned NULL")
        self.vk.last_supports_op = bool(
            b.ggml_backend_supports_op(self.vk.backend, self.C))
        if not self.vk.last_supports_op:
            raise RuntimeError("supports_op(mul_mat resident) == false")
        self.graph = b.ggml_new_graph(self.ctx)
        b.ggml_build_forward_expand(self.graph, self.C)
        self.buf = b.ggml_backend_alloc_ctx_tensors(self.ctx, self.vk.backend)
        if not self.buf:
            raise RuntimeError("alloc_ctx_tensors returned NULL")
        # Weight upload: once, here. B is uploaded per call.
        b.ggml_backend_tensor_set(
            self.A, self._weight_t.ctypes.data_as(ctypes.c_void_p),
            0, self._weight_t.nbytes)
        self.act_bytes = int(M * self.K * 4)
        self.out_bytes = int(M * self.N * 4)

    def run(self, x_f32, time_phases=False):
        """x_f32: activation (M,K) F32. Returns (out F32, phases_ms dict|None)."""
        b = self.vk.base
        x = np.ascontiguousarray(x_f32, dtype=np.float32)
        t0 = time.perf_counter()
        b.ggml_backend_tensor_set(
            self.B, x.ctypes.data_as(ctypes.c_void_p), 0, x.nbytes)
        t1 = time.perf_counter()
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        t2 = time.perf_counter()
        if status != 0:
            raise RuntimeError(f"graph_compute status {status}")
        out = np.empty((self.M, self.N), dtype=np.float32)
        b.ggml_backend_tensor_get(
            self.C, out.ctypes.data_as(ctypes.c_void_p), 0, out.nbytes)
        t3 = time.perf_counter()
        phases = None
        if time_phases:
            phases = {"set_ms": (t1 - t0) * 1e3,
                      "compute_ms": (t2 - t1) * 1e3,
                      "get_ms": (t3 - t2) * 1e3}
        return out, phases

    def close(self):
        b = self.vk.base
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.ctx:
            b.ggml_free(self.ctx)
            self.ctx = None


def fmt_stats(times_ms):
    return (f"median={statistics.median(times_ms):.2f} "
            f"mean={statistics.mean(times_ms):.2f} "
            f"min={min(times_ms):.2f} max={max(times_ms):.2f}")


def bench_resident(vk, name, M, K, N, w_type, w_dtype, rng, n_timed=10):
    print(f"--- resident {name}: X({M},{K}) @ W({K},{N}) "
          f"weight_dtype={'F16' if w_type == GGML_F16 else 'F32'} ---")
    W = rng.standard_normal((K, N)).astype(w_dtype)
    X = rng.standard_normal((M, K)).astype(np.float32)
    ref = X @ W.astype(np.float32)
    free_before, total = vk.device_memory()
    res = ResidentMm(vk, W, w_type)
    res.bind_activation_shape(M)
    free_after, _ = vk.device_memory()
    print(f"weight_bytes={res.weight_bytes} act_bytes={res.act_bytes} "
          f"out_bytes={res.out_bytes} supports_op={vk.last_supports_op}")
    print(f"device_free_MiB before={free_before/1048576:.0f} "
          f"after_bind={free_after/1048576:.0f} "
          f"delta_MiB={(free_before-free_after)/1048576:.1f} "
          f"(ggml suballocates in 1GiB blocks; delta may be 0/block-granular)")
    # Correctness on first call, then warmup, then timed calls with fresh X.
    out, _ = res.run(X)
    max_abs = float(np.abs(out - ref).max())
    tol = 1e-2 if w_type == GGML_F16 else 1e-4
    print(f"correctness first-call max_abs_diff={max_abs:.3e} tol={tol:.0e} "
          f"pass={max_abs < tol}")
    for _ in range(3):  # warmup (shader compile already done, but be safe)
        res.run(rng.standard_normal((M, K)).astype(np.float32))
    times, phases = [], []
    for _ in range(n_timed):
        xi = rng.standard_normal((M, K)).astype(np.float32)
        t0 = time.perf_counter()
        out, ph = res.run(xi, time_phases=True)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)
        phases.append(ph)
    print(f"resident timed_ms[{n_timed}] {fmt_stats(times)}")
    med_ph = {k: statistics.median([p[k] for p in phases]) for k in phases[0]}
    print(f"resident per-phase median_ms: set={med_ph['set_ms']:.2f} "
          f"compute={med_ph['compute_ms']:.2f} get={med_ph['get_ms']:.2f}")
    # Per-call rebuild baseline, same shapes, same process.
    base_times = []
    for _ in range(n_timed):
        xi = rng.standard_normal((M, K)).astype(np.float32)
        t0 = time.perf_counter()
        vk.mm_once(xi, W, GGML_F32, w_type)
        base_times.append((time.perf_counter() - t0) * 1e3)
    print(f"rebuild-per-call timed_ms[{n_timed}] {fmt_stats(base_times)}")
    print(f"speedup resident vs rebuild (median): "
          f"{statistics.median(base_times)/statistics.median(times):.2f}x")
    res.close()
    return max_abs < tol


def main():
    vk = GgmlVk()
    print(f"ggml_version={vk.ggml_version}")
    print(f"vk_device_count={vk.device_count} vk_device_0={vk.device_desc} "
          f"backend_is_vk={vk.is_vk}")
    rng = np.random.default_rng(2026)
    ok = True
    # F32 resident, the two sizes from the task (256 + 512).
    ok &= bench_resident(vk, "f32-256", 256, 256, 256, GGML_F32, np.float32, rng)
    ok &= bench_resident(vk, "f32-512", 512, 512, 512, GGML_F32, np.float32, rng)
    # F16 weight resident (activation stays F32): attempted, reported honestly.
    try:
        ok &= bench_resident(vk, "f16w-256", 256, 256, 256, GGML_F16, np.float16, rng)
    except Exception as e:
        print(f"[f16w-256] FAILED (resident F16 weight): {type(e).__name__}: {e}")
        ok = False
    print(f"ALL_PASS={bool(ok)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
