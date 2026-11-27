# mlp-resident-vk.py -- M7: Qwen3.5-0.8B MLP with resident weights on RX 590 Vulkan
# One backend / one ggml ctx (no_alloc) / one graph / one buffer per seq length.
# gate/up/down weights (1024->3584, 1024->3584, 3584->1024, SwiGLU, no bias --
# the real Qwen linears have attention_bias=false) are HtoD-uploaded ONCE in
# bind(); each call only swaps the input tensor: tensor_set(X) -> graph_compute
# -> tensor_get(Y). No graph rebuild, no weight re-upload per call.
#
# Reuses the verified M5/M6 call chain (custom_op_mm_vk.py, weight_residency_vk.py,
# ops_linear_norm_glu_vk.py, 2026-11-26, ALL_PASS):
#   ggml_backend_vk_init(0) -> ggml_init(no_alloc=true) -> ggml_new_tensor_2d
#   -> ggml_mul_mat / ggml_swiglu_split -> ggml_build_forward_expand
#   -> ggml_backend_alloc_ctx_tensors -> tensor_set -> graph_compute -> tensor_get
# Hard constraints carried over (do not re-derive):
#   - ggml_mul_mat(A,B) = A @ B.T; torch X@W maps to A=W.T, B=X.
#   - alloc_ctx_tensors requires ctx no_alloc=true.
#   - ggml_swiglu_split(ctx, gate, up); single-tensor order would be [gate, up].
#   - RMSNorm is F32-only (ggml-vulkan.cpp:16534 assert) -- no RMSNorm here,
#     so the F16-weight variant is the same M5/M6-verified F32-activation x
#     F16-weight mm path (output still F32, ggml.c:3286). The F16 variant runs
#     in a subprocess probe anyway (MLP_PROBE=f16-mlp), so an abort there
#     cannot kill the F32 main run.
#   - No FLASH_ATTN anywhere; no model loaded; random weights, same scales
#     as M6 (X *0.1, W *0.05) so numbers compare directly with the M6
#     rebuild baseline (full MLP 32x1024 = 106.23 ms median, n_timed=5).
import config  # local paths (see config.py)
import ctypes
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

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
        b.ggml_swiglu_split.restype = ctypes.c_void_p
        b.ggml_swiglu_split.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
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
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        v.ggml_backend_vk_get_device_memory(0, ctypes.byref(free_b), ctypes.byref(total_b))
        self.device_free = free_b.value
        self.device_total = total_b.value
        self.backend = v.ggml_backend_vk_init(0)
        if not self.backend:
            raise RuntimeError("ggml_backend_vk_init(0) returned NULL")
        self.is_vk = bool(v.ggml_backend_is_vk(self.backend))

    def free_mib(self):
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.vk.ggml_backend_vk_get_device_memory(
            0, ctypes.byref(free_b), ctypes.byref(total_b))
        return free_b.value / 1048576.0, total_b.value / 1048576.0


# ---------------- generic per-call graph runner (M6 rebuild baseline) ----------------

class Graph:
    """One ggml ctx + one graph, built per call (correctness first)."""

    def __init__(self, vk, mem_size=16 * 1024 * 1024):
        self.vk = vk
        self.b = vk.base
        self.ctx = self.b.ggml_init(GgmlInitParams(mem_size, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.leaves = []  # (ptr, numpy array) in creation order
        self.buf = None

    def t2d(self, typ, ne0, ne1, data=None):
        p = self.b.ggml_new_tensor_2d(self.ctx, typ, ne0, ne1)
        if not p:
            raise RuntimeError("ggml_new_tensor_2d returned NULL")
        if data is not None:
            self.leaves.append((p, np.ascontiguousarray(data)))
        return p

    def run(self, out_ptr, out_shape, out_dtype=np.float32):
        b = self.b
        if not bool(b.ggml_backend_supports_op(self.vk.backend, out_ptr)):
            raise RuntimeError("ggml_backend_supports_op(final) == false on Vulkan")
        graph = b.ggml_new_graph(self.ctx)
        b.ggml_build_forward_expand(graph, out_ptr)
        self.buf = b.ggml_backend_alloc_ctx_tensors(self.ctx, self.vk.backend)
        if not self.buf:
            raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
        for ptr, arr in self.leaves:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        status = b.ggml_backend_graph_compute(self.vk.backend, graph)
        if status != 0:
            raise RuntimeError(f"ggml_backend_graph_compute returned status {status}")
        out = np.empty(out_shape, dtype=out_dtype)
        b.ggml_backend_tensor_get(out_ptr, out.ctypes.data_as(ctypes.c_void_p),
                                  0, out.nbytes)
        return out

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.ctx:
            self.b.ggml_free(self.ctx)
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def mm_graph(g, vk, W, B, w_type, x_type):
    """Graph-node matmul: W (K,N) numpy weight, B either a numpy activation
    (M,K) or an already-created ggml tensor pointer (activation side)."""
    K, N = W.shape
    dt_w = np.float16 if w_type == GGML_F16 else np.float32
    A = g.t2d(w_type, K, N, np.ascontiguousarray(W.astype(dt_w).T))
    if isinstance(B, (int,)):
        Bt = B
    else:
        M = B.shape[0]
        Bt = g.t2d(x_type, K, M, np.ascontiguousarray(B))
    return vk.base.ggml_mul_mat(g.ctx, A, Bt)


def mlp_fwd(vk, X, Wg, Wu, Wd, x_type=GGML_F32, w_type=GGML_F32):
    """Full Qwen MLP in one graph, rebuilt per call (M6 baseline)."""
    M = X.shape[0]
    N = Wd.shape[1]
    with Graph(vk) as g:
        G = mm_graph(g, vk, Wg, X, w_type, x_type)
        U = mm_graph(g, vk, Wu, X, w_type, x_type)
        H = vk.base.ggml_swiglu_split(g.ctx, G, U)
        Y = mm_graph(g, vk, Wd, H, w_type, GGML_F32)
        return g.run(Y, (M, N), np.float32)


# ---------------- resident MLP (M7) ----------------

class ResidentMLP:
    """One backend/ctx/graph/buffer per seq length. gate/up/down weights
    uploaded once in bind(); per call only the input X is swapped.

    Graph: G = Ag @ X ; U = Au @ X ; H = swiglu_split(G, U) ; Y = Ad @ H.
    Weight tensors are created in __init__ (ne=[K,N], data W.T -- the M6
    layout); the input tensor B and the graph are built in bind(M) because
    the input shape depends on M. Weights are tensor_set exactly once, in
    bind(), right after alloc_ctx_tensors.
    """

    def __init__(self, vk, Wg, Wu, Wd, w_type=GGML_F32):
        self.vk = vk
        self.b = vk.base
        self.w_type = w_type
        self.ctx = self.b.ggml_init(GgmlInitParams(16 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.graph = None
        self.M = None
        dt_w = np.float16 if w_type == GGML_F16 else np.float32
        # ne=[K,N] with data W.T (M6-verified layout: ggml (ne0=k, ne1=n) = W[k,n])
        self.Ag = self.b.ggml_new_tensor_2d(self.ctx, w_type, 1024, 3584)
        self.Au = self.b.ggml_new_tensor_2d(self.ctx, w_type, 1024, 3584)
        self.Ad = self.b.ggml_new_tensor_2d(self.ctx, w_type, 3584, 1024)
        self._wg_t = np.ascontiguousarray(Wg.astype(dt_w).T)
        self._wu_t = np.ascontiguousarray(Wu.astype(dt_w).T)
        self._wd_t = np.ascontiguousarray(Wd.astype(dt_w).T)
        self.weight_bytes = (self._wg_t.nbytes + self._wu_t.nbytes
                             + self._wd_t.nbytes)

    def bind(self, M):
        """Build the graph for seq length M and upload weights once."""
        b = self.b
        if self.graph is not None:
            raise RuntimeError("bind() called twice on one ResidentMLP; "
                               "make one instance per seq length")
        self.M = M
        self.B = b.ggml_new_tensor_2d(self.ctx, GGML_F32, 1024, M)
        G = b.ggml_mul_mat(self.ctx, self.Ag, self.B)
        U = b.ggml_mul_mat(self.ctx, self.Au, self.B)
        H = b.ggml_swiglu_split(self.ctx, G, U)
        self.Y = b.ggml_mul_mat(self.ctx, self.Ad, H)
        if not bool(b.ggml_backend_supports_op(self.vk.backend, self.Y)):
            raise RuntimeError("ggml_backend_supports_op(final Y) == false")
        graph = b.ggml_new_graph(self.ctx)
        b.ggml_build_forward_expand(graph, self.Y)
        self.buf = b.ggml_backend_alloc_ctx_tensors(self.ctx, self.vk.backend)
        if not self.buf:
            raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
        for ptr, arr in ((self.Ag, self._wg_t), (self.Au, self._wu_t),
                         (self.Ad, self._wd_t)):
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        self.graph = graph

    def run(self, X):
        b = self.b
        x = np.ascontiguousarray(X, dtype=np.float32)
        if x.shape != (self.M, 1024):
            raise ValueError(f"run: X shape {x.shape} != bound ({self.M}, 1024)")
        b.ggml_backend_tensor_set(self.B, x.ctypes.data_as(ctypes.c_void_p),
                                  0, x.nbytes)
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        if status != 0:
            raise RuntimeError(f"graph_compute status {status}")
        out = np.empty((self.M, 1024), dtype=np.float32)
        b.ggml_backend_tensor_get(self.Y, out.ctypes.data_as(ctypes.c_void_p),
                                  0, out.nbytes)
        return out

    def run_stages(self, X):
        """Same as run() but times set / compute / get separately (ms)."""
        b = self.b
        x = np.ascontiguousarray(X, dtype=np.float32)
        t0 = time.perf_counter()
        b.ggml_backend_tensor_set(self.B, x.ctypes.data_as(ctypes.c_void_p),
                                  0, x.nbytes)
        t1 = time.perf_counter()
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        t2 = time.perf_counter()
        if status != 0:
            raise RuntimeError(f"graph_compute status {status}")
        out = np.empty((self.M, 1024), dtype=np.float32)
        b.ggml_backend_tensor_get(self.Y, out.ctypes.data_as(ctypes.c_void_p),
                                  0, out.nbytes)
        t3 = time.perf_counter()
        return out, ((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.ctx:
            self.b.ggml_free(self.ctx)
            self.ctx = None


# ---------------- helpers ----------------

def check(name, out, ref, tol, supports_op=True, vk_ms=None, variant=""):
    diff = np.abs(out.astype(np.float64) - ref.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    max_rel = float((diff / np.abs(ref.astype(np.float64)).clip(min=1.0)).max())
    ok = bool(supports_op and max_abs < tol)
    ms = f" vk_median_ms={vk_ms:.2f}" if vk_ms is not None else ""
    print(f"[{name}] shape {tuple(ref.shape)} max_abs_diff={max_abs:.3e} "
          f"max_rel_diff={max_rel:.3e} tol={tol:.0e} supports_op={supports_op} "
          f"variant={variant or '-'} pass={ok}{ms}", flush=True)
    return ok


def timed(fn, n_warm=3, n_timed=10):
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), ts


def ref_mlp(x_t, wg_t, wu_t, wd_t):
    return F.silu(x_t @ wg_t) * (x_t @ wu_t) @ wd_t


# ---------------- verification ----------------

def main():
    vk = GgmlVk()
    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}")
    print(f"ggml_version={vk.ggml_version}")
    free0, total0 = vk.free_mib()
    print(f"vk_device_count={vk.device_count} vk_device_0={vk.device_desc} "
          f"backend_is_vk={vk.is_vk} free_MiB={free0:.0f} total_MiB={total0:.0f}")
    print("M7: resident MLP, gate/up 1024->3584 + down 3584->1024, SwiGLU, "
          "no bias (Qwen3.5-0.8B real shapes); random weights, M6 scales "
          "(X*0.1, W*0.05); M6 rebuild baseline seq32 = 106.23 ms")

    probe = os.environ.get("MLP_PROBE")
    if probe == "f16-mlp":
        # Subprocess-isolated F16-weight resident MLP (weights F16, act F32).
        # Same nodes as the F32 path except weight dtype; M5/M6 already
        # verified F32-activation x F16-weight mm, but a new dtype mix in a
        # bigger graph is probed in a child first, per the F16 rule.
        rng = np.random.default_rng(777)
        M = 32
        X = rng.standard_normal((M, 1024)).astype(np.float32) * 0.1
        Wg = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
        Wu = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
        Wd = rng.standard_normal((3584, 1024)).astype(np.float32) * 0.05
        ref = ref_mlp(torch.from_numpy(X),
                      torch.from_numpy(Wg.astype(np.float16).astype(np.float32)),
                      torch.from_numpy(Wu.astype(np.float16).astype(np.float32)),
                      torch.from_numpy(Wd.astype(np.float16).astype(np.float32))).numpy()
        res = ResidentMLP(vk, Wg, Wu, Wd, GGML_F16)
        res.bind(M)
        out = res.run(X)
        ok = check("mlp-resident-f16w-32x1024 [probe-subprocess]", out, ref,
                   1e-2, True, None, "resident F16 weights, F32 act")
        free1, _ = vk.free_mib()
        print(f"[probe-subprocess f16-mlp] weight_bytes={res.weight_bytes} "
              f"free_MiB_before={free0:.1f} free_MiB_after_bind={free1:.1f} "
              f"delta_MiB={free0 - free1:.1f}")
        res.close()
        return 0 if ok else 1
    if probe:
        print(f"[probe] unknown MLP_PROBE={probe}")
        return 2

    rng = np.random.default_rng(777)
    all_ok = True

    # ---- 1. F32 resident MLP correctness, seq 8/32/128 ----
    # One ResidentMLP instance per seq (graph shape depends on M); weights
    # are re-drawn per seq so each instance is independent.
    for M in (8, 32, 128):
        X0 = rng.standard_normal((M, 1024)).astype(np.float32) * 0.1
        Wg = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
        Wu = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
        Wd = rng.standard_normal((3584, 1024)).astype(np.float32) * 0.05
        ref = ref_mlp(torch.from_numpy(X0), torch.from_numpy(Wg),
                      torch.from_numpy(Wu), torch.from_numpy(Wd)).numpy()
        free_before, _ = vk.free_mib()
        res = ResidentMLP(vk, Wg, Wu, Wd, GGML_F32)
        res.bind(M)
        free_after, _ = vk.free_mib()
        out0 = res.run(X0)
        all_ok &= check(f"mlp-resident-f32-{M}x1024", out0, ref, 2e-3, True,
                        None, f"resident weights={res.weight_bytes / 1048576:.1f}MiB "
                        f"free_delta={free_before - free_after:.1f}MiB")
        # Input-swap check: run a different input, then X0 again -- the
        # second X0 output must be identical (no stale state, no weight
        # corruption across runs on the same resident graph).
        X1 = rng.standard_normal((M, 1024)).astype(np.float32) * 0.1
        ref1 = ref_mlp(torch.from_numpy(X1), torch.from_numpy(Wg),
                       torch.from_numpy(Wu), torch.from_numpy(Wd)).numpy()
        out1 = res.run(X1)
        all_ok &= check(f"mlp-resident-f32-{M}x1024-input2", out1, ref1, 2e-3,
                        True, None, "swapped input, same graph")
        out0b = res.run(X0)
        swap_diff = float(np.abs(out0b.astype(np.float64)
                                 - out0.astype(np.float64)).max())
        ok_swap = swap_diff == 0.0
        print(f"[mlp-resident-swap-{M}x1024] rerun_X0_max_abs_diff_vs_first="
              f"{swap_diff:.3e} pass={ok_swap} (must be exactly 0.0)")
        all_ok &= ok_swap

        # ---- 2. Timing: resident median + stage split, same instance ----
        med, ts = timed(lambda: res.run(
            rng.standard_normal((M, 1024)).astype(np.float32) * 0.1),
            n_warm=3, n_timed=10)
        print(f"[mlp-resident-timing-{M}x1024] resident_median_ms={med:.2f} "
              f"min_ms={min(ts):.2f} max_ms={max(ts):.2f} "
              f"(warmup=3 timed=10, fresh random input each call)")
        # Stage split: set (HtoD) / compute / get (DtoH), medians over 10.
        for _ in range(3):
            res.run_stages(rng.standard_normal((M, 1024)).astype(np.float32) * 0.1)
        stages = []
        for _ in range(10):
            _, st = res.run_stages(
                rng.standard_normal((M, 1024)).astype(np.float32) * 0.1)
            stages.append(st)
        s_med = [statistics.median(s[i] for s in stages) for i in range(3)]
        print(f"[mlp-resident-stages-{M}x1024] set_HtoD_ms={s_med[0]:.2f} "
              f"compute_ms={s_med[1]:.2f} get_DtoH_ms={s_med[2]:.2f} "
              f"sum_ms={sum(s_med):.2f} transfer_share="
              f"{(s_med[0] + s_med[2]) / sum(s_med) * 100:.0f}% "
              f"(medians, warmup=3 timed=10)")
        res.close()

        # ---- 3. Rebuild baseline for the same shapes/weights (M6 method) ----
        def rebuild_once():
            return mlp_fwd(vk, X0, Wg, Wu, Wd)
        med_re, ts_re = timed(rebuild_once, n_warm=2, n_timed=5)
        print(f"[mlp-rebuild-timing-{M}x1024] rebuild_median_ms={med_re:.2f} "
              f"min_ms={min(ts_re):.2f} max_ms={max(ts_re):.2f} "
              f"speedup_vs_resident={med_re / med:.2f}x "
              f"(warmup=2 timed=5; resident median {med:.2f} ms from §2)")

    # ---- 4. F16-weight resident MLP, subprocess-isolated ----
    print("[f16-probe] resident MLP, F16 weights + F32 activation -- "
          "subprocess-isolated (MLP_PROBE=f16-mlp)")
    env = dict(os.environ)
    env["MLP_PROBE"] = "f16-mlp"
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__)],
                           env=env, capture_output=True, text=True, timeout=300)
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])
        print(f"[probe-subprocess f16-mlp] returncode={r.returncode} tail: {tail}")
    except Exception as e:
        print(f"[probe-subprocess f16-mlp] harness error: {type(e).__name__}: {e}")

    print(f"ALL_PASS={bool(all_ok)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
