# ops_linear_norm_glu_vk.py — next batch of 0.8B ops on RX 590 Vulkan via ggml DLLs
# Forward first, then backward via the direct *_BACK ops. No model is loaded;
# all inputs are random small tensors. Shapes are the real 0.8B shapes
# (hidden 1024, intermediate 3584, rms_norm_eps 1e-06 from
# llm-info-geometry\models/Qwen3.5-0.8B/config.json, attention_bias false
# -- so the real Qwen linears have NO bias; bias is tested here as a generic
# linear+bias op, and the no-bias case is the mm already verified).
#
# Source evidence (vendored StreamMoE/third_party/llama.cpp, 2026-11-26):
#   ggml.h:899   ggml_add(ctx, a, b)
#   ggml.h:965   ggml_mul(ctx, a, b)
#   ggml.h:1195  ggml_silu(ctx, a);  ggml.h:1205 ggml_silu_back(ctx, a=dy, b=x)
#   ggml.h:1284  ggml_glu(ctx, a, op, swapped); ggml.h:1306 ggml_swiglu(ctx, a);
#                ggml.h:1348 ggml_swiglu_split(ctx, a=gate, b=up)
#                ggml.c:2905-2930 glu_impl: split result ne = a->ne, single-tensor
#                result ne0 = a->ne0/2. Single-tensor half order (CORRECTED
#                2026-11-26 after a failed run): ggml-cpu/ops.cpp:3219-3224
#                with swapped=False, src0_p = first half, src1_p = second
#                half, and ggml_vec_swiglu_f32 (vec.cpp:417) computes
#                y = silu(x) * g with x=src0_p, g=src1_p. So the silu
#                argument ("gate") is the FIRST half and the multiplier
#                ("up") is the SECOND half: concat [gate, up]. The ggml.h
#                comment "expects gate in second half" uses "gate" for the
#                multiplier and is misleading here; the implementation wins.
#                (First version of this script used [up, gate] and failed
#                with max_abs ~1.6-1.9 -- exactly silu(up)*gate.)
#                grad_gate = silu_back(mul(grad, up), gate),
#                grad_up   = mul(silu(gate), grad); single-tensor swiglu
#                backward asserts src1 and aborts.
#   ggml.h:1381  ggml_rms_norm(ctx, a, eps) -- NO weight (ggml-cpu/ops.cpp:3791:
#                y = x * 1/sqrt(mean(x^2)+eps)); weight is a separate ggml_mul,
#                and Vulkan fuses RMS_NORM+MUL (ggml-vulkan.cpp:16529, :17276).
#   ggml.h:1419  ggml_rms_norm_back(ctx, a, b, eps) -- arg order is (dy, x):
#                ggml.c:6796 calls ggml_rms_norm_back(ctx, grad, src0, eps);
#                ggml-cpu/ops.cpp:3902 src0 = "gradients from forward output",
#                src1 = forward input x. The ggml.h comment "a - x, b - dy"
#                is backwards vs the implementation; the implementation wins.
#   ggml.h:1428  ggml_mul_mat(ctx, a, b); ggml.c:3286 mul_mat output is F32.
#   supports_op (ggml-vulkan.cpp:18051+): UNARY/SILU F32|F16 (src==dst);
#                GLU F32|F16 (src==dst); ADD/MUL F32|F16 mixed allowed;
#                RMS_NORM returns true unconditionally (:18380);
#                SILU_BACK / RMS_NORM_BACK require src0 F32 contiguous
#                (:18397-18399) -- backward is F32-only by construction.
#   ggml.c:6651 ggml_compute_backward switch: RMS_NORM -> rms_norm_back,
#                UNARY/SILU -> silu_back, MUL_MAT -> out_prod matmuls,
#                GLU/SWIGLU -> split-only formula above.
#
# What is NOT done here (explicit):
#   - No ggml_build_backward_expand whole-graph call in this process: it
#     aborts (GGML_ABORT) on an unsupported op and would kill the run.
#     Backward is validated with the exact *_BACK nodes ggml_compute_backward
#     emits, run as forward graphs -- same kernels, same Vulkan dispatch.
#   - No attention, no PrivateUse1 device, no C++ extension, no torch
#     custom_op for these ops yet (that is the next step once the ops pass).
#   - Bias grad is a row-sum reduction; it is done in numpy and labelled
#     as such, not claimed as a Vulkan op.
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
GGML_GLU_SWIGLU = 2  # ggml.h:626
EPS = 1e-6  # Qwen3.5-0.8B config rms_norm_eps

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
        b.ggml_new_tensor_1d.restype = ctypes.c_void_p
        b.ggml_new_tensor_1d.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64]
        b.ggml_new_tensor_2d.restype = ctypes.c_void_p
        b.ggml_new_tensor_2d.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                         ctypes.c_int64, ctypes.c_int64]
        b.ggml_mul_mat.restype = ctypes.c_void_p
        b.ggml_mul_mat.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_add.restype = ctypes.c_void_p
        b.ggml_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_mul.restype = ctypes.c_void_p
        b.ggml_mul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_rms_norm.restype = ctypes.c_void_p
        b.ggml_rms_norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]
        b.ggml_rms_norm_back.restype = ctypes.c_void_p
        b.ggml_rms_norm_back.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_void_p, ctypes.c_float]
        b.ggml_silu.restype = ctypes.c_void_p
        b.ggml_silu.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_silu_back.restype = ctypes.c_void_p
        b.ggml_silu_back.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_swiglu.restype = ctypes.c_void_p
        b.ggml_swiglu.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_swiglu_split.restype = ctypes.c_void_p
        b.ggml_swiglu_split.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        b.ggml_glu.restype = ctypes.c_void_p
        b.ggml_glu.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_bool]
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
        self.last_supports_op = None


# ---------------- generic per-call graph runner ----------------

class Graph:
    """One ggml ctx + one graph, built per call (correctness first).

    Leaves are created with t2d/t1d and their numpy data is uploaded with
    tensor_set; op results are never uploaded. Torch (M,N) row-major maps to
    ggml ne=[N,M] with identical bytes. 1D (N,) maps to ne=[N].
    """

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

    def t1d(self, typ, ne0, data=None):
        p = self.b.ggml_new_tensor_1d(self.ctx, typ, ne0)
        if not p:
            raise RuntimeError("ggml_new_tensor_1d returned NULL")
        if data is not None:
            self.leaves.append((p, np.ascontiguousarray(data)))
        return p

    def run(self, out_ptr, out_shape, out_dtype=np.float32):
        b = self.b
        self.vk.last_supports_op = bool(
            b.ggml_backend_supports_op(self.vk.backend, out_ptr))
        if not self.vk.last_supports_op:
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


def mm_node(g, vk, X, W, x_type, w_type):
    """Torch X (M,K) @ W (K,N) as a ggml graph node. X/W are numpy arrays."""
    return mm_graph(g, vk, W, X, w_type, x_type)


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
    return statistics.median(ts)


# ---------------- forward ops (per-call graph) ----------------

def linear_fwd(vk, X, W, bias, x_type=GGML_F32, w_type=GGML_F32):
    """X (M,K) @ W (K,N) + bias (N,). Returns (out, variant).
    Variant 1d: bias as 1D tensor (broadcast, if ggml supports it).
    Variant 2d: bias expanded to (M,N) -- same math, larger upload."""
    M, K = X.shape
    N = W.shape[1]
    dt_x = np.float16 if x_type == GGML_F16 else np.float32
    dt_w = np.float16 if w_type == GGML_F16 else np.float32
    Xc, Wc = X.astype(dt_x), W.astype(dt_w)
    bc = bias.astype(np.float32)

    def build_1d():
        with Graph(vk) as g:
            C = mm_node(g, vk, Xc, Wc, x_type, w_type)
            Bp = g.t1d(GGML_F32, N, bc)
            D = vk.base.ggml_add(g.ctx, C, Bp)
            return g.run(D, (M, N), np.float32), "bias-1d"

    try:
        return build_1d()
    except Exception as e1:
        bexp = np.ascontiguousarray(np.tile(bc, (M, 1)))
        with Graph(vk) as g:
            C = mm_node(g, vk, Xc, Wc, x_type, w_type)
            Bp = g.t2d(GGML_F32, N, M, bexp)
            D = vk.base.ggml_add(g.ctx, C, Bp)
            return g.run(D, (M, N), np.float32), f"bias-2d-expanded (1d failed: {e1})"


def rmsnorm_fwd(vk, X, w, x_type=GGML_F32, w_type=GGML_F32, with_weight=True):
    """y = rms_norm(X, eps) [* w]. X (M,N). Returns (out, variant)."""
    M, N = X.shape
    dt_x = np.float16 if x_type == GGML_F16 else np.float32
    dt_w = np.float16 if w_type == GGML_F16 else np.float32
    Xc, wc = X.astype(dt_x), w.astype(dt_w)

    def build_1d():
        with Graph(vk) as g:
            Xt = g.t2d(x_type, N, M, Xc)
            Rn = vk.base.ggml_rms_norm(g.ctx, Xt, ctypes.c_float(EPS))
            if not with_weight:
                return g.run(Rn, (M, N), dt_x), "norm-only"
            Wt = g.t1d(w_type, N, wc)
            Y = vk.base.ggml_mul(g.ctx, Rn, Wt)
            return g.run(Y, (M, N), dt_x), "weight-1d"

    try:
        return build_1d()
    except Exception as e1:
        wexp = np.ascontiguousarray(np.tile(wc, (M, 1)))
        with Graph(vk) as g:
            Xt = g.t2d(x_type, N, M, Xc)
            Rn = vk.base.ggml_rms_norm(g.ctx, Xt, ctypes.c_float(EPS))
            if not with_weight:
                return g.run(Rn, (M, N), dt_x), "norm-only"
            Wt = g.t2d(w_type, N, M, wexp)
            Y = vk.base.ggml_mul(g.ctx, Rn, Wt)
            return g.run(Y, (M, N), dt_x), f"weight-2d-expanded (1d failed: {e1})"


def silu_fwd(vk, X, x_type=GGML_F32):
    M, N = X.shape
    dt = np.float16 if x_type == GGML_F16 else np.float32
    Xc = X.astype(dt)
    with Graph(vk) as g:
        Xt = g.t2d(x_type, N, M, Xc)
        S = vk.base.ggml_silu(g.ctx, Xt)
        return g.run(S, (M, N), dt)


def swiglu_decomp_fwd(vk, gate, up, x_type=GGML_F32):
    """silu(gate) * up, both (M,N) F32/F16."""
    dt = np.float16 if x_type == GGML_F16 else np.float32
    gc, uc = gate.astype(dt), up.astype(dt)
    M, N = gate.shape
    with Graph(vk) as g:
        Gt = g.t2d(x_type, N, M, gc)
        Ut = g.t2d(x_type, N, M, uc)
        S = vk.base.ggml_silu(g.ctx, Gt)
        Y = vk.base.ggml_mul(g.ctx, S, Ut)
        return g.run(Y, (M, N), dt)


def swiglu_single_fwd(vk, concat_gate_up, x_type=GGML_F32):
    """ggml_swiglu on concat [gate, up] along columns: (M, 2N) -> (M, N).
    ops.cpp:3219-3224 + vec.cpp:417: y = silu(first half) * second half,
    so the silu argument (gate) goes FIRST, the multiplier (up) SECOND."""
    dt = np.float16 if x_type == GGML_F16 else np.float32
    Cc = concat_gate_up.astype(dt)
    M, N2 = concat_gate_up.shape
    with Graph(vk) as g:
        At = g.t2d(x_type, N2, M, Cc)
        Y = vk.base.ggml_swiglu(g.ctx, At)
        return g.run(Y, (M, N2 // 2), dt)


def swiglu_split_fwd(vk, gate, up, x_type=GGML_F32):
    """ggml_swiglu_split(ctx, gate, up) -- ggml.c:3060, llama-graph.cpp:2182."""
    dt = np.float16 if x_type == GGML_F16 else np.float32
    gc, uc = gate.astype(dt), up.astype(dt)
    M, N = gate.shape
    with Graph(vk) as g:
        Gt = g.t2d(x_type, N, M, gc)
        Ut = g.t2d(x_type, N, M, uc)
        Y = vk.base.ggml_swiglu_split(g.ctx, Gt, Ut)
        return g.run(Y, (M, N), dt)


def mlp_fwd(vk, X, Wg, Wu, Wd, x_type=GGML_F32, w_type=GGML_F32):
    """Full Qwen MLP in one graph: silu(X@Wg) * (X@Wu) @ Wd. X (M,1024)."""
    M = X.shape[0]
    N = Wd.shape[1]
    with Graph(vk) as g:
        G = mm_graph(g, vk, Wg, X, w_type, x_type)
        U = mm_graph(g, vk, Wu, X, w_type, x_type)
        H = vk.base.ggml_swiglu_split(g.ctx, G, U)
        Y = mm_graph(g, vk, Wd, H, w_type, GGML_F32)
        return g.run(Y, (M, N), np.float32)



# ---------------- backward ops (direct *_BACK nodes, F32 only) ----------------
# These are the exact nodes ggml_compute_backward (ggml.c:6651) emits:
#   RMS_NORM  -> ggml_rms_norm_back(ctx, grad, src0, eps)   ggml.c:6796
#   UNARY/SILU-> ggml_silu_back(ctx, grad, src0)             ggml.c:7075
#   GLU/SWIGLU(split) -> silu_back(mul(grad, up), gate) and
#                        mul(silu(gate), grad)               ggml.c:7111-7114
#   MUL_MAT   -> out_prod matmuls (here: plain mm transposes, already
#                verified in custom_op_mm_vk.py; re-checked at real shapes)
# supports_op for SILU_BACK / RMS_NORM_BACK requires src0 F32 contiguous
# (ggml-vulkan.cpp:18397-18399), so F16 backward is probed as an
# expected-false supports_op check only -- never run as compute.

def rmsnorm_back_vk(vk, dy, x):
    """dx = rms_norm_back(dy, x, eps). dy/x (M,N) F32. Returns (out, supports)."""
    M, N = x.shape
    with Graph(vk) as g:
        D = g.t2d(GGML_F32, N, M, np.ascontiguousarray(dy, dtype=np.float32))
        X = g.t2d(GGML_F32, N, M, np.ascontiguousarray(x, dtype=np.float32))
        R = vk.base.ggml_rms_norm_back(g.ctx, D, X, ctypes.c_float(EPS))
        sup = bool(vk.base.ggml_backend_supports_op(vk.backend, R))
        if not sup:
            return None, False
        return g.run(R, (M, N), np.float32), True


def silu_back_vk(vk, dy, x):
    """dx = silu_back(dy, x). dy/x (M,N) F32. Returns (out, supports)."""
    M, N = x.shape
    with Graph(vk) as g:
        D = g.t2d(GGML_F32, N, M, np.ascontiguousarray(dy, dtype=np.float32))
        X = g.t2d(GGML_F32, N, M, np.ascontiguousarray(x, dtype=np.float32))
        R = vk.base.ggml_silu_back(g.ctx, D, X)
        sup = bool(vk.base.ggml_backend_supports_op(vk.backend, R))
        if not sup:
            return None, False
        return g.run(R, (M, N), np.float32), True


def swiglu_back_vk(vk, grad, gate, up):
    """Decomposed split-SwiGLU backward (ggml.c:7111-7114):
    grad_gate = silu_back(grad*up, gate); grad_up = silu(gate) * grad.
    All (M,N) F32. Returns (grad_gate, grad_up)."""
    M, N = gate.shape
    with Graph(vk) as g:
        G = g.t2d(GGML_F32, N, M, np.ascontiguousarray(grad, dtype=np.float32))
        Gt = g.t2d(GGML_F32, N, M, np.ascontiguousarray(gate, dtype=np.float32))
        Ut = g.t2d(GGML_F32, N, M, np.ascontiguousarray(up, dtype=np.float32))
        # grad_gate = silu_back(mul(G, up), gate)
        GU = vk.base.ggml_mul(g.ctx, G, Ut)
        GG = vk.base.ggml_silu_back(g.ctx, GU, Gt)
        # grad_up = mul(silu(gate), G)
        SG = vk.base.ggml_silu(g.ctx, Gt)
        GU2 = vk.base.ggml_mul(g.ctx, SG, G)
        # Run both outputs: build one graph, get both. Graph.run only fetches
        # one output, so run the graph twice via two Graph instances is
        # wasteful; instead fetch GG here and GU2 in a second identical build.
        out_gg = g.run(GG, (M, N), np.float32)
    with Graph(vk) as g:
        G = g.t2d(GGML_F32, N, M, np.ascontiguousarray(grad, dtype=np.float32))
        Gt = g.t2d(GGML_F32, N, M, np.ascontiguousarray(gate, dtype=np.float32))
        SG = vk.base.ggml_silu(g.ctx, Gt)
        GU2 = vk.base.ggml_mul(g.ctx, SG, G)
        out_gu = g.run(GU2, (M, N), np.float32)
    return out_gg, out_gu


def supports_op_only(vk, build):
    """Probe supports_op for a tensor built in a throwaway ctx, without
    running compute. build(ctx) -> tensor ptr. Returns bool or raises."""
    b = vk.base
    ctx = b.ggml_init(GgmlInitParams(4 * 1024 * 1024, None, True))
    if not ctx:
        raise RuntimeError("ggml_init returned NULL")
    try:
        t = build(ctx)
        return bool(b.ggml_backend_supports_op(vk.backend, t))
    finally:
        b.ggml_free(ctx)


# ---------------- resident linear (mm+bias, weights+bias resident) ----------------

class ResidentLinear:
    """One backend/ctx/graph/buffer. W (K,N) + bias (N,) uploaded once;
    per call only X (M,K) is uploaded. Graph: D = add(mul_mat(A,B), bias)."""

    def __init__(self, vk, W, bias, w_type=GGML_F32):
        self.vk = vk
        self.b = vk.base
        K, N = W.shape
        self.K, self.N = K, N
        self.w_type = w_type
        self.ctx = self.b.ggml_init(GgmlInitParams(16 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.variant = None
        try:
            dt_w = np.float16 if w_type == GGML_F16 else np.float32
            self.A = self.b.ggml_new_tensor_2d(self.ctx, w_type, K, N)
            self._w_t = np.ascontiguousarray(W.astype(dt_w).T)
            self._bias = np.ascontiguousarray(bias, dtype=np.float32)
            self._bias_exp = None
        except Exception:
            self.b.ggml_free(self.ctx)
            raise

    def bind(self, M):
        b = self.b
        self.M = M
        self.B = b.ggml_new_tensor_2d(self.ctx, GGML_F32, self.K, M)
        C = b.ggml_mul_mat(self.ctx, self.A, self.B)
        # Try bias as 1D first; if the add node is unsupported, fall back to
        # an expanded (M,N) bias tensor (still resident, set once here).
        Bp1 = b.ggml_new_tensor_1d(self.ctx, GGML_F32, self.N)
        D1 = b.ggml_add(self.ctx, C, Bp1)
        if bool(b.ggml_backend_supports_op(self.vk.backend, D1)):
            self.D = D1
            self._bias_node = Bp1
            self.variant = "bias-1d"
        else:
            self._bias_exp = np.ascontiguousarray(np.tile(self._bias, (self.M, 1)))
            Bp2 = b.ggml_new_tensor_2d(self.ctx, GGML_F32, self.N, self.M)
            self.D = b.ggml_add(self.ctx, C, Bp2)
            self._bias_node = Bp2
            self.variant = "bias-2d-expanded"
        graph = b.ggml_new_graph(self.ctx)
        b.ggml_build_forward_expand(graph, self.D)
        self.buf = b.ggml_backend_alloc_ctx_tensors(self.ctx, self.vk.backend)
        if not self.buf:
            raise RuntimeError("alloc_ctx_tensors returned NULL")
        b.ggml_backend_tensor_set(self.A, self._w_t.ctypes.data_as(ctypes.c_void_p),
                                  0, self._w_t.nbytes)
        if self.variant == "bias-1d":
            b.ggml_backend_tensor_set(self._bias_node,
                                      self._bias.ctypes.data_as(ctypes.c_void_p),
                                      0, self._bias.nbytes)
        else:
            b.ggml_backend_tensor_set(self._bias_node,
                                      self._bias_exp.ctypes.data_as(ctypes.c_void_p),
                                      0, self._bias_exp.nbytes)
        self.graph = graph

    def run(self, X):
        b = self.b
        x = np.ascontiguousarray(X, dtype=np.float32)
        b.ggml_backend_tensor_set(self.B, x.ctypes.data_as(ctypes.c_void_p), 0, x.nbytes)
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        if status != 0:
            raise RuntimeError(f"graph_compute status {status}")
        out = np.empty((self.M, self.N), dtype=np.float32)
        b.ggml_backend_tensor_get(self.D, out.ctypes.data_as(ctypes.c_void_p),
                                  0, out.nbytes)
        return out

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.ctx:
            self.b.ggml_free(self.ctx)
            self.ctx = None


# ---------------- torch references ----------------

def ref_rmsnorm(x_t, w_t):
    return x_t * torch.rsqrt(x_t.pow(2).mean(-1, keepdim=True) + EPS) * w_t


def ref_mlp(x_t, wg_t, wu_t, wd_t):
    return F.silu(x_t @ wg_t) * (x_t @ wu_t) @ wd_t


# ---------------- verification ----------------

def main():
    vk = GgmlVk()
    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}")
    print(f"ggml_version={vk.ggml_version}")
    print(f"vk_device_count={vk.device_count} vk_device_0={vk.device_desc} "
          f"backend_is_vk={vk.is_vk} free_MiB={vk.device_free/1048576:.0f} "
          f"total_MiB={vk.device_total/1048576:.0f}")
    print(f"rms_norm_eps={EPS} (Qwen3.5-0.8B config; attention_bias=false, "
          f"real linears have NO bias -- bias tested as a generic op)")
    # --- subprocess probe mode: F16 attempts are isolated in a child process
    # because a ggml GGML_ASSERT abort kills the whole process (it did:
    # F16 rms_norm+weight died at ggml-vulkan.cpp:16534, exit 1, mid-run).
    probe = os.environ.get("OPS_PROBE")
    if probe:
        rng_p = np.random.default_rng(777)
        if probe == "f16-rmsnorm-weight":
            X = rng_p.standard_normal((32, 1024)).astype(np.float32)
            w = rng_p.standard_normal((1024,)).astype(np.float32) * 0.5 + 1.0
            out, var = rmsnorm_fwd(vk, X, w, GGML_F16, GGML_F16)
            ref = ref_rmsnorm(torch.from_numpy(X.astype(np.float16).astype(np.float32)),
                              torch.from_numpy(w.astype(np.float16).astype(np.float32))).numpy()
            ok = check("rmsnorm-fwd-f16-32x1024 [probe-subprocess]", out, ref, 1e-2, True, None, var)
            return 0 if ok else 1
        if probe == "f16-rmsnorm-only":
            X = rng_p.standard_normal((32, 1024)).astype(np.float32)
            w = rng_p.standard_normal((1024,)).astype(np.float32) * 0.5 + 1.0
            out, var = rmsnorm_fwd(vk, X, w, GGML_F16, GGML_F16, with_weight=False)
            ref0 = (torch.from_numpy(X.astype(np.float16).astype(np.float32))
                    * torch.rsqrt(torch.from_numpy(X.astype(np.float16).astype(np.float32)).pow(2).mean(-1, keepdim=True) + EPS)).numpy()
            ok = check("rmsnorm-only-f16-32x1024 [probe-subprocess]", out, ref0, 1e-2, True, None, var)
            return 0 if ok else 1
        if probe == "f16-silu":
            X = rng_p.standard_normal((32, 3584)).astype(np.float32)
            ref = F.silu(torch.from_numpy(X.astype(np.float16).astype(np.float32))).numpy()
            out = silu_fwd(vk, X, GGML_F16)
            ok = check("silu-fwd-f16-32x3584 [probe-subprocess]", out, ref, 1e-2, True)
            return 0 if ok else 1
        print(f"[probe] unknown OPS_PROBE={probe}")
        return 2
    rng = np.random.default_rng(777)
    all_ok = True

    # ---- 1a. linear F32, real shapes (gate/up: 1024->3584; down: 3584->1024)
    for (M, K, N) in [(8, 1024, 3584), (32, 1024, 3584), (128, 1024, 3584)]:
        X = rng.standard_normal((M, K)).astype(np.float32) * 0.1
        W = rng.standard_normal((K, N)).astype(np.float32) * 0.05
        bias = rng.standard_normal((N,)).astype(np.float32) * 0.1
        ref = F.linear(torch.from_numpy(X), torch.from_numpy(W.T),
                       torch.from_numpy(bias)).numpy()
        out, var = linear_fwd(vk, X, W, bias)
        all_ok &= check(f"linear-fwd-f32-{M}x{K}->{N}", out, ref, 2e-3, True, None, var)
    # down linear
    X = rng.standard_normal((32, 3584)).astype(np.float32) * 0.1
    W = rng.standard_normal((3584, 1024)).astype(np.float32) * 0.05
    bias = rng.standard_normal((1024,)).astype(np.float32) * 0.1
    ref = F.linear(torch.from_numpy(X), torch.from_numpy(W.T),
                   torch.from_numpy(bias)).numpy()
    out, var = linear_fwd(vk, X, W, bias)
    all_ok &= check("linear-fwd-f32-32x3584->1024", out, ref, 2e-3, True, None, var)
    # F16 weight + F32 activation (the llama.cpp mix), bias F32
    X = rng.standard_normal((32, 1024)).astype(np.float32) * 0.1
    W = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
    bias = rng.standard_normal((3584,)).astype(np.float32) * 0.1
    ref = F.linear(torch.from_numpy(X), torch.from_numpy(W.astype(np.float16).astype(np.float32).T),
                   torch.from_numpy(bias)).numpy()
    out, var = linear_fwd(vk, X, W, bias, GGML_F32, GGML_F16)
    all_ok &= check("linear-fwd-f16w-32x1024->3584", out, ref, 1e-2, True, None, var)

    # ---- 1b. resident linear timing (F32, 1024->3584, seq 32)
    M, K, N = 32, 1024, 3584
    W = rng.standard_normal((K, N)).astype(np.float32) * 0.05
    bias = rng.standard_normal((N,)).astype(np.float32) * 0.1
    X0 = rng.standard_normal((M, K)).astype(np.float32) * 0.1
    ref = F.linear(torch.from_numpy(X0), torch.from_numpy(W.T),
                   torch.from_numpy(bias)).numpy()
    res = ResidentLinear(vk, W, bias, GGML_F32)
    res.bind(M)
    out = res.run(X0)
    all_ok &= check("linear-resident-f32-32x1024->3584", out, ref, 2e-3, True, None,
                    f"resident {res.variant}")
    med = timed(lambda: res.run(rng.standard_normal((M, K)).astype(np.float32) * 0.1),
                n_warm=3, n_timed=10)
    # per-call rebuild baseline for the same shape
    def rebuild_once():
        return linear_fwd(vk, rng.standard_normal((M, K)).astype(np.float32) * 0.1,
                          W, bias)
    med_re = timed(rebuild_once, n_warm=2, n_timed=5)
    print(f"[linear-resident-timing] resident_median_ms={med:.2f} "
          f"rebuild_median_ms={med_re:.2f} speedup={med_re/med:.2f}x "
          f"variant={res.variant}")
    res.close()

    # ---- 1c. RMSNorm, seq 8/32/128, hidden 1024
    for M in (8, 32, 128):
        X = rng.standard_normal((M, 1024)).astype(np.float32)
        w = rng.standard_normal((1024,)).astype(np.float32) * 0.5 + 1.0
        ref = ref_rmsnorm(torch.from_numpy(X), torch.from_numpy(w)).numpy()
        out, var = rmsnorm_fwd(vk, X, w)
        all_ok &= check(f"rmsnorm-fwd-f32-{M}x1024", out, ref, 1e-5, True, None, var)
        # norm-only (no weight) isolates the ggml_rms_norm op itself
        ref0 = (torch.from_numpy(X)
                * torch.rsqrt(torch.from_numpy(X).pow(2).mean(-1, keepdim=True) + EPS)).numpy()
        out0, var0 = rmsnorm_fwd(vk, X, w, with_weight=False)
        all_ok &= check(f"rmsnorm-only-f32-{M}x1024", out0, ref0, 1e-5, True, None, var0)
    # F16 RMSNorm is NOT attempted inline here: it aborts the whole process
    # (ggml-vulkan.cpp:16534 GGML_ASSERT, "rms_norm only supports f32").
    # It is probed in a subprocess at the end (§2e) instead.

    # ---- 1d. SiLU, seq 8/32/128, intermediate 3584
    for M in (8, 32, 128):
        X = rng.standard_normal((M, 3584)).astype(np.float32)
        ref = F.silu(torch.from_numpy(X)).numpy()
        out = silu_fwd(vk, X)
        all_ok &= check(f"silu-fwd-f32-{M}x3584", out, ref, 1e-5, True)
    # F16 SiLU is probed in a subprocess at the end (§2e), not inline:
    # an assert abort there would kill the rest of the run.

    # ---- 1e. SwiGLU: decomposed, single-op, split; seq 8/32/128
    for M in (8, 32, 128):
        gate = rng.standard_normal((M, 3584)).astype(np.float32) * 0.5
        up = rng.standard_normal((M, 3584)).astype(np.float32) * 0.5
        ref = (F.silu(torch.from_numpy(gate)) * torch.from_numpy(up)).numpy()
        out = swiglu_decomp_fwd(vk, gate, up)
        all_ok &= check(f"swiglu-decomp-f32-{M}x3584", out, ref, 1e-5, True)
        out = swiglu_split_fwd(vk, gate, up)
        all_ok &= check(f"swiglu-split-f32-{M}x3584", out, ref, 1e-5, True)
        concat = np.concatenate([gate, up], axis=1)  # gate FIRST (silu arg),
        # up SECOND (multiplier) -- ops.cpp:3219-3224 + vec.cpp:417
        out = swiglu_single_fwd(vk, concat)
        all_ok &= check(f"swiglu-single-f32-{M}x3584", out, ref, 1e-5, True)
        # Confirm the earlier failure was exactly the swapped order:
        # the old [up, gate] concat must equal silu(up)*gate.
        ref_swapped = (F.silu(torch.from_numpy(up)) * torch.from_numpy(gate)).numpy()
        concat_old = np.concatenate([up, gate], axis=1)
        out_old = swiglu_single_fwd(vk, concat_old)
        check(f"swiglu-single-oldorder-vs-silu(up)*gate-{M}x3584",
              out_old, ref_swapped, 1e-5, True)

    # ---- 1f. Full MLP forward in one graph (X 1024 -> gate/up 3584 -> down 1024)
    for M in (8, 32):
        X = rng.standard_normal((M, 1024)).astype(np.float32) * 0.1
        Wg = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
        Wu = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
        Wd = rng.standard_normal((3584, 1024)).astype(np.float32) * 0.05
        ref = ref_mlp(torch.from_numpy(X), torch.from_numpy(Wg),
                      torch.from_numpy(Wu), torch.from_numpy(Wd)).numpy()
        out = mlp_fwd(vk, X, Wg, Wu, Wd)
        all_ok &= check(f"mlp-fwd-f32-{M}x1024", out, ref, 2e-3, True)

    # ---- 2a. linear backward (mm grads + bias row-sum on CPU, labelled)
    M, K, N = 32, 128, 64
    X = torch.from_numpy(rng.standard_normal((M, K)).astype(np.float32)).requires_grad_(True)
    W = torch.from_numpy(rng.standard_normal((K, N)).astype(np.float32)).requires_grad_(True)
    b_t = torch.from_numpy(rng.standard_normal((N,)).astype(np.float32)).requires_grad_(True)
    G = torch.from_numpy(rng.standard_normal((M, N)).astype(np.float32))
    y = F.linear(X, W.t(), b_t)
    (y * G).sum().backward()
    # Vulkan: grad_X = G @ W.T ; grad_W = X.T @ G (plain ggml mm graphs)
    with Graph(vk) as g:
        C = mm_node(g, vk, G.numpy(), W.detach().numpy().T.copy(), GGML_F32, GGML_F32)
        out_gx = g.run(C, (M, K), np.float32)
    with Graph(vk) as g:
        C = mm_node(g, vk, X.detach().numpy().T.copy(), G.numpy(), GGML_F32, GGML_F32)
        out_gw = g.run(C, (K, N), np.float32)
    gb = G.numpy().sum(axis=0)  # CPU reduction, labelled, not a Vulkan op
    all_ok &= check("linear-bwd-grad_X-32x128x64", out_gx, X.grad.numpy(), 1e-4, True,
                    variant="ggml-mm")
    all_ok &= check("linear-bwd-grad_W-32x128x64", out_gw, W.grad.numpy(), 1e-4, True,
                    variant="ggml-mm")
    all_ok &= check("linear-bwd-grad_bias-32x128x64", gb, b_t.grad.numpy(), 1e-5, True,
                    variant="numpy-rowsum-CPU")

    # ---- 2b. RMSNorm backward (F32), and F16 supports_op probe (expected False)
    M, N = 32, 1024
    X = rng.standard_normal((M, N)).astype(np.float32)
    G = rng.standard_normal((M, N)).astype(np.float32)
    xt = torch.from_numpy(X).requires_grad_(True)
    y = ref_rmsnorm(xt, torch.ones(N))
    (y * torch.from_numpy(G)).sum().backward()
    out, sup = rmsnorm_back_vk(vk, G, X)
    all_ok &= check("rmsnorm-back-f32-32x1024", out, xt.grad.numpy(), 1e-4, sup,
                    variant="ggml_rms_norm_back(dy,x)")
    # F16 supports_op probe: build the back node in F16 and ask only.
    def _build_f16_back(ctx):
        b = vk.base
        D = b.ggml_new_tensor_2d(ctx, GGML_F16, N, M)
        Xt = b.ggml_new_tensor_2d(ctx, GGML_F16, N, M)
        return b.ggml_rms_norm_back(ctx, D, Xt, ctypes.c_float(EPS))
    try:
        sup16 = supports_op_only(vk, _build_f16_back)
        print(f"[rmsnorm-back-f16-supports] supports_op={sup16} "
              f"(expected False: ggml-vulkan.cpp:18397-18399 requires F32)")
    except Exception as e:
        print(f"[rmsnorm-back-f16-supports] probe error: {type(e).__name__}: {e}")

    # ---- 2c. SiLU backward (F32), and F16 supports_op probe (expected False)
    M, N = 32, 3584
    X = rng.standard_normal((M, N)).astype(np.float32)
    G = rng.standard_normal((M, N)).astype(np.float32)
    xt = torch.from_numpy(X).requires_grad_(True)
    (F.silu(xt) * torch.from_numpy(G)).sum().backward()
    out, sup = silu_back_vk(vk, G, X)
    all_ok &= check("silu-back-f32-32x3584", out, xt.grad.numpy(), 1e-4, sup,
                    variant="ggml_silu_back(dy,x)")

    def _build_f16_silu_back(ctx):
        b = vk.base
        D = b.ggml_new_tensor_2d(ctx, GGML_F16, N, M)
        Xt = b.ggml_new_tensor_2d(ctx, GGML_F16, N, M)
        return b.ggml_silu_back(ctx, D, Xt)
    try:
        sup16 = supports_op_only(vk, _build_f16_silu_back)
        print(f"[silu-back-f16-supports] supports_op={sup16} (expected False)")
    except Exception as e:
        print(f"[silu-back-f16-supports] probe error: {type(e).__name__}: {e}")

    # ---- 2d. SwiGLU backward, decomposed (the ggml.c:7111-7114 formula)
    M, N = 32, 3584
    gate = rng.standard_normal((M, N)).astype(np.float32) * 0.5
    up = rng.standard_normal((M, N)).astype(np.float32) * 0.5
    G = rng.standard_normal((M, N)).astype(np.float32)
    gt = torch.from_numpy(gate).requires_grad_(True)
    ut = torch.from_numpy(up).requires_grad_(True)
    (F.silu(gt) * ut * torch.from_numpy(G)).sum().backward()
    out_gg, out_gu = swiglu_back_vk(vk, G, gate, up)
    all_ok &= check("swiglu-back-grad_gate-32x3584", out_gg, gt.grad.numpy(), 1e-4, True,
                    variant="silu_back(G*up, gate)")
    all_ok &= check("swiglu-back-grad_up-32x3584", out_gu, ut.grad.numpy(), 1e-4, True,
                    variant="silu(gate)*G")

    # ---- 2e. F16 probes, isolated in subprocesses (an assert abort in the
    # child only kills the child; the parent records returncode + tail).
    # These do NOT gate ALL_PASS: F32 is the required path for rms_norm
    # (ggml-vulkan.cpp:16534-16536: "rms_norm only supports f32").
    def run_probe(mode):
        env = dict(os.environ)
        env["OPS_PROBE"] = mode
        try:
            r = subprocess.run([sys.executable, os.path.abspath(__file__)],
                               env=env, capture_output=True, text=True, timeout=180)
            tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-3:])
            print(f"[probe-subprocess {mode}] returncode={r.returncode} tail: {tail}")
            return r.returncode == 0
        except Exception as e:
            print(f"[probe-subprocess {mode}] harness error: {type(e).__name__}: {e}")
            return False

    print("[f16-probes] rmsnorm+weight, rmsnorm-only, silu -- subprocess-isolated")
    run_probe("f16-rmsnorm-weight")
    run_probe("f16-rmsnorm-only")
    run_probe("f16-silu")

    # ---- 3. Timing medians (per-call rebuild, warmup 3 + 10 timed, seq 32)
    # NOTE: these are per-call rebuild timings (new ctx/graph/buffer + full
    # HtoD upload per call), NOT resident timings. The resident linear
    # number in §1b is the one that shows what residency buys.
    print("[timing] per-call rebuild medians, seq=32, warmup=3 timed=10")
    Xt = rng.standard_normal((32, 1024)).astype(np.float32) * 0.1
    Wt = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
    bt = rng.standard_normal((3584,)).astype(np.float32) * 0.1
    print(f"[timing] linear-fwd-32x1024->3584 median_ms="
          f"{timed(lambda: linear_fwd(vk, Xt, Wt, bt)):.2f}")
    Xr = rng.standard_normal((32, 1024)).astype(np.float32)
    wr = rng.standard_normal((1024,)).astype(np.float32) * 0.5 + 1.0
    print(f"[timing] rmsnorm-fwd-32x1024 median_ms="
          f"{timed(lambda: rmsnorm_fwd(vk, Xr, wr)):.2f}")
    Xs = rng.standard_normal((32, 3584)).astype(np.float32)
    print(f"[timing] silu-fwd-32x3584 median_ms="
          f"{timed(lambda: silu_fwd(vk, Xs)):.2f}")
    gg = rng.standard_normal((32, 3584)).astype(np.float32) * 0.5
    uu = rng.standard_normal((32, 3584)).astype(np.float32) * 0.5
    print(f"[timing] swiglu-split-f32-32x3584 median_ms="
          f"{timed(lambda: swiglu_split_fwd(vk, gg, uu)):.2f}")
    Xm = rng.standard_normal((32, 1024)).astype(np.float32) * 0.1
    Wgm = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
    Wum = rng.standard_normal((1024, 3584)).astype(np.float32) * 0.05
    Wdm = rng.standard_normal((3584, 1024)).astype(np.float32) * 0.05
    print(f"[timing] mlp-fwd-32x1024 median_ms="
          f"{timed(lambda: mlp_fwd(vk, Xm, Wgm, Wum, Wdm), n_timed=5):.2f}")
    Gr = rng.standard_normal((32, 1024)).astype(np.float32)
    print(f"[timing] rmsnorm-back-32x1024 median_ms="
          f"{timed(lambda: rmsnorm_back_vk(vk, Gr, Xr)):.2f}")
    Gs = rng.standard_normal((32, 3584)).astype(np.float32)
    print(f"[timing] silu-back-32x3584 median_ms="
          f"{timed(lambda: silu_back_vk(vk, Gs, Xs)):.2f}")

    print(f"ALL_PASS={bool(all_ok)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
