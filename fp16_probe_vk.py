# fp16_probe_vk.py — FP16 matmul probe on RX 590 Vulkan via ggml DLLs
# Standalone (does not import custom_op_mm_vk.py). No model is loaded.
#
# Source evidence (vendored StreamMoE/third_party/llama.cpp, 2026-11-26):
# - device->fp16 = VK_KHR_16bit_storage && VK_KHR_shader_float16_int8 &&
#   vk12 shaderFloat16  (ggml-vulkan.cpp:6443, :6667). RX 590 self-reports
#   fp16:0 in the ggml_vulkan log line (:7333), so at least one of those is false.
# - supports_op MUL_MAT (:18127-18191) explicitly allows GGML_TYPE_F16 as src0
#   and NEVER checks device->fp16  -> prediction: supports_op == True.
# - Pipeline selector ggml_vk_get_mul_mat_mat_pipeline (:7693-7706):
#   fp16==true -> .f16acc pipeline; fp16==false -> .f32acc pipeline.
#   So F16 inputs are NOT rejected; they run with an F32 accumulator.
# - Pipeline creation else-branch (:5030-5057, fp16==false): F16 pipelines are
#   still created, from *_fp32_len/_fp32_data shaders (F32 compute shaders
#   reading F16 storage). So the expected verdict is "runs, F32-acc in shader",
#   NOT "host upcast" and NOT "rejected" -- to be confirmed empirically below.
# - ggml_mul_mat output is ALWAYS F32 (ggml.c:3286), whatever the input types.
#   So the probe reads the result back as F32 in all variants.
#
# Variants (torch a @ b; ggml src0 = b.T, src1 = a -- see custom_op_mm_vk.py):
#   A: F16 x F16  (both inputs F16)
#   B: F32 x F16  (activation F32, weight F16 -- the mix llama.cpp actually uses)
#   C: F16 x F32  (activation F16, weight F32)
# Reference: F32 matmul of the F16-cast inputs (separates FP16 quantisation
# error from kernel error). Tolerance: max_abs < 1e-2 vs that reference
# (FP16 input rounding alone is ~5e-4 relative per element).
import config  # local paths (see config.py)
import ctypes
import os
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
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        v.ggml_backend_vk_get_device_memory(0, ctypes.byref(free_b), ctypes.byref(total_b))
        self.device_free = free_b.value
        self.device_total = total_b.value
        self.backend = v.ggml_backend_vk_init(0)
        if not self.backend:
            raise RuntimeError("ggml_backend_vk_init(0) returned NULL")
        self.is_vk = bool(v.ggml_backend_is_vk(self.backend))
        self.last_supports_op = None

    def mm(self, p, q, p_type, q_type):
        """Torch-semantics p (P,Q) @ q (Q,R) -> (P,R) F32, via ggml Vulkan.

        p, q: numpy arrays of dtype float32 or float16 (per p_type/q_type).
        Inputs are uploaded as-is (F16 stays F16, no host upcast).
        Output is always F32 (ggml.c:3286).
        """
        p = np.ascontiguousarray(p)
        q = np.ascontiguousarray(q)
        P, Q = p.shape
        Q2, R = q.shape
        if Q != Q2:
            raise ValueError(f"shape mismatch: {p.shape} @ {q.shape}")
        b = self.base
        params = GgmlInitParams(4 * 1024 * 1024, None, True)
        ctx = b.ggml_init(params)
        if not ctx:
            raise RuntimeError("ggml_init returned NULL")
        buf = None
        try:
            A = b.ggml_new_tensor_2d(ctx, q_type, Q, R)
            B = b.ggml_new_tensor_2d(ctx, p_type, Q, P)
            C = b.ggml_mul_mat(ctx, A, B)
            if not (A and B and C):
                raise RuntimeError("ggml_new_tensor_2d / ggml_mul_mat returned NULL")
            self.last_supports_op = bool(b.ggml_backend_supports_op(self.backend, C))
            if not self.last_supports_op:
                raise RuntimeError("ggml_backend_supports_op(mul_mat) == false on Vulkan")
            graph = b.ggml_new_graph(ctx)
            b.ggml_build_forward_expand(graph, C)
            buf = b.ggml_backend_alloc_ctx_tensors(ctx, self.backend)
            if not buf:
                raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
            q_t = np.ascontiguousarray(q.T)
            b.ggml_backend_tensor_set(A, q_t.ctypes.data_as(ctypes.c_void_p), 0, q_t.nbytes)
            b.ggml_backend_tensor_set(B, p.ctypes.data_as(ctypes.c_void_p), 0, p.nbytes)
            status = b.ggml_backend_graph_compute(self.backend, graph)
            if status != 0:
                raise RuntimeError(f"ggml_backend_graph_compute returned status {status}")
            out = np.empty((P, R), dtype=np.float32)
            b.ggml_backend_tensor_get(C, out.ctypes.data_as(ctypes.c_void_p), 0, out.nbytes)
            return out
        finally:
            if buf and self._buffer_free is not None:
                self._buffer_free(buf)
            b.ggml_free(ctx)


def check_case(vk, name, a_f32, b_f32, a_type, b_type):
    """a_f32/b_f32 are F32 numpy; they are cast to the requested input dtype
    for the Vulkan call, and the reference is the F32 matmul of the CAST inputs
    (so FP16 rounding is in the reference, not in the error)."""
    dt_a = np.float16 if a_type == GGML_F16 else np.float32
    dt_b = np.float16 if b_type == GGML_F16 else np.float32
    a_in = a_f32.astype(dt_a)
    b_in = b_f32.astype(dt_b)
    ref = a_in.astype(np.float32) @ b_in.astype(np.float32)
    t0 = time.perf_counter()
    try:
        out = vk.mm(a_in, b_in, a_type, b_type)
    except Exception as e:
        print(f"[{name}] supports_op={vk.last_supports_op} ERROR: {type(e).__name__}: {e}")
        return False
    t1 = time.perf_counter()
    diff = np.abs(out - ref)
    max_abs = float(diff.max())
    max_rel = float((diff / np.abs(ref).clip(min=1.0)).max())
    ok = max_abs < 1e-2
    print(f"[{name}] shape {a_f32.shape} @ {b_f32.shape} "
          f"max_abs_diff={max_abs:.3e} max_rel_diff={max_rel:.3e} "
          f"supports_op={vk.last_supports_op} pass={ok} vk_ms={(t1-t0)*1e3:.2f}")
    return ok


def main():
    vk = GgmlVk()
    print(f"ggml_version={vk.ggml_version}")
    print(f"vk_device_count={vk.device_count} vk_device_0={vk.device_desc}")
    print(f"vk_device_0_memory_free_MiB={vk.device_free/1048576:.0f} "
          f"total_MiB={vk.device_total/1048576:.0f} backend_is_vk={vk.is_vk}")
    rng = np.random.default_rng(1234)
    all_ok = True
    for (m, k, n) in [(8, 16, 32), (64, 128, 64), (256, 256, 256)]:
        a = rng.standard_normal((m, k)).astype(np.float32)
        b = rng.standard_normal((k, n)).astype(np.float32)
        # B first: F16(weight) x F32(activation) is the mix llama.cpp uses.
        all_ok &= check_case(vk, f"B-f32xf16-{m}x{k}x{n}", a, b, GGML_F32, GGML_F16)
        all_ok &= check_case(vk, f"A-f16xf16-{m}x{k}x{n}", a, b, GGML_F16, GGML_F16)
        all_ok &= check_case(vk, f"C-f16xf32-{m}x{k}x{n}", a, b, GGML_F16, GGML_F32)
    print(f"ALL_PASS={bool(all_ok)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
