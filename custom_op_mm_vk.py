# custom_op_mm_vk.py — torch custom_op forwarding mm to the ggml Vulkan DLL (RX 590)
# Minimal validation only. No model is loaded. F32 only. Small matrices.
#
# Call chain (all verified against the vendored headers + llvm-readobj, 2026-11-26):
#   ggml.h            ggml_init / ggml_new_tensor_2d / ggml_mul_mat /
#                     ggml_new_graph / ggml_build_forward_expand / ggml_free
#   ggml-backend.h    ggml_backend_alloc_ctx_tensors / ggml_backend_tensor_set /
#                     ggml_backend_tensor_get / ggml_backend_graph_compute /
#                     ggml_backend_supports_op / ggml_backend_free
#   ggml-vulkan.h     ggml_backend_vk_init(dev_num) / ggml_backend_vk_get_device_count /
#                     ggml_backend_vk_get_device_description / ggml_backend_vk_get_device_memory
#   ggml-alloc.c:1170 ggml_backend_alloc_ctx_tensors ASSERTs ggml_get_no_alloc(ctx)==true,
#                     so the context MUST be created with no_alloc=True.
#   ggml-vulkan.cpp:7443 GGML_VK_VISIBLE_DEVICES is parsed at instance init
#                     (emulates CUDA_VISIBLE_DEVICES); dev 0 is the only Vulkan
#                     device on this host (RX 590), P100 is invisible to Vulkan (TCC).
#
# Orientation (ggml_mul_mat, ggml.h:1425-1431):
#   A: ne=[k, n] (row-major data = (n, k)), B: ne=[k, m] (row-major data = (m, k)),
#   result ne=[n, m] (row-major data = (m, n)), and
#   C[j, i] = sum_k A[j, k] * B[i, k]  ==  (A_rowmajor @ B_rowmajor.T)[j, i].
#   So torch Y = X (M,K) @ W (K,N) is computed as:
#     A_ggml data = W.T contiguous (N,K),  B_ggml data = X (M,K),
#     result buffer read as row-major (M,N) == Y.  No extra transpose on read.
#   The same helper serves backward:
#     grad_X = G @ W.T   and   grad_W = X.T @ G   (both plain torch mm).
#
# What is NOT done here (explicit):
#   - HtoD/DtoH copy per call is accepted for correctness first; weights are
#     NOT resident in VRAM (next-step optimisation).
#   - FP16 is NOT attempted here (ggml Vulkan F16/F32 support differs per op;
#     RMS_NORM_BACK is F32-only, see segment-env-and-probes.md §2b).
#   - No attention, no PrivateUse1 device, no C++ extension.
#   - Backward is implemented with the SAME ggml mm helper. If a ggml backward
#     call raises, it falls back to CPU torch mm and sets BACKWARD_FALLBACK_CPU
#     + prints a clear warning. It is NEVER silently reported as Vulkan backward.
import config  # local paths (see config.py)
import ctypes
import os
import sys
import time

import numpy as np
import torch

BIN_DIR = str(config.GGML_BIN_DIR)
GGML_F32 = 0  # enum ggml_type, ggml.h:390

# Set before any DLL load / vk init (parsed at ggml_vk instance init).
os.environ.setdefault("GGML_VK_VISIBLE_DEVICES", "0")

BACKWARD_FALLBACK_CPU = False  # set True only if a ggml backward call fails


class GgmlInitParams(ctypes.Structure):
    _fields_ = [
        ("mem_size", ctypes.c_size_t),
        ("mem_buffer", ctypes.c_void_p),
        ("no_alloc", ctypes.c_bool),
    ]


def _load(name):
    path = os.path.join(BIN_DIR, name)
    lib = ctypes.CDLL(path)
    return lib


class GgmlVk:
    """Thin ctypes wrapper around ggml-base.dll + ggml-vulkan.dll."""

    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("this script targets the Windows host (ggml Vulkan DLLs)")
        os.add_dll_directory(BIN_DIR)
        self.base = _load("ggml-base.dll")
        try:
            self.ggml_dll = _load("ggml.dll")
        except OSError as e:
            print(f"[warn] ggml.dll failed to load (not needed for direct vk init): {e}")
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
        # optional: free the per-call backend buffer (leak is tiny if absent)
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

    def mm(self, p, q):
        """Torch-semantics matmul p (P,Q) @ q (Q,R) -> (P,R), F32, via ggml Vulkan.

        p, q: float32 C-contiguous numpy arrays. Returns a fresh (P,R) float32 array.
        HtoD/DtoH copies happen on every call (correctness first).
        """
        p = np.ascontiguousarray(p, dtype=np.float32)
        q = np.ascontiguousarray(q, dtype=np.float32)
        P, Q = p.shape
        Q2, R = q.shape
        if Q != Q2:
            raise ValueError(f"shape mismatch: {p.shape} @ {q.shape}")
        b = self.base
        # ctx MUST be no_alloc (ggml-alloc.c:1170 asserts it for alloc_ctx_tensors)
        params = GgmlInitParams(4 * 1024 * 1024, None, True)
        ctx = b.ggml_init(params)
        if not ctx:
            raise RuntimeError("ggml_init returned NULL")
        buf = None
        try:
            # A_ggml ne=[Q, R], row-major data (R,Q) == q.T ; B_ggml ne=[Q, P], data == p
            A = b.ggml_new_tensor_2d(ctx, GGML_F32, Q, R)
            B = b.ggml_new_tensor_2d(ctx, GGML_F32, Q, P)
            C = b.ggml_mul_mat(ctx, A, B)
            if not (A and B and C):
                raise RuntimeError("ggml_new_tensor_2d / ggml_mul_mat returned NULL")
            self.last_supports_op = bool(b.ggml_backend_supports_op(self.backend, C))
            if not self.last_supports_op:
                raise RuntimeError("ggml_backend_supports_op(mul_mat F32) == false on Vulkan")
            graph = b.ggml_new_graph(ctx)
            b.ggml_build_forward_expand(graph, C)
            buf = b.ggml_backend_alloc_ctx_tensors(ctx, self.backend)
            if not buf:
                raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
            q_t = np.ascontiguousarray(q.T, dtype=np.float32)
            b.ggml_backend_tensor_set(A, q_t.ctypes.data_as(ctypes.c_void_p), 0, q_t.nbytes)
            b.ggml_backend_tensor_set(B, p.ctypes.data_as(ctypes.c_void_p), 0, p.nbytes)
            status = b.ggml_backend_graph_compute(self.backend, graph)
            if status != 0:  # GGML_STATUS_SUCCESS == 0
                raise RuntimeError(f"ggml_backend_graph_compute returned status {status}")
            out = np.empty((P, R), dtype=np.float32)
            b.ggml_backend_tensor_get(C, out.ctypes.data_as(ctypes.c_void_p), 0, out.nbytes)
            return out
        finally:
            if buf and self._buffer_free is not None:
                self._buffer_free(buf)
            b.ggml_free(ctx)


VK = None


def get_vk():
    global VK
    if VK is None:
        VK = GgmlVk()
    return VK


# ---------------- torch custom_op ----------------

@torch.library.custom_op("probe_vk::mm", mutates_args=())
def mm_vk(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    vk = get_vk()
    out_np = vk.mm(a.detach().numpy(), b.detach().numpy())
    return torch.from_numpy(out_np)


@mm_vk.register_fake
def _mm_fake(a, b):
    return torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)


def _mm_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _mm_backward(ctx, grad_out):
    global BACKWARD_FALLBACK_CPU
    a, b = ctx.saved_tensors
    go = grad_out.detach().numpy()
    try:
        vk = get_vk()
        # grad_a = G @ b.T ; grad_b = a.T @ G  (both via ggml Vulkan mm)
        ga = vk.mm(go, np.ascontiguousarray(b.detach().numpy().T))
        gb = vk.mm(np.ascontiguousarray(a.detach().numpy().T), go)
        return torch.from_numpy(ga), torch.from_numpy(gb)
    except Exception as e:
        BACKWARD_FALLBACK_CPU = True
        print(f"[warn] ggml Vulkan backward failed, CPU fallback: {e}")
        ga = grad_out.detach() @ b.detach().t()
        gb = a.detach().t() @ grad_out.detach()
        return ga, gb


torch.library.register_autograd("probe_vk::mm", _mm_backward, setup_context=_mm_setup)


# ---------------- verification ----------------

def check_case(name, a_np, b_np):
    a = torch.from_numpy(a_np)
    b = torch.from_numpy(b_np)
    ref = a @ b
    t0 = time.perf_counter()
    out = torch.ops.probe_vk.mm(a, b)
    t1 = time.perf_counter()
    t2 = time.perf_counter()
    ref2 = a @ b
    t3 = time.perf_counter()
    diff = (out - ref).abs()
    max_abs = float(diff.max())
    denom = ref.abs().clamp_min(1.0)
    max_rel = float((diff / denom).max())
    ok = max_abs < 1e-4
    print(f"[{name}] shape {tuple(a_np.shape)} @ {tuple(b_np.shape)} -> {tuple(out.shape)} "
          f"max_abs_diff={max_abs:.3e} max_rel_diff={max_rel:.3e} "
          f"supports_op={get_vk().last_supports_op} pass={ok} "
          f"vk_ms={(t1 - t0) * 1e3:.2f} cpu_ms={(t3 - t2) * 1e3:.2f}")
    return ok


def main():
    print(f"torch {torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()} "
          f"cuda_device_count={torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"cuda_device_name={torch.cuda.get_device_name(0)} (must NOT be used here)")
    print(f"GGML_VK_VISIBLE_DEVICES={os.environ.get('GGML_VK_VISIBLE_DEVICES')}")
    vk = get_vk()
    print(f"ggml_version={vk.ggml_version}")
    print(f"vk_device_count={vk.device_count}")
    print(f"vk_device_0={vk.device_desc}")
    print(f"vk_device_0_memory_free_MiB={vk.device_free / 1048576:.0f} "
          f"total_MiB={vk.device_total / 1048576:.0f}")
    print(f"backend_is_vk={vk.is_vk}")

    rng = np.random.default_rng(1234)
    all_ok = True
    all_ok &= check_case("small-8x16x32",
                          rng.standard_normal((8, 16)).astype(np.float32),
                          rng.standard_normal((16, 32)).astype(np.float32))
    all_ok &= check_case("mid-64x128x64",
                          rng.standard_normal((64, 128)).astype(np.float32),
                          rng.standard_normal((128, 64)).astype(np.float32))
    all_ok &= check_case("odd-7x13x11",
                          rng.standard_normal((7, 13)).astype(np.float32),
                          rng.standard_normal((13, 11)).astype(np.float32))
    all_ok &= check_case("big-256x256x256",
                          rng.standard_normal((256, 256)).astype(np.float32),
                          rng.standard_normal((256, 256)).astype(np.float32))

    # backward: y = mm_vk(a, b); loss = (y * w).sum()  -> grad_out = w
    a = torch.from_numpy(rng.standard_normal((8, 16)).astype(np.float32)).requires_grad_(True)
    b = torch.from_numpy(rng.standard_normal((16, 32)).astype(np.float32)).requires_grad_(True)
    w = torch.from_numpy(rng.standard_normal((8, 32)).astype(np.float32))
    y = torch.ops.probe_vk.mm(a, b)
    (y * w).sum().backward()
    a2 = a.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    y2 = a2 @ b2
    (y2 * w).sum().backward()
    ga_diff = float((a.grad - a2.grad).abs().max())
    gb_diff = float((b.grad - b2.grad).abs().max())
    bw_ok = max(ga_diff, gb_diff) < 1e-4
    print(f"[backward] grad_a_max_abs_diff={ga_diff:.3e} "
          f"grad_b_max_abs_diff={gb_diff:.3e} pass={bw_ok} "
          f"backward_via={'CPU-FALLBACK' if BACKWARD_FALLBACK_CPU else 'ggml-Vulkan'}")
    all_ok &= bw_ok
    print(f"ALL_PASS={bool(all_ok)} backward_via="
          f"{'CPU-FALLBACK' if BACKWARD_FALLBACK_CPU else 'ggml-Vulkan'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
