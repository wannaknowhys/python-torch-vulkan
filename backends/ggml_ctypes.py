"""ctypes bindings to the ggml DLLs (GgmlVk) for the RX 590 Vulkan backend.

Split from backends/ggml_model.py in Step 7 (see p7-apply/SPLIT-DESIGN.md).
"""

import ctypes
import os
import sys

from .ggml_constants import BIN_DIR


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
    """Union of the M9 and M13 bindings, plus ggml_get_rows (new in Step 2)."""

    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("this script targets the Windows host (O: DLLs)")
        os.add_dll_directory(BIN_DIR)
        self.base = _load("ggml-base.dll")
        try:
            self.ggml_dll = _load("ggml.dll")
        except OSError as e:
            print(f"[warn] ggml.dll failed to load (not needed): {e}")
            self.ggml_dll = None
        self.vk = _load("ggml-vulkan.dll")
        b = self.base
        for fname, restype, argtypes in [
            ("ggml_version", ctypes.c_char_p, []),
            ("ggml_init", ctypes.c_void_p, [GgmlInitParams]),
            ("ggml_free", None, [ctypes.c_void_p]),
            ("ggml_new_tensor_1d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64]),
            ("ggml_new_tensor_2d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]),
            ("ggml_new_tensor_3d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
              ctypes.c_int64]),
            ("ggml_new_tensor_4d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
              ctypes.c_int64, ctypes.c_int64]),
            ("ggml_mul_mat", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_add", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_mul", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_rms_norm", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]),
            ("ggml_silu", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_sigmoid", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_softplus", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_l2_norm", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]),
            ("ggml_ssm_conv", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_gated_delta_net", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
              ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
              ctypes.c_void_p, ctypes.c_int64]),
            ("ggml_swiglu_split", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_reshape_3d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
              ctypes.c_int64]),
            ("ggml_reshape_4d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
              ctypes.c_int64, ctypes.c_int64]),
            ("ggml_permute", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
              ctypes.c_int, ctypes.c_int]),
            ("ggml_transpose", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_cont", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_cont_2d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]),
            ("ggml_concat", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]),
            ("ggml_view_4d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
              ctypes.c_int64, ctypes.c_int64, ctypes.c_size_t, ctypes.c_size_t,
              ctypes.c_size_t, ctypes.c_size_t]),
            ("ggml_rope_ext", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
              ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
              ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
              ctypes.c_float]),
            ("ggml_soft_max_ext", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
              ctypes.c_float]),
            ("ggml_get_rows", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_new_graph", ctypes.c_void_p, [ctypes.c_void_p]),
            ("ggml_build_forward_expand", None,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_backend_alloc_ctx_tensors", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_backend_tensor_set", None,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]),
            ("ggml_backend_tensor_get", None,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]),
            ("ggml_backend_graph_compute", ctypes.c_int,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_backend_supports_op", ctypes.c_bool,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_backend_free", None, [ctypes.c_void_p]),
        ]:
            fn = getattr(b, fname)  # raises AttributeError if not exported
            fn.restype = restype
            fn.argtypes = argtypes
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

    def supports(self, node):
        return bool(self.base.ggml_backend_supports_op(self.backend, node))
