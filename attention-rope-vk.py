# attention-rope-vk.py -- M8: decomposed attention forward + RoPE on RX 590 Vulkan
# Qwen3.5-0.8B full-attention core (no q/k-norm, no Q-gate: those are M9, see §6):
#   Q/K/V projections (M6-verified) -> reshape -> RoPE (Q,K) -> permute
#   -> S = K @ Q^T (GQA broadcast, grouped) -> causal mask -> softmax (scale 1/16)
#   -> O = P @ V -> permute -> cont_2d -> O projection.
# Follows the canonical llama.cpp wiring (src/llama-graph.cpp build_attn +
# src/models/qwen35.cpp build_layer_attn), cross-checked against
# transformers modeling_qwen3_5.py (reference 1/3) -- see attention-rope.md §0.
# Debugging rule (PROGRESS.md §9): on a bug, compare wiring against the three
# references first; do NOT change the operator itself first.
#
# RoPE conclusion (verified, not assumed -- see attention-rope.md §1):
#   Qwen text RoPE = GPT-NeoX style rotate-half, partial rotary dim 64
#   (head_dim 256 * partial_rotary_factor 0.25), theta = 1e7.
#   ggml_rope_ext(mode=GGML_ROPE_TYPE_NEOX=2, n_dims=64) implements exactly
#   that: pairs (i, i+32), theta_j = pos * 1e7^(-2j/64), dims >= 64 pass through.
#   llama.cpp qwen35 uses ggml_rope_multi (M-RoPE) with sections [11,11,10];
#   for text-only input all three position rows are equal, so it reduces to
#   the same NEOX rotation (ggml.h: NEOX ordering is automatic for MROPE).
#
# Hard constraints carried over (do not re-derive):
#   - ggml_mul_mat(A,B) = A @ B.T; torch X@W maps to A=W.T, B=X.
#   - alloc_ctx_tensors requires ctx no_alloc=true.
#   - RMSNorm is F32-only; no RMSNorm in this graph, all F32.
#   - No FLASH_ATTN anywhere (ggml_compute_backward has no FLASH_ATTN_EXT).
#   - GQA broadcast in ggml mul_mat is GROUPED (CPU impl: i02 = i12 / r2,
#     r2 = ne12/ne02 = 4), i.e. Q heads 0-3 share KV head 0, 4-7 share KV head 1
#     -- exactly transformers repeat_kv / repeat_interleave. The end-to-end
#     comparison against a repeat_interleave reference proves it on Vulkan too.
#   - Causal mask: llama.cpp pattern -- host-filled 0/-inf mask tensor passed
#     as soft_max_ext's mask arg (y = softmax(a*scale + mask)); the
#     diag_mask_inf + NULL-mask variant is probed separately in a subprocess.
#   - V must be transposed AND made contiguous (ggml_cont) before mul_mat(V, P):
#     mul_mat asserts !ggml_is_transposed(a) (llama.cpp: "if (!v_trans)
#     v = ggml_cont(ctx, ggml_transpose(ctx, v))").
#   - Random weights, M6/M7 scales (X *0.1, W *0.05); torch CPU reference.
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
GGML_F32 = 0   # ggml.h:390
GGML_I32 = 26  # ggml.h:416
GGML_ROPE_TYPE_NEOX = 2  # ggml.h:251

HIDDEN = 1024
HEADS = 8
KV_HEADS = 2
HEAD_DIM = 256
ROT_DIM = 64            # head_dim * partial_rotary_factor (0.25)
ROPE_THETA = 1e7        # config rope_parameters.rope_theta
ROPE_N_CTX_ORIG = 262144  # config max_position_embeddings
SCALE = 1.0 / 16.0      # 1/sqrt(head_dim) = 1/sqrt(256)
GQA_GROUPS = HEADS // KV_HEADS  # 4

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
        # --- M4/M6/M7 symbols ---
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
        # --- M8 symbols (verified present in ggml.h; missing ones fail fast) ---
        for fname, restype, argtypes in [
            ("ggml_new_tensor_1d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64]),
            ("ggml_new_tensor_3d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
              ctypes.c_int64]),
            ("ggml_reshape_3d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
              ctypes.c_int64]),
            ("ggml_permute", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
              ctypes.c_int, ctypes.c_int]),
            ("ggml_transpose", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_cont", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_cont_2d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]),
            ("ggml_rope_ext", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
              ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
              ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
              ctypes.c_float]),
            ("ggml_diag_mask_inf", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]),
            ("ggml_soft_max_ext", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
              ctypes.c_float]),
        ]:
            fn = getattr(b, fname)  # raises AttributeError if not exported
            fn.restype = restype
            fn.argtypes = argtypes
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


# ---------------- torch references (transformers modeling_qwen3_5.py, verbatim math) ----------------

def _rope_cos_sin(M):
    """cos/sin exactly as Qwen3_5TextRotaryEmbedding + apply_rotary_pos_emb.
    inv_freq_j = theta^(-2j/rot_dim), j=0..31; freqs = pos * inv_freq.
    recomposition_frequencies is the identity for text-only input (all three
    position rows equal), then cat([c, c]) -> length-64 NeoX layout."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, ROT_DIM, 2, dtype=torch.float64) / ROT_DIM))
    pos = torch.arange(M, dtype=torch.float64)
    freqs = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    cos_full = torch.cat([cos, cos], dim=-1)  # (M, 64)
    sin_full = torch.cat([sin, sin], dim=-1)
    return cos_full.to(torch.float32), sin_full.to(torch.float32)


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def ref_rope(q_t, M):
    """q_t: (M, n_heads, 256) float32. Returns RoPE'd tensor, same shape."""
    cos, sin = _rope_cos_sin(M)  # (M, 64)
    cos = cos.unsqueeze(1)       # (M, 1, 64) broadcasts over heads
    sin = sin.unsqueeze(1)
    rotary_dim = ROT_DIM
    q_rot, q_pass = q_t[..., :rotary_dim], q_t[..., rotary_dim:]
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1)


def ref_attn(x_t, wq_t, wk_t, wv_t, wo_t):
    """Full decomposed attention, transformers eager path (no q/k-norm, no gate:
    M8 core only; the real layer adds those in M9). x: (M,1024)."""
    M = x_t.shape[0]
    q = (x_t @ wq_t).view(M, HEADS, HEAD_DIM).transpose(0, 1)      # (8,M,256)
    k = (x_t @ wk_t).view(M, KV_HEADS, HEAD_DIM).transpose(0, 1)   # (2,M,256)
    v = (x_t @ wv_t).view(M, KV_HEADS, HEAD_DIM).transpose(0, 1)   # (2,M,256)
    q = ref_rope(q.transpose(0, 1), M).transpose(0, 1)  # rope needs (M,heads,256)
    k = ref_rope(k.transpose(0, 1), M).transpose(0, 1)
    # repeat_kv == repeat_interleave, grouped: KV head 0 -> Q heads 0-3, 1 -> 4-7
    k_rep = k.repeat_interleave(GQA_GROUPS, dim=0)
    v_rep = v.repeat_interleave(GQA_GROUPS, dim=0)
    attn = torch.matmul(q, k_rep.transpose(1, 2)) * SCALE  # (8,M,M)
    causal = torch.triu(torch.ones(M, M, dtype=torch.bool), diagonal=1)
    attn = attn.masked_fill(causal, float("-inf"))
    attn = F.softmax(attn, dim=-1, dtype=torch.float32)
    out = torch.matmul(attn, v_rep)  # (8,M,256)
    out = out.transpose(0, 1).reshape(M, HEADS * HEAD_DIM)
    return out @ wo_t


# ---------------- generic per-call graph runner (M6/M7 pattern) ----------------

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

    def t3d(self, typ, ne0, ne1, ne2, data=None):
        p = self.b.ggml_new_tensor_3d(self.ctx, typ, ne0, ne1, ne2)
        if not p:
            raise RuntimeError("ggml_new_tensor_3d returned NULL")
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


def rope_node(vk, ctx, x3, pos_ptr):
    """ggml_rope_ext(ctx, x, pos, NULL, 64, NEOX, 262144, 1e7, 1.0, 0.0, 1.0,
    32.0, 1.0). ext_factor=0 -> plain YaRN-free rotation; attn_factor=1 -> no
    cos/sin scaling (matches transformers attention_scaling=1.0)."""
    return vk.base.ggml_rope_ext(ctx, x3, pos_ptr, None, ROT_DIM,
                                 GGML_ROPE_TYPE_NEOX, ROPE_N_CTX_ORIG,
                                 float(ROPE_THETA), 1.0, 0.0, 1.0, 32.0, 1.0)


def causal_mask_np(M):
    """Additive 0/-inf mask, numpy (M, M): element [query, key] = -inf iff
    key > query. ggml tensor ne=[M, M] reads numpy[q, k], matching this."""
    q = np.arange(M)[:, None]
    k = np.arange(M)[None, :]
    return np.where(k > q, -np.inf, 0.0).astype(np.float32)


def attn_graph_nodes(vk, ctx, X_ptr, Aq, Ak, Av, Ao, pos_ptr, mask_ptr,
                     M, mask_mode="host"):
    """Build the decomposed-attention graph. Returns (Y_ptr, node_supports).
    mask_mode: "host" (llama.cpp pattern: mask tensor arg) or "diag"
    (diag_mask_inf on scores + NULL mask arg; used by the subprocess probe)."""
    b = vk.base
    Q2 = b.ggml_mul_mat(ctx, Aq, X_ptr)
    K2 = b.ggml_mul_mat(ctx, Ak, X_ptr)
    V2 = b.ggml_mul_mat(ctx, Av, X_ptr)
    Q3 = b.ggml_reshape_3d(ctx, Q2, HEAD_DIM, HEADS, M)
    K3 = b.ggml_reshape_3d(ctx, K2, HEAD_DIM, KV_HEADS, M)
    V3 = b.ggml_reshape_3d(ctx, V2, HEAD_DIM, KV_HEADS, M)
    Qr = rope_node(vk, ctx, Q3, pos_ptr)
    Kr = rope_node(vk, ctx, K3, pos_ptr)
    Qp = b.ggml_permute(ctx, Qr, 0, 2, 1, 3)   # (256, M, 8)
    Kp = b.ggml_permute(ctx, Kr, 0, 2, 1, 3)   # (256, M, 2)
    Vp = b.ggml_permute(ctx, V3, 0, 2, 1, 3)   # (256, M, 2)
    # FIX 2026-11-27 (diag (c)): make Qp/Kp contiguous before S.
    # ggml-vulkan mul_mat_q_f16 downcasts non-contiguous F32 inputs to
    # FP16 first (S raw error 0.24-0.31); same ggml_cont practice as v_cont.
    Qp = b.ggml_cont(ctx, Qp)
    Kp = b.ggml_cont(ctx, Kp)
    S = b.ggml_mul_mat(ctx, Kp, Qp)            # (M, M, 8), GQA broadcast
    if mask_mode == "host":
        P = b.ggml_soft_max_ext(ctx, S, mask_ptr, SCALE, 0.0)
    elif mask_mode == "diag":
        Sm = b.ggml_diag_mask_inf(ctx, S, 0)
        P = b.ggml_soft_max_ext(ctx, Sm, None, SCALE, 0.0)
    else:
        raise ValueError(f"unknown mask_mode {mask_mode}")
    Vt = b.ggml_cont(ctx, b.ggml_transpose(ctx, Vp))  # (M, 256, 2), contiguous
    O3 = b.ggml_mul_mat(ctx, Vt, P)            # (256, M, 8)
    O3p = b.ggml_permute(ctx, O3, 0, 2, 1, 3)  # (256, 8, M)
    O2 = b.ggml_cont_2d(ctx, O3p, HEADS * HEAD_DIM, M)  # (2048, M)
    Y = b.ggml_mul_mat(ctx, Ao, O2)            # (1024, M) == numpy (M, 1024)
    nodes = {"rope_q": Qr, "rope_k": Kr, "scores": S, "softmax": P,
             "v_cont": Vt, "pv": O3, "out": Y}
    return Y, nodes


def mm_leaf(g, W):
    """Weight leaf: ggml ne=[K, N], data W.T (M6 layout). W is (K, N)."""
    K, N = W.shape
    return g.t2d(GGML_F32, K, N, np.ascontiguousarray(W.T.astype(np.float32)))


def attn_fwd_rebuild(vk, X, Wq, Wk, Wv, Wo, mask_mode="host"):
    """Full attention, graph rebuilt per call (correctness + rebuild baseline)."""
    M = X.shape[0]
    with Graph(vk) as g:
        Aq = mm_leaf(g, Wq)
        Ak = mm_leaf(g, Wk)
        Av = mm_leaf(g, Wv)
        Ao = mm_leaf(g, Wo)
        Xp = g.t2d(GGML_F32, HIDDEN, M, np.ascontiguousarray(X))
        pos = g.t2d(GGML_I32, M, 1, np.arange(M, dtype=np.int32))
        if mask_mode == "host":
            mask = g.t2d(GGML_F32, M, M, causal_mask_np(M))
            mask_ptr = mask
        else:
            mask_ptr = None
        Y, nodes = attn_graph_nodes(vk, g.ctx, Xp, Aq, Ak, Av, Ao, pos,
                                    mask_ptr, M, mask_mode)
        for name, node in nodes.items():
            if not vk.supports(node):
                raise RuntimeError(f"supports_op({name}) == false on Vulkan")
        return g.run(Y, (M, HIDDEN), np.float32)


# ---------------- resident attention (M7 pattern) ----------------

class ResidentAttn:
    """One backend/ctx/graph/buffer per seq length. QKV/O weights, pos and the
    causal mask are uploaded once in bind(); per call only X is swapped."""

    def __init__(self, vk, Wq, Wk, Wv, Wo, mask_mode="host"):
        self.vk = vk
        self.b = vk.base
        self.mask_mode = mask_mode
        self.ctx = self.b.ggml_init(GgmlInitParams(16 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.graph = None
        self.M = None
        self.Aq = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, HEADS * HEAD_DIM)
        self.Ak = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, KV_HEADS * HEAD_DIM)
        self.Av = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, KV_HEADS * HEAD_DIM)
        self.Ao = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HEADS * HEAD_DIM, HIDDEN)
        self._wq_t = np.ascontiguousarray(Wq.T.astype(np.float32))
        self._wk_t = np.ascontiguousarray(Wk.T.astype(np.float32))
        self._wv_t = np.ascontiguousarray(Wv.T.astype(np.float32))
        self._wo_t = np.ascontiguousarray(Wo.T.astype(np.float32))
        self.weight_bytes = (self._wq_t.nbytes + self._wk_t.nbytes
                             + self._wv_t.nbytes + self._wo_t.nbytes)

    def bind(self, M):
        b = self.b
        if self.graph is not None:
            raise RuntimeError("bind() called twice on one ResidentAttn; "
                               "make one instance per seq length")
        self.M = M
        self.B = b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, M)
        self.pos = b.ggml_new_tensor_1d(self.ctx, GGML_I32, M)
        self._pos = np.arange(M, dtype=np.int32)
        if self.mask_mode == "host":
            self.mask = b.ggml_new_tensor_2d(self.ctx, GGML_F32, M, M)
            self._mask = causal_mask_np(M)
            mask_ptr = self.mask
        else:
            self.mask = None
            mask_ptr = None
        Y, nodes = attn_graph_nodes(self.vk, self.ctx, self.B, self.Aq,
                                    self.Ak, self.Av, self.Ao, self.pos,
                                    mask_ptr, M, self.mask_mode)
        self.Y = Y
        self.nodes = nodes
        for name, node in nodes.items():
            if not self.vk.supports(node):
                raise RuntimeError(f"supports_op({name}) == false on Vulkan")
        graph = b.ggml_new_graph(self.ctx)
        b.ggml_build_forward_expand(graph, self.Y)
        self.buf = b.ggml_backend_alloc_ctx_tensors(self.ctx, self.vk.backend)
        if not self.buf:
            raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
        for ptr, arr in ((self.Aq, self._wq_t), (self.Ak, self._wk_t),
                         (self.Av, self._wv_t), (self.Ao, self._wo_t)):
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        b.ggml_backend_tensor_set(self.pos, self._pos.ctypes.data_as(ctypes.c_void_p),
                                  0, self._pos.nbytes)
        if self.mask is not None:
            b.ggml_backend_tensor_set(self.mask, self._mask.ctypes.data_as(ctypes.c_void_p),
                                      0, self._mask.nbytes)
        self.graph = graph

    def run(self, X):
        b = self.b
        x = np.ascontiguousarray(X, dtype=np.float32)
        if x.shape != (self.M, HIDDEN):
            raise ValueError(f"run: X shape {x.shape} != bound ({self.M}, {HIDDEN})")
        b.ggml_backend_tensor_set(self.B, x.ctypes.data_as(ctypes.c_void_p),
                                  0, x.nbytes)
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        if status != 0:
            raise RuntimeError(f"graph_compute status {status}")
        out = np.empty((self.M, HIDDEN), dtype=np.float32)
        b.ggml_backend_tensor_get(self.Y, out.ctypes.data_as(ctypes.c_void_p),
                                  0, out.nbytes)
        return out

    def run_stages(self, X):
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
        out = np.empty((self.M, HIDDEN), dtype=np.float32)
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


def rope_only(vk, q_np, M, n_heads):
    """RoPE alone, rebuilt graph: (M, n_heads, 256) -> reshape_3d -> rope_ext.
    The (M, n_heads, 256) C-order bytes are exactly the ggml ne=[256, n_heads,
    M] layout (d fastest, then head, then token), so no transpose is needed."""
    with Graph(vk) as g:
        leaf = g.t2d(GGML_F32, n_heads * HEAD_DIM, M,
                     np.ascontiguousarray(q_np.reshape(M, n_heads * HEAD_DIM)))
        q3 = g.b.ggml_reshape_3d(g.ctx, leaf, HEAD_DIM, n_heads, M)
        pos = g.t2d(GGML_I32, M, 1, np.arange(M, dtype=np.int32))
        r = rope_node(vk, g.ctx, q3, pos)
        if not vk.supports(r):
            raise RuntimeError("supports_op(rope) == false on Vulkan")
        out = g.run(r, (M, n_heads * HEAD_DIM), np.float32)
        return out.reshape(M, n_heads, HEAD_DIM)


# ---------------- verification ----------------

def main():
    vk = GgmlVk()
    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}")
    print(f"ggml_version={vk.ggml_version}")
    free0, total0 = vk.free_mib()
    print(f"vk_device_count={vk.device_count} vk_device_0={vk.device_desc} "
          f"backend_is_vk={vk.is_vk} free_MiB={free0:.0f} total_MiB={total0:.0f}")
    print("M8: decomposed attention forward + RoPE (Qwen3.5-0.8B full-attn core): "
          "8 heads / 2 KV heads / head_dim 256 / rotary_dim 64 / theta 1e7 / "
          "scale 1/16 / GQA groups 4; random weights, M6/M7 scales (X*0.1, W*0.05); "
          "mask = host 0/-inf tensor (llama.cpp pattern)")

    probe = os.environ.get("ATTN_PROBE")
    if probe == "mask-a":
        # Subprocess-isolated variant: diag_mask_inf on scores + NULL mask arg
        # to soft_max_ext (instead of the host mask tensor). An abort here
        # must not kill the main run.
        rng = np.random.default_rng(777)
        M = 32
        X = rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1
        Wq = rng.standard_normal((HIDDEN, HEADS * HEAD_DIM)).astype(np.float32) * 0.05
        Wk = rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)).astype(np.float32) * 0.05
        Wv = rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)).astype(np.float32) * 0.05
        Wo = rng.standard_normal((HEADS * HEAD_DIM, HIDDEN)).astype(np.float32) * 0.05
        ref = ref_attn(torch.from_numpy(X), torch.from_numpy(Wq),
                       torch.from_numpy(Wk), torch.from_numpy(Wv),
                       torch.from_numpy(Wo)).numpy()
        out = attn_fwd_rebuild(vk, X, Wq, Wk, Wv, Wo, mask_mode="diag")
        ok = check("attn-diagmask-nullmask-32x1024 [probe-subprocess]", out, ref,
                   2e-3, True, None, "diag_mask_inf + soft_max_ext(NULL mask)")
        return 0 if ok else 1
    if probe:
        print(f"[probe] unknown ATTN_PROBE={probe}")
        return 2

    rng = np.random.default_rng(777)
    all_ok = True

    # ---- 1. RoPE alone (Q 8 heads + K 2 heads), seq 8/32/128 ----
    for M in (8, 32, 128):
        q_np = rng.standard_normal((M, HEADS, HEAD_DIM)).astype(np.float32) * 0.1
        ref_q = ref_rope(torch.from_numpy(q_np), M).numpy()
        out_q = rope_only(vk, q_np, M, HEADS)
        all_ok &= check(f"rope-q-{M}x8x256", out_q, ref_q, 1e-5, True, None,
                        "NEOX n_dims=64 theta=1e7")
        k_np = rng.standard_normal((M, KV_HEADS, HEAD_DIM)).astype(np.float32) * 0.1
        ref_k = ref_rope(torch.from_numpy(k_np), M).numpy()
        out_k = rope_only(vk, k_np, M, KV_HEADS)
        all_ok &= check(f"rope-k-{M}x2x256", out_k, ref_k, 1e-5, True, None,
                        "NEOX n_dims=64 theta=1e7")
        # dims >= 64 must pass through unchanged: compare the tail directly
        tail_diff = float(np.abs(out_q[..., ROT_DIM:].astype(np.float64)
                                 - q_np[..., ROT_DIM:].astype(np.float64)).max())
        ok_tail = tail_diff == 0.0
        print(f"[rope-passthrough-{M}] tail_dims_64_255_max_abs_diff={tail_diff:.3e} "
              f"pass={ok_tail} (must be exactly 0.0)")
        all_ok &= ok_tail

    # ---- 2. Resident full attention: correctness + swap + timing, seq 8/32/128 ----
    for M in (8, 32, 128):
        X0 = rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1
        Wq = rng.standard_normal((HIDDEN, HEADS * HEAD_DIM)).astype(np.float32) * 0.05
        Wk = rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)).astype(np.float32) * 0.05
        Wv = rng.standard_normal((HIDDEN, KV_HEADS * HEAD_DIM)).astype(np.float32) * 0.05
        Wo = rng.standard_normal((HEADS * HEAD_DIM, HIDDEN)).astype(np.float32) * 0.05
        ref = ref_attn(torch.from_numpy(X0), torch.from_numpy(Wq),
                       torch.from_numpy(Wk), torch.from_numpy(Wv),
                       torch.from_numpy(Wo)).numpy()
        free_before, _ = vk.free_mib()
        res = ResidentAttn(vk, Wq, Wk, Wv, Wo, mask_mode="host")
        res.bind(M)
        free_after, _ = vk.free_mib()
        out0 = res.run(X0)
        all_ok &= check(f"attn-resident-f32-{M}x1024", out0, ref, 2e-3, True,
                        None, f"resident weights={res.weight_bytes / 1048576:.1f}MiB "
                        f"free_delta={free_before - free_after:.1f}MiB")
        X1 = rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1
        ref1 = ref_attn(torch.from_numpy(X1), torch.from_numpy(Wq),
                        torch.from_numpy(Wk), torch.from_numpy(Wv),
                        torch.from_numpy(Wo)).numpy()
        out1 = res.run(X1)
        all_ok &= check(f"attn-resident-f32-{M}x1024-input2", out1, ref1, 2e-3,
                        True, None, "swapped input, same graph")
        out0b = res.run(X0)
        swap_diff = float(np.abs(out0b.astype(np.float64)
                                 - out0.astype(np.float64)).max())
        ok_swap = swap_diff == 0.0
        print(f"[attn-resident-swap-{M}x1024] rerun_X0_max_abs_diff_vs_first="
              f"{swap_diff:.3e} pass={ok_swap} (must be exactly 0.0)")
        all_ok &= ok_swap

        med, ts = timed(lambda: res.run(
            rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1),
            n_warm=3, n_timed=10)
        print(f"[attn-resident-timing-{M}x1024] resident_median_ms={med:.2f} "
              f"min_ms={min(ts):.2f} max_ms={max(ts):.2f} "
              f"(warmup=3 timed=10, fresh random input each call)")
        for _ in range(3):
            res.run_stages(rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1)
        stages = []
        for _ in range(10):
            _, st = res.run_stages(
                rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1)
            stages.append(st)
        s_med = [statistics.median(s[i] for s in stages) for i in range(3)]
        print(f"[attn-resident-stages-{M}x1024] set_HtoD_ms={s_med[0]:.2f} "
              f"compute_ms={s_med[1]:.2f} get_DtoH_ms={s_med[2]:.2f} "
              f"sum_ms={sum(s_med):.2f} transfer_share="
              f"{(s_med[0] + s_med[2]) / sum(s_med) * 100:.0f}% "
              f"(medians, warmup=3 timed=10)")
        res.close()

        def rebuild_once():
            return attn_fwd_rebuild(vk, X0, Wq, Wk, Wv, Wo, mask_mode="host")
        med_re, ts_re = timed(rebuild_once, n_warm=2, n_timed=5)
        print(f"[attn-rebuild-timing-{M}x1024] rebuild_median_ms={med_re:.2f} "
              f"min_ms={min(ts_re):.2f} max_ms={max(ts_re):.2f} "
              f"speedup_vs_resident={med_re / med:.2f}x "
              f"(warmup=2 timed=5; resident median {med:.2f} ms from above)")

    # ---- 3. Mask variant probe: diag_mask_inf + NULL mask, subprocess-isolated ----
    print("[mask-a-probe] diag_mask_inf + soft_max_ext(NULL mask) -- "
          "subprocess-isolated (ATTN_PROBE=mask-a)")
    env = dict(os.environ)
    env["ATTN_PROBE"] = "mask-a"
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__)],
                           env=env, capture_output=True, text=True, timeout=300)
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])
        print(f"[probe-subprocess mask-a] returncode={r.returncode} tail: {tail}")
        all_ok &= (r.returncode == 0)
    except Exception as e:
        print(f"[probe-subprocess mask-a] harness error: {type(e).__name__}: {e}")
        all_ok = False

    print(f"ALL_PASS={bool(all_ok)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
