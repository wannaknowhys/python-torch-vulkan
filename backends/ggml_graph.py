"""ggml graph construction: per-layer graph nodes and the rebuild Graph.

Split from backends/ggml_model.py in Step 7 (see p7-apply/SPLIT-DESIGN.md).
"""

import ctypes

import numpy as np

from .ggml_constants import (
    EPS,
    GGML_F32,
    H_HEADS,
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    QKV_DIM,
    S,
    SCALE,
    V_DIM,
)
from .ggml_ctypes import GgmlInitParams
from .ggml_rope import rope_node


def layer_graph_nodes(vk, ctx, B, Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
                      Wn_in, Wn_post, Wn_q, Wn_k, pos_ptr, mask_ptr, M):
    """Build the whole layer-3 graph. Weight ptrs are already-created leaves
    (ggml ne=[K, N], data W.T). Wn_q/Wn_k are 1d (256,) leaves, or 3d
    (256, heads, M) leaves if the 1d broadcast was rejected by the probe.
    Returns (Y_ptr, nodes dict)."""
    b = vk.base
    Hn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, B, ctypes.c_float(EPS)), Wn_in)
    Q2 = b.ggml_mul_mat(ctx, Aq, Hn)
    G2 = b.ggml_mul_mat(ctx, Ag, Hn)
    K2 = b.ggml_mul_mat(ctx, Ak, Hn)
    V2 = b.ggml_mul_mat(ctx, Av, Hn)
    Q3 = b.ggml_reshape_3d(ctx, Q2, HEAD_DIM, HEADS, M)
    K3 = b.ggml_reshape_3d(ctx, K2, HEAD_DIM, KV_HEADS, M)
    V3 = b.ggml_reshape_3d(ctx, V2, HEAD_DIM, KV_HEADS, M)
    Qn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, Q3, ctypes.c_float(EPS)), Wn_q)
    Kn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, K3, ctypes.c_float(EPS)), Wn_k)
    Qr = rope_node(vk, ctx, Qn, pos_ptr)
    Kr = rope_node(vk, ctx, Kn, pos_ptr)
    Qp = b.ggml_permute(ctx, Qr, 0, 2, 1, 3)   # (256, M, 8)
    Kp = b.ggml_permute(ctx, Kr, 0, 2, 1, 3)   # (256, M, 2)
    Vp = b.ggml_permute(ctx, V3, 0, 2, 1, 3)   # (256, M, 2)
    # FIX 2026-11-27 (diag (c)): make Qp/Kp contiguous before S.
    # ggml-vulkan mul_mat_q_f16 downcasts non-contiguous F32 inputs to
    # FP16 first (S raw error 0.24-0.31); same ggml_cont practice as v_cont.
    Qp = b.ggml_cont(ctx, Qp)
    Kp = b.ggml_cont(ctx, Kp)
    S = b.ggml_mul_mat(ctx, Kp, Qp)            # (M, M, 8), GQA grouped broadcast
    P = b.ggml_soft_max_ext(ctx, S, mask_ptr, SCALE, 0.0)
    Vt = b.ggml_cont(ctx, b.ggml_transpose(ctx, Vp))
    O3 = b.ggml_mul_mat(ctx, Vt, P)            # (256, M, 8)
    O3p = b.ggml_permute(ctx, O3, 0, 2, 1, 3)
    O2 = b.ggml_cont_2d(ctx, O3p, HEADS * HEAD_DIM, M)  # (2048, M)
    Gs = b.ggml_sigmoid(ctx, G2)
    Og = b.ggml_mul(ctx, O2, Gs)
    Ao_out = b.ggml_mul_mat(ctx, Ao, Og)       # (1024, M)
    R1 = b.ggml_add(ctx, B, Ao_out)            # residual 1
    H2 = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, R1, ctypes.c_float(EPS)), Wn_post)
    Gm = b.ggml_mul_mat(ctx, Amlpg, H2)
    Um = b.ggml_mul_mat(ctx, Amlpu, H2)
    Hm = b.ggml_swiglu_split(ctx, Gm, Um)
    Ym = b.ggml_mul_mat(ctx, Amlpd, Hm)
    Y = b.ggml_add(ctx, R1, Ym)               # residual 2
    nodes = {"norm_in": Hn, "q_proj": Q2, "gate_proj": G2, "k_proj": K2,
             "v_proj": V2, "q_norm": Qn, "k_norm": Kn, "rope_q": Qr,
             "rope_k": Kr, "scores": S, "softmax": P, "v_cont": Vt, "pv": O3,
             "attn_out": O2, "gate_sigmoid": Gs, "gated": Og, "o_proj": Ao_out,
             "resid1": R1, "norm_post": H2, "mlp_gate": Gm, "mlp_up": Um,
             "mlp_h": Hm, "mlp_out": Ym, "out": Y}
    return Y, nodes


# ---------------- GDN-layer graph nodes (verbatim M13) ----------------

def layer0_graph_nodes(vk, ctx, B, Aqkv, Az, Aa, Ab, Aconv, Aout,
                       Amlpg, Amlpu, Amlpd, Wn_in, Wn_post, Wn_gdn,
                       dt_tiled, ssm_a_tiled, conv_states, state0, M):
    """Build the whole layer-0 graph. Weight ptrs are already-created leaves.
    dt_tiled / ssm_a_tiled are [16, M] leaves (host-tiled per token).
    conv_states is a [3, 6144, 1] zero leaf; state0 is [128, 128, 16, 1] zero.
    Returns (Y_ptr, nodes dict)."""
    b = vk.base
    Hn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, B, ctypes.c_float(EPS)), Wn_in)
    QKV = b.ggml_mul_mat(ctx, Aqkv, Hn)          # [6144, M]
    Z = b.ggml_mul_mat(ctx, Az, Hn)              # [2048, M]
    A_ = b.ggml_mul_mat(ctx, Aa, Hn)             # [16, M]
    Bp = b.ggml_mul_mat(ctx, Ab, Hn)             # [16, M]
    qkv3 = b.ggml_reshape_3d(ctx, QKV, QKV_DIM, M, 1)
    qkvT = b.ggml_transpose(ctx, qkv3)           # [M, 6144, 1]
    conv_in = b.ggml_concat(ctx, conv_states, qkvT, 0)  # [M+3, 6144, 1]
    conv = b.ggml_ssm_conv(ctx, conv_in, Aconv)  # [6144, M]
    conv_s = b.ggml_silu(ctx, conv)
    nb1, nb2 = S * 4, QKV_DIM * 4                # 512 / 24576 bytes
    q = b.ggml_view_4d(ctx, conv_s, S, H_HEADS, M, 1,
                       nb1, nb2, nb2 * M, 0)
    k = b.ggml_view_4d(ctx, conv_s, S, H_HEADS, M, 1,
                       nb1, nb2, nb2 * M, V_DIM * 4)
    v = b.ggml_view_4d(ctx, conv_s, S, H_HEADS, M, 1,
                       nb1, nb2, nb2 * M, 2 * V_DIM * 4)
    ql = b.ggml_l2_norm(ctx, q, ctypes.c_float(EPS))
    kl = b.ggml_l2_norm(ctx, k, ctypes.c_float(EPS))
    gate_pre = b.ggml_add(ctx, A_, dt_tiled)     # [16, M]
    gate_sp = b.ggml_softplus(ctx, gate_pre)
    gate = b.ggml_mul(ctx, gate_sp, ssm_a_tiled)  # [16, M]
    g4 = b.ggml_reshape_4d(ctx, gate, 1, H_HEADS, M, 1)
    b4 = b.ggml_reshape_4d(ctx, Bp, 1, H_HEADS, M, 1)
    beta = b.ggml_sigmoid(ctx, b4)
    gdn = b.ggml_gated_delta_net(ctx, ql, kl, v, g4, beta, state0, 1)
    core = b.ggml_view_4d(ctx, gdn, S, H_HEADS, M, 1,
                          S * 4, V_DIM * 4, V_DIM * 4 * M, 0)
    core_n = b.ggml_rms_norm(ctx, core, ctypes.c_float(EPS))
    core_w = b.ggml_mul(ctx, core_n, Wn_gdn)     # raw norm weight, no +1
    z4 = b.ggml_reshape_4d(ctx, Z, S, H_HEADS, M, 1)
    gated = b.ggml_mul(ctx, core_w, b.ggml_silu(ctx, z4))
    final2 = b.ggml_cont_2d(ctx, gated, V_DIM, M)  # [2048, M]
    Ao_out = b.ggml_mul_mat(ctx, Aout, final2)   # [1024, M]
    R1 = b.ggml_add(ctx, B, Ao_out)
    H2 = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, R1, ctypes.c_float(EPS)), Wn_post)
    Gm = b.ggml_mul_mat(ctx, Amlpg, H2)
    Um = b.ggml_mul_mat(ctx, Amlpu, H2)
    Hm = b.ggml_swiglu_split(ctx, Gm, Um)
    Ym = b.ggml_mul_mat(ctx, Amlpd, Hm)
    Y = b.ggml_add(ctx, R1, Ym)
    nodes = {"norm_in": Hn, "qkv": QKV, "z": Z, "a": A_, "b": Bp,
             "conv_in": conv_in, "conv": conv, "conv_silu": conv_s,
             "q_view": q, "k_view": k, "v_view": v,
             "q_l2": ql, "k_l2": kl, "gate": gate, "beta": beta,
             "gdn": gdn, "core": core, "core_norm": core_n,
             "gated": gated, "final2": final2, "attn_out": Ao_out,
             "resid1": R1, "norm_post": H2, "mlp_gate": Gm, "mlp_up": Um,
             "mlp_h": Hm, "mlp_out": Ym, "out": Y}
    return Y, nodes


def mm_leaf(g, W):
    """Weight leaf: ggml ne=[K, N], data W.T (M6 layout). W is (K, N)."""
    K, N = W.shape
    return g.t2d(GGML_F32, K, N, np.ascontiguousarray(W.T.astype(np.float32)))


def _tiled_16xM(vec, M):
    # Leaf ne=[16, M]; ggml flat order is h + 16*t, i.e. numpy (M, 16) C-order.
    return np.ascontiguousarray(np.tile(vec.astype(np.float32), (M, 1)))


# ---------------- rebuild Graph (verbatim M9) ----------------

class Graph:
    """One ggml ctx + one graph, built per call (rebuild baseline / probes)."""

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
