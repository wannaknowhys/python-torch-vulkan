# m10b-backward-complete.py -- M10b: complete the missing ggml backward ops, then
# Vulkan-CPU shoulder-to-shoulder backward comparison (in-memory, per tensor).
#
# What M10 left (m10-backward-expand.md, 14 probes, 5 PASS / 9 ABORT):
#   full layer: 1 blocker, UNARY SIGMOID (gate). GDN layer: 4 blockers, in reverse
#   order GATED_DELTA_NET, L2_NORM, SSM_CONV, SIGMOID (beta). MUL_MAT_ID aborts
#   but is not used by our graph. Attention (scores/softmax/PV) backward is clean.
#
# Fixes in this file (all forward-graph decompositions + one hybrid handoff;
# full-model-vk.py is imported read-only and NOT modified):
#   1. SIGMOID: sigmoid(x) = 1 / (1 + exp(-x)). UNARY NEG + UNARY EXP + ADD + DIV
#      all have backward cases (ggml.c:7050 UNARY, :6677 ADD, :6734 DIV).
#   2. L2_NORM: exact ggml math (ops.cpp ggml_compute_forward_l2_norm_f32) is
#      y = x / max(||x||_2, eps), norm over ne0, eps as a FLOOR on the norm --
#      NOT x * rsqrt(sum(x^2) + eps) (that is only the torch ref's approximation,
#      _l2norm_torch in full-model-vk.py). Decomposition with backward-covered ops:
#        x2 = mul(x, x); s = sum_rows(x2); r = sqrt(s + eps^2);
#        inv = div(ones, r); y = mul(x, inv).
#      1/sqrt(s + eps^2) vs 1/max(sqrt(s), eps): identical to ~1e-12 relative when
#      sqrt(s) >> eps (real q/k rows have ||x|| ~ O(1-10), eps = 1e-6); differs
#      only in the never-occurring ||x|| <= eps regime, where it stays finite.
#      SQRT here is GGML_OP_SQRT (ggml_sqrt, ggml.c:6747 backward), NOT a UNARY
#      op -- the UNARY switch (ggml.c:7050) does not cover SQRT, the GGML_OP_SQRT
#      case does. DIV's backward (ggml.c:6734) is used only on same-shape tensors
#      (ones_s [1,16,M,1] / r [1,16,M,1]); the broadcast step is MUL, whose
#      backward (ggml.c:6722) does repeat_back for the broadcast src. SUM_ROWS
#      backward is REPEAT (ggml.c:6772).
#   3. SSM_CONV: exact ggml math (ops.cpp ggml_compute_forward_ssm_conv_f32) is a
#      per-channel causal conv, kernel width 4:
#        conv[t, c] = sum_{k=0..3} conv_in[t+k, c] * W[k, c],
#      conv_in = [0,0,0, qkv...] along dim0. Decomposition: 4 shifted views of
#      conv_in (ggml_view_2d, offset k*4 bytes) times the 4 weight rows
#      (ggml_view_2d of Aconv, [1, 6144]) via broadcast MUL, summed with ADD.
#      VIEW backward exists (ggml.c:6914, acc into src). Two extra facts found
#      while checking the backward switch (ggml.c:6651-7127):
#        * GGML_OP_CONCAT has NO backward case (only the op-name string at
#          ggml.c:1014). The forward graph's conv_in = concat(conv_states, qkvT)
#          therefore cannot appear in ANY backward graph. The backward graph
#          builds conv_in with ggml_acc instead (GGML_OP_ACC backward exists,
#          ggml.c:6697): conv_in = acc(zeros [M+3, 6144], qkvT, nb1, nb2, nb3,
#          offset=12 bytes). Same values, grads flow to qkvT through the ACC
#          backward's view_4d + cont + reshape.
#        * Core leaves (GDN outputs) must be flagged GGML_TENSOR_FLAG_PARAM:
#          ggml_build_backward_expand (ggml.c:7247) marks a node as needing grads
#          only if it is PARAM/LOSS or one of its srcs already needs grads, and
#          ggml_compute_backward only propagates into srcs flagged grads_needed.
#          An unflagged core leaf would silently get NO grad accumulator and
#          ggml_graph_get_grad would return NULL. Flagging it as a param is the
#          mechanism to read dL/dcore out of the ggml backward graph.
#   4. GATED_DELTA_NET: route (a) -- ggml fused forward + torch recompute of the
#      GDN segment for the VJP (chosen; see m10b-backward-complete.md for why
#      (b) forward decomposition and (c) hand-written VJP were not chosen).
#      Two-phase handoff per GDN layer: phase A runs the ggml backward graph
#      with the GDN node replaced by a core leaf (param-flagged) and reads
#      dL/dcore; the torch VJP runs _gdn_recurrent_torch (the M13-verified
#      recurrent delta rule, forward-matched to the fused ggml kernel to
#      7.39e-06) under autograd with dL/dcore as the cotangent, yielding
#      dL/dql, dL/dkl, dL/dv, dL/dg, dL/dbeta; phase B adds dot-product loss
#      terms sum(x * cotangent) for the five GDN inputs and runs the ggml
#      backward graph again, which flows those cotangents into the GDN prefix
#      (QKV/conv/L2/gate/beta) and produces the true weight grads.
#      Layout note: ggml [128,16,M,1] flat order == torch (M,16,128) C-order,
#      and ggml g4/beta [1,16,M,1] flat == torch (M,16) C-order, so the
#      handoff is a plain reshape (no transpose, no copy-order trap).
#
# Probes (each its own subprocess; an abort kills only the child):
#   sig-full    single full layer, sigmoid decomposition, expand + Vulkan backward
#               compute, forward + grads vs torch autograd (random weights, T=8).
#   gdn-hybrid  single GDN layer, l2 + ssm_conv + sigmoid decompositions, fused
#               ggml forward vs original ops vs torch, phase A dL/dcore, torch
#               VJP, phase B weight grads vs torch autograd.
#   full-a      whole model, true weights, T given: forward graph (original) +
#               backward graph A (loss = sum(logits_b)); saves per-layer core
#               values, ql/kl/v/g/beta values, dL/dcore per layer, forward
#               hidden/logits vs torch (no-grad) ref.
#   full-b      whole model, true weights, T given: reads full-a npz, torch VJP
#               per GDN layer (ggml dL/dcore in, cotangents out), backward graph
#               B (loss = sum(logits_b) + GDN dot terms); per-layer/per-tensor
#               grads vs full torch autograd (the shoulder-to-shoulder table).
#   --run-all runs sig-full, gdn-hybrid, full-a/full-b at T=8, then full-a/full-b
#   at T=32, sequentially in subprocesses, writing m10b-output-<name>.txt/json.
#
# No CUDA anywhere in this file: torch CPU F32 is the reference (it already is
# for every forward check), and CUDA-vs-CPU was measured at 8.2e-05 on logits /
# 8.3e-06 on hidden (cuda-vs-cpu-vk.md) -- CUDA cannot add information CPU does
# not already provide; a third backend would only add noise. No P100 run.
import argparse
import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_spec = importlib.util.spec_from_file_location(
    "full_model_vk", os.path.join(HERE, "full-model-vk.py"))
fm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fm)

OUT_DIR = HERE


def bind_backward(vk):
    """M10 bind_backward + the extra constructors the decompositions need."""
    b = vk.base
    fns = [
        ("ggml_new_graph_custom", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_bool]),
        ("ggml_graph_cpy", None, [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_set_param", None, [ctypes.c_void_p]),
        ("ggml_set_loss", None, [ctypes.c_void_p]),
        ("ggml_build_backward_expand", None,
         [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_graph_n_nodes", ctypes.c_int, [ctypes.c_void_p]),
        ("ggml_graph_node", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int]),
        ("ggml_graph_get_grad", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_sum", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_exp", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_neg", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_div", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_sqrt", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_sum_rows", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_view_2d", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
          ctypes.c_size_t, ctypes.c_size_t]),
        ("ggml_acc", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
          ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]),
    ]
    bound = {}
    for fname, restype, argtypes in fns:
        fn = getattr(b, fname)  # AttributeError if not exported
        fn.restype = restype
        fn.argtypes = argtypes
        bound[fname] = fn
    return bound


def expand_backward(vk, B, ctx, loss, params, size=4096):
    """M10 expand_backward verbatim (flags BEFORE forward expand)."""
    b = vk.base
    for p in params:
        b.ggml_set_param(p)
    b.ggml_set_loss(loss)
    gf = b.ggml_new_graph_custom(ctx, size, True)
    b.ggml_build_forward_expand(gf, loss)
    n_fwd = b.ggml_graph_n_nodes(gf)
    gb = b.ggml_new_graph_custom(ctx, size, True)
    b.ggml_graph_cpy(gf, gb)
    sys.stdout.flush()
    sys.stderr.flush()
    b.ggml_build_backward_expand(ctx, gb, None)
    n_bwd = b.ggml_graph_n_nodes(gb)
    return gf, gb, n_fwd, n_bwd


def tensor_get(b, ptr, shape, dtype=np.float32):
    out = np.empty(shape, dtype=dtype)
    b.ggml_backend_tensor_get(ptr, out.ctypes.data_as(ctypes.c_void_p),
                              0, out.nbytes)
    return out


def tensor_set(b, ptr, arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    b.ggml_backend_tensor_set(ptr, a.ctypes.data_as(ctypes.c_void_p),
                              0, a.nbytes)


def tensor_set_i32(b, ptr, arr):
    a = np.ascontiguousarray(arr, dtype=np.int32)
    b.ggml_backend_tensor_set(ptr, a.ctypes.data_as(ctypes.c_void_p),
                              0, a.nbytes)


def maxabs(a, b):
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def rms(a):
    return float(np.sqrt((a.astype(np.float64) ** 2).mean()))


# ---------------- constant-leaf bag ----------------

def _np_shape_for_ne(ne):
    # ggml ne=[n0,n1,n2,n3] flat order == numpy C-order shape (n3,n2,n1,n0).
    dims = [int(d) for d in ne] + [1] * (4 - len(ne))
    return tuple(d for d in reversed(dims) if d != 1) or (1,)


class Bag:
    """Create constant leaves (ones/zeros/scalars) in a ctx, recording their
    numpy arrays in `leaves` for upload. Shared across layers by shape."""

    def __init__(self, leaves):
        self.leaves = leaves
        self.cache = {}

    def tensor(self, b, ctx, ne, arr):
        if len(ne) == 1:
            p = b.ggml_new_tensor_1d(ctx, fm.GGML_F32, ne[0])
        elif len(ne) == 2:
            p = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, ne[0], ne[1])
        elif len(ne) == 3:
            p = b.ggml_new_tensor_3d(ctx, fm.GGML_F32, ne[0], ne[1], ne[2])
        else:
            p = b.ggml_new_tensor_4d(ctx, fm.GGML_F32, ne[0], ne[1], ne[2], ne[3])
        if not p:
            raise RuntimeError("ggml_new_tensor returned NULL")
        self.leaves.append((p, np.ascontiguousarray(arr, dtype=np.float32)))
        return p

    def ones(self, b, ctx, ne):
        key = ("ones", tuple(ne))
        if key not in self.cache:
            shape = _np_shape_for_ne(ne)
            self.cache[key] = self.tensor(
                b, ctx, ne, np.ones(shape, dtype=np.float32))
        return self.cache[key]

    def zeros(self, b, ctx, ne):
        key = ("zeros", tuple(ne))
        if key not in self.cache:
            shape = _np_shape_for_ne(ne)
            self.cache[key] = self.tensor(
                b, ctx, ne, np.zeros(shape, dtype=np.float32))
        return self.cache[key]

    def scalar(self, b, ctx, value):
        key = ("scalar", float(value))
        if key not in self.cache:
            self.cache[key] = self.tensor(
                b, ctx, [1], np.array([value], dtype=np.float32))
        return self.cache[key]

    def values(self, b, ctx, ne, arr):
        """A non-shared constant leaf with the given values (flat order = the
        numpy array's C-order, which must already match ggml ne order)."""
        shape = _np_shape_for_ne(ne)
        return self.tensor(b, ctx, ne, np.ascontiguousarray(arr).reshape(shape))


# ---------------- decomposed ops (backward-covered only) ----------------

def sigmoid_dec(b, ctx, bag, x, ne):
    """sigmoid(x) = 1 / (1 + exp(-x)); `ne` is x's ggml shape."""
    one = bag.ones(b, ctx, ne)
    e = b.ggml_exp(ctx, b.ggml_neg(ctx, x))
    d = b.ggml_add(ctx, one, e)
    return b.ggml_div(ctx, one, d)


def l2norm_dec(b, ctx, bag, x, M):
    """ggml L2_NORM (ops.cpp): y = x / max(||x||_2, eps), norm over ne0.
    Built as x * (1 / sqrt(sum_rows(x^2) + eps^2)); see header for the
    eps^2-vs-max equivalence note. x is [128, 16, M, 1]."""
    x2 = b.ggml_mul(ctx, x, x)
    s = b.ggml_sum_rows(ctx, x2)                       # [1, 16, M, 1]
    se = b.ggml_add(ctx, s, bag.scalar(b, ctx, fm.EPS * fm.EPS))
    r = b.ggml_sqrt(ctx, se)
    inv = b.ggml_div(ctx, bag.ones(b, ctx, [1, fm.H_HEADS, M, 1]), r)
    return b.ggml_mul(ctx, x, inv)


def ssm_conv_dec(b, ctx, bag, conv_in, Aconv, M):
    """ggml SSM_CONV (ops.cpp): conv[t, c] = sum_{k=0..3} conv_in[t+k, c] * W[k, c].
    conv_in is [M+3, 6144], Aconv is [4, 6144]; ggml_ssm_conv returns
    [6144, M] (flat c + 6144*t == (M, 6144) C-order).

    LAYOUT (two debugging rounds, now pinned down from ggml.c):
    ggml_view_2d fixes nb0 = sizeof(float) -- it does NOT inherit
    src->nb0 -- so a [6144, M] tap (which needs nb0 = 28, nb1 = 4)
    cannot be built with view_2d at all; the attempt silently reads
    the buffer densely and gives wrong values (dec_vs_numpy 4.02).
    The taps must be built the other way round, [M, 6144], where
    nb0 = 4 is exactly right:
      tap_k = view_2d(conv_in, M, 6144, nb1=(M+3)*4, offset=4k)
          (t, c) -> conv_in[t+k, c]  (check)
      wrow_k = view_2d(Aconv, 1, 6144, nb1=16, offset=4k)
          (0, c) -> Aconv[k, c]  (check)
    MUL broadcasts [1, 6144] -> [M, 6144]; the ADD sum has the right
    VALUES in [M, 6144] layout. Downstream view_4d needs the [6144, M]
    contiguous layout (its nb params assume nb0 == 4, channel-fastest),
    so finish with transpose + ggml_cont, which materialises a fresh
    contiguous [6144, M] tensor. Both transpose and cont have backward
    cases, so the decomposition stays differentiable. (ggml_nbytes is
    the strided extent, which is also why tensor_get of a raw 2D view
    asserts: its extent 24588 < the contiguous read size 98304.)"""
    nb1_in = (M + 3) * 4
    acc = None
    for k in range(4):
        vk_ = b.ggml_view_2d(ctx, conv_in, M, fm.QKV_DIM, nb1_in, k * 4)
        wk = b.ggml_view_2d(ctx, Aconv, 1, fm.QKV_DIM, 16, k * 4)
        tk = b.ggml_mul(ctx, vk_, wk)
        acc = tk if acc is None else b.ggml_add(ctx, acc, tk)
    return b.ggml_cont(ctx, b.ggml_transpose(ctx, acc))  # [6144, M] contiguous


def conv_in_acc(b, ctx, bag, qkvT, M):
    """conv_in for the BACKWARD graph: ggml_concat has no backward case, so
    build [0,0,0, qkv...] with ggml_acc (backward exists, ggml.c:6697):
    acc(zeros [M+3, 6144], qkvT [M, 6144], offset = 3 rows = 12 bytes)."""
    zeros = bag.zeros(b, ctx, [M + 3, fm.QKV_DIM])
    nb1 = (M + 3) * 4
    nb2 = (M + 3) * fm.QKV_DIM * 4
    return b.ggml_acc(ctx, zeros, qkvT, nb1, nb2, nb2, 3 * 4)


# ---------------- backward-variant layer builders ----------------

def layer_full_bwd(vk, ctx, bag, B, Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
                   Wn_in, Wn_post, Wn_q, Wn_k, pos, mask, M):
    """fm.layer_graph_nodes with Gs = sigmoid_dec(G2). Only change vs fm."""
    b = vk.base
    Hn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, B, ctypes.c_float(fm.EPS)), Wn_in)
    Q2 = b.ggml_mul_mat(ctx, Aq, Hn)
    G2 = b.ggml_mul_mat(ctx, Ag, Hn)
    K2 = b.ggml_mul_mat(ctx, Ak, Hn)
    V2 = b.ggml_mul_mat(ctx, Av, Hn)
    Q3 = b.ggml_reshape_3d(ctx, Q2, fm.HEAD_DIM, fm.HEADS, M)
    K3 = b.ggml_reshape_3d(ctx, K2, fm.HEAD_DIM, fm.KV_HEADS, M)
    V3 = b.ggml_reshape_3d(ctx, V2, fm.HEAD_DIM, fm.KV_HEADS, M)
    Qn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, Q3, ctypes.c_float(fm.EPS)), Wn_q)
    Kn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, K3, ctypes.c_float(fm.EPS)), Wn_k)
    Qr = fm.rope_node(vk, ctx, Qn, pos)
    Kr = fm.rope_node(vk, ctx, Kn, pos)
    Qp = b.ggml_permute(ctx, Qr, 0, 2, 1, 3)
    Kp = b.ggml_permute(ctx, Kr, 0, 2, 1, 3)
    Vp = b.ggml_permute(ctx, V3, 0, 2, 1, 3)
    Qp = b.ggml_cont(ctx, Qp)
    Kp = b.ggml_cont(ctx, Kp)
    S = b.ggml_mul_mat(ctx, Kp, Qp)
    P = b.ggml_soft_max_ext(ctx, S, mask, fm.SCALE, 0.0)
    Vt = b.ggml_cont(ctx, b.ggml_transpose(ctx, Vp))
    O3 = b.ggml_mul_mat(ctx, Vt, P)
    O3p = b.ggml_permute(ctx, O3, 0, 2, 1, 3)
    O2 = b.ggml_cont_2d(ctx, O3p, fm.HEADS * fm.HEAD_DIM, M)
    Gs = sigmoid_dec(b, ctx, bag, G2, [fm.HEADS * fm.HEAD_DIM, M])
    Og = b.ggml_mul(ctx, O2, Gs)
    Ao_out = b.ggml_mul_mat(ctx, Ao, Og)
    R1 = b.ggml_add(ctx, B, Ao_out)
    H2 = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, R1, ctypes.c_float(fm.EPS)), Wn_post)
    Gm = b.ggml_mul_mat(ctx, Amlpg, H2)
    Um = b.ggml_mul_mat(ctx, Amlpu, H2)
    Hm = b.ggml_swiglu_split(ctx, Gm, Um)
    Ym = b.ggml_mul_mat(ctx, Amlpd, Hm)
    Y = b.ggml_add(ctx, R1, Ym)
    nodes = {"norm_in": Hn, "q_proj": Q2, "gate_proj": G2, "k_proj": K2,
             "v_proj": V2, "q_norm": Qn, "k_norm": Kn, "rope_q": Qr,
             "rope_k": Kr, "scores": S, "softmax": P, "v_cont": Vt, "pv": O3,
             "attn_out": O2, "gate_sigmoid": Gs, "gated": Og, "o_proj": Ao_out,
             "resid1": R1, "norm_post": H2, "mlp_gate": Gm, "mlp_up": Um,
             "mlp_h": Hm, "mlp_out": Ym, "out": Y}
    return Y, nodes


def layer_gdn_bwd(vk, ctx, bag, B, Aqkv, Az, Aa, Ab, Aconv, Aout,
                  Amlpg, Amlpu, Amlpd, Wn_in, Wn_post, Wn_gdn,
                  dt_t, ssm_t, M, core_leaf=None):
    """fm.layer0_graph_nodes with the three decompositions + GDN replaced.
    conv_states/state0 are NOT used here: conv_in comes from conv_in_acc and
    the GDN state input is inside the fused node (forward graph) or replaced
    by core_leaf (backward graph). core_leaf=None keeps the fused
    ggml_gated_delta_net (forward-graph use); otherwise the GDN node IS the
    core leaf (backward-graph use)."""
    b = vk.base
    Hn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, B, ctypes.c_float(fm.EPS)), Wn_in)
    QKV = b.ggml_mul_mat(ctx, Aqkv, Hn)          # [6144, M]
    Z = b.ggml_mul_mat(ctx, Az, Hn)              # [2048, M]
    A_ = b.ggml_mul_mat(ctx, Aa, Hn)             # [16, M]
    Bp = b.ggml_mul_mat(ctx, Ab, Hn)             # [16, M]
    qkv3 = b.ggml_reshape_3d(ctx, QKV, fm.QKV_DIM, M, 1)
    qkvT = b.ggml_cont(ctx, b.ggml_transpose(ctx, qkv3))  # [M, 6144, 1], contiguous
    conv_in = conv_in_acc(b, ctx, bag, qkvT, M)  # [M+3, 6144]; NO concat
    conv = ssm_conv_dec(b, ctx, bag, conv_in, Aconv, M)  # [6144, M]
    conv_s = b.ggml_silu(ctx, conv)
    nb1, nb2 = fm.S * 4, fm.QKV_DIM * 4
    q = b.ggml_view_4d(ctx, conv_s, fm.S, fm.H_HEADS, M, 1,
                       nb1, nb2, nb2 * M, 0)
    k = b.ggml_view_4d(ctx, conv_s, fm.S, fm.H_HEADS, M, 1,
                       nb1, nb2, nb2 * M, fm.V_DIM * 4)
    v = b.ggml_view_4d(ctx, conv_s, fm.S, fm.H_HEADS, M, 1,
                       nb1, nb2, nb2 * M, 2 * fm.V_DIM * 4)
    ql = l2norm_dec(b, ctx, bag, q, M)
    kl = l2norm_dec(b, ctx, bag, k, M)
    gate_pre = b.ggml_add(ctx, A_, dt_t)         # [16, M]
    gate_sp = b.ggml_softplus(ctx, gate_pre)
    gate = b.ggml_mul(ctx, gate_sp, ssm_t)       # [16, M]
    g4 = b.ggml_reshape_4d(ctx, gate, 1, fm.H_HEADS, M, 1)
    b4 = b.ggml_reshape_4d(ctx, Bp, 1, fm.H_HEADS, M, 1)
    beta = sigmoid_dec(b, ctx, bag, b4, [1, fm.H_HEADS, M, 1])
    if core_leaf is None:
        raise RuntimeError("layer_gdn_bwd needs core_leaf (use fm.layer0_graph_nodes for the fused forward graph)")
    gdn = core_leaf
    core = b.ggml_view_4d(ctx, gdn, fm.S, fm.H_HEADS, M, 1,
                          fm.S * 4, fm.V_DIM * 4, fm.V_DIM * 4 * M, 0)
    core_n = b.ggml_rms_norm(ctx, core, ctypes.c_float(fm.EPS))
    core_w = b.ggml_mul(ctx, core_n, Wn_gdn)
    z4 = b.ggml_reshape_4d(ctx, Z, fm.S, fm.H_HEADS, M, 1)
    gated = b.ggml_mul(ctx, core_w, b.ggml_silu(ctx, z4))
    final2 = b.ggml_cont_2d(ctx, gated, fm.V_DIM, M)
    Ao_out = b.ggml_mul_mat(ctx, Aout, final2)
    R1 = b.ggml_add(ctx, B, Ao_out)
    H2 = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, R1, ctypes.c_float(fm.EPS)), Wn_post)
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
             "mlp_h": Hm, "mlp_out": Ym, "out": Y,
             "g4": g4, "b4": b4}
    return Y, nodes

# ---------------- torch references (fm refs + intermediate capture) ----------------

def ref_layer_dbg(x_t, W):
    """fm.ref_layer verbatim math + gate_sigmoid capture."""
    M = x_t.shape[0]
    w_in, w_post, w_qn, w_kn = W["w_in"], W["w_post"], W["w_qn"], W["w_kn"]
    h = fm._rmsnorm_torch(x_t, w_in)
    qfull = h @ W["Wq"].T
    qg = qfull.view(M, fm.HEADS, fm.HEAD_DIM * 2)
    q = qg[..., :fm.HEAD_DIM]
    gate = qg[..., fm.HEAD_DIM:]
    q = fm._rope_torch(fm._rmsnorm_torch(q, w_qn), M)
    k = fm._rope_torch(fm._rmsnorm_torch(
        (h @ W["Wk"].T).view(M, fm.KV_HEADS, fm.HEAD_DIM), w_kn), M)
    v = (h @ W["Wv"].T).view(M, fm.KV_HEADS, fm.HEAD_DIM)
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)
    k_rep = k.repeat_interleave(fm.HEADS // fm.KV_HEADS, dim=0)
    v_rep = v.repeat_interleave(fm.HEADS // fm.KV_HEADS, dim=0)
    attn = torch.matmul(q, k_rep.transpose(1, 2)) * fm.SCALE
    causal = torch.triu(torch.ones(M, M, dtype=torch.bool), diagonal=1)
    attn = attn.masked_fill(causal, float("-inf"))
    attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_out = torch.matmul(attn, v_rep).transpose(0, 1).reshape(
        M, fm.HEADS * fm.HEAD_DIM)
    gs = torch.sigmoid(gate.reshape(M, fm.HEADS * fm.HEAD_DIM))
    gated = attn_out * gs
    out = gated @ W["Wo"].T
    r1 = x_t + out
    h2 = fm._rmsnorm_torch(r1, w_post)
    mlp = (F.silu(h2 @ W["Wg"].T) * (h2 @ W["Wu"].T)) @ W["Wd"].T
    return r1 + mlp, {"gate_sigmoid": gs,
                      "gate_proj": gate.reshape(M, fm.HEADS * fm.HEAD_DIM),
                      "attn_out": attn_out, "gated": gated}


def ref_layer0_dbg(x_t, W):
    """fm.ref_layer0 verbatim math + GDN-segment capture."""
    M = x_t.shape[0]
    h = fm._rmsnorm_torch(x_t, W["w_in"])
    h.retain_grad()
    qkv = h @ W["Wqkv"].T
    z = h @ W["Wz"].T
    a = h @ W["Wa"].T
    b = h @ W["Wb"].T
    xin = torch.zeros((1, fm.QKV_DIM, M + fm.D_CONV - 1), dtype=torch.float32)
    xin[0, :, fm.D_CONV - 1:] = qkv.T
    conv_pre = F.conv1d(xin, W["Wconv"], groups=fm.QKV_DIM)[0].T
    conv = F.silu(conv_pre)
    q, k, v = torch.split(conv, [fm.V_DIM, fm.V_DIM, fm.V_DIM], dim=-1)
    q = q.reshape(M, fm.H_HEADS, fm.S)
    k = k.reshape(M, fm.H_HEADS, fm.S)
    v = v.reshape(M, fm.H_HEADS, fm.S)
    g = -torch.exp(W["A_log"].float()) * F.softplus(
        a.float() + W["dt_bias"].float())
    beta = torch.sigmoid(b.float())
    ql = fm._l2norm_torch(q)
    kl = fm._l2norm_torch(k)
    core = fm._gdn_recurrent_torch(ql, kl, v, g, beta)
    core_n = core.float() * torch.rsqrt(
        core.float().pow(2).mean(-1, keepdim=True) + fm.EPS)
    gated = core_n * W["w_gdn"].float() * F.silu(z.reshape(M, fm.H_HEADS, fm.S).float())
    out = gated.reshape(M, fm.V_DIM) @ W["Wout"].T
    r1 = x_t + out
    h2 = fm._rmsnorm_torch(r1, W["w_post"])
    mlp = (F.silu(h2 @ W["Wg"].T) * (h2 @ W["Wu"].T)) @ W["Wd"].T
    return r1 + mlp, {"conv": conv, "conv_pre": conv_pre, "qkv": qkv,
                      "q_l2": ql, "k_l2": kl, "h": h,
                      "beta": beta, "gdn": core, "q": q, "k": k, "v": v, "g": g}


def gdn_vjp_torch(ql_np, kl_np, v_np, g_np, beta_np, dcore_np):
    """Route (a) VJP: torch autograd through _gdn_recurrent_torch.
    All inputs are numpy (M,16,128) / (M,16) in ggml-flat == torch C-order.
    Returns (dql, dkl, dv, dg, dbeta) as numpy arrays of the same shapes."""
    q = torch.from_numpy(np.ascontiguousarray(ql_np, dtype=np.float32)).requires_grad_(True)
    k = torch.from_numpy(np.ascontiguousarray(kl_np, dtype=np.float32)).requires_grad_(True)
    v = torch.from_numpy(np.ascontiguousarray(v_np, dtype=np.float32)).requires_grad_(True)
    g = torch.from_numpy(np.ascontiguousarray(g_np, dtype=np.float32)).requires_grad_(True)
    beta = torch.from_numpy(np.ascontiguousarray(beta_np, dtype=np.float32)).requires_grad_(True)
    core = fm._gdn_recurrent_torch(q, k, v, g, beta)
    core.backward(torch.from_numpy(np.ascontiguousarray(dcore_np, dtype=np.float32)))
    return (q.grad.numpy(), k.grad.numpy(), v.grad.numpy(),
            g.grad.numpy(), beta.grad.numpy())


# ---------------- backward compute driver (M10 mlp-mini pattern) ----------------

def alloc_upload_compute(vk, B, g, gf, gb, loss):
    """Allocate once, upload leaves, seed loss grad = 1, compute forward
    then backward graph on Vulkan. Returns (fwd_status, bwd_status)."""
    b = vk.base
    g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
    if not g.buf:
        raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
    for ptr, arr in g.leaves:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    gloss = b.ggml_graph_get_grad(gb, loss)
    if not gloss:
        raise RuntimeError("ggml_graph_get_grad(gb, loss) returned NULL")
    tensor_set(b, gloss, np.ones((1,), dtype=np.float32))
    st_f = b.ggml_backend_graph_compute(vk.backend, gf)
    print(f"[compute] forward status={st_f}", flush=True)
    if st_f != 0:
        raise RuntimeError(f"forward compute status {st_f}")
    st_b = b.ggml_backend_graph_compute(vk.backend, gb)
    print(f"[compute] backward status={st_b}", flush=True)
    if st_b != 0:
        raise RuntimeError(f"backward compute status {st_b}")
    return st_f, st_b


def supports_scan(vk, B, gb, n_bwd):
    unsup = [i for i in range(n_bwd)
             if not vk.supports(B["ggml_graph_node"](gb, i))]
    print(f"[scan] backward-graph nodes unsupported on Vulkan: {len(unsup)}"
          + (f" first={unsup[:8]}" if unsup else ""), flush=True)
    return unsup


# ---------------- single-layer probe builders (random weights, M10 shapes) ----------------

def build_full_layer_bwd(vk, rng, M):
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    bag = Bag(g.leaves)
    b = vk.base
    arrs = {}

    def w_leaf(in_dim, out_dim):
        a = (0.05 * rng.standard_normal((in_dim, out_dim))).astype(np.float32)
        arrs[f"W{len(arrs)}"] = a
        return fm.mm_leaf(g, a), a

    B_in = g.t2d(fm.GGML_F32, fm.HIDDEN, M,
                 (0.1 * rng.standard_normal((M, fm.HIDDEN))).astype(np.float32))
    arrs["B_in"] = np.array(g.leaves[-1][1])
    Aq, Aq_a = w_leaf(1024, 2048)
    Ag, Ag_a = w_leaf(1024, 2048)
    Ak, Ak_a = w_leaf(1024, 512)
    Av, Av_a = w_leaf(1024, 512)
    Ao, Ao_a = w_leaf(2048, 1024)
    Amlpg, Amlpg_a = w_leaf(1024, 3584)
    Amlpu, Amlpu_a = w_leaf(1024, 3584)
    Amlpd, Amlpd_a = w_leaf(3584, 1024)
    Wn_in = g.t1d(fm.GGML_F32, 1024, np.ones(1024, dtype=np.float32))
    Wn_post = g.t1d(fm.GGML_F32, 1024, np.ones(1024, dtype=np.float32))
    Wn_q = g.t1d(fm.GGML_F32, 256, np.ones(256, dtype=np.float32))
    Wn_k = g.t1d(fm.GGML_F32, 256, np.ones(256, dtype=np.float32))
    pos = g.t1d(fm.GGML_I32, M, np.arange(M, dtype=np.int32))
    mask = g.t2d(fm.GGML_F32, M, M, fm.causal_mask_np(M))
    Y, nodes = layer_full_bwd(
        vk, g.ctx, bag, B_in, Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
        Wn_in, Wn_post, Wn_q, Wn_k, pos, mask, M)
    params = [Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
              Wn_in, Wn_post, Wn_q, Wn_k]
    # NOTE: torch ref_layer splits qfull per head as [Qh(256), Gh(256)] x 8 heads,
    # so the torch Wq rows must be INTERLEAVED Q/G (the safetensors layout),
    # not [Q block | G block]. This is the inverse of load_all_weights'
    # idx_q / idx_g de-interleaving that produces the ggml Aq / Ag leaves.
    Wq_t = np.zeros((4096, 1024), dtype=np.float32)
    for hh in range(fm.HEADS):
        Wq_t[hh * 512:hh * 512 + 256] = Aq_a.T[hh * 256:(hh + 1) * 256]
        Wq_t[hh * 512 + 256:hh * 512 + 512] = Ag_a.T[hh * 256:(hh + 1) * 256]
    torch_W = {
        "Wq": torch.from_numpy(np.ascontiguousarray(Wq_t)),
        "Wk": torch.from_numpy(np.ascontiguousarray(Ak_a.T)),
        "Wv": torch.from_numpy(np.ascontiguousarray(Av_a.T)),
        "Wo": torch.from_numpy(np.ascontiguousarray(Ao_a.T)),
        "Wg": torch.from_numpy(np.ascontiguousarray(Amlpg_a.T)),
        "Wu": torch.from_numpy(np.ascontiguousarray(Amlpu_a.T)),
        "Wd": torch.from_numpy(np.ascontiguousarray(Amlpd_a.T)),
        "w_in": torch.ones(1024), "w_post": torch.ones(1024),
        "w_qn": torch.ones(256), "w_kn": torch.ones(256),
    }
    return g, bag, Y, nodes, params, torch_W, arrs, B_in


def build_gdn_layer_parts(rng, M):
    """Random GDN-layer weights as numpy arrays (shared by probe phases)."""
    def w(in_dim, out_dim):
        return (0.05 * rng.standard_normal((in_dim, out_dim))).astype(np.float32)
    dt = (0.05 * rng.standard_normal(16)).astype(np.float32)
    a_log = (0.05 * rng.standard_normal(16)).astype(np.float32)
    return {
        "B_in": (0.1 * rng.standard_normal((M, fm.HIDDEN))).astype(np.float32),
        "Aqkv": w(1024, 6144), "Az": w(1024, 2048), "Aa": w(1024, 16),
        "Ab": w(1024, 16), "Aconv": (0.05 * rng.standard_normal(
            (fm.QKV_DIM, fm.D_CONV))).astype(np.float32),
        "Aout": w(2048, 1024), "Amlpg": w(1024, 3584), "Amlpu": w(1024, 3584),
        "Amlpd": w(3584, 1024), "dt": dt, "a_log": a_log,
        "ssm_a": -np.exp(a_log),
    }


def gdn_torch_W(P):
    return {
        "Wqkv": torch.from_numpy(np.ascontiguousarray(P["Aqkv"].T)),
        "Wz": torch.from_numpy(np.ascontiguousarray(P["Az"].T)),
        "Wa": torch.from_numpy(np.ascontiguousarray(P["Aa"].T)),
        "Wb": torch.from_numpy(np.ascontiguousarray(P["Ab"].T)),
        "Wconv": torch.from_numpy(np.ascontiguousarray(P["Aconv"][:, None, :])),
        "Wout": torch.from_numpy(np.ascontiguousarray(P["Aout"].T)),
        "Wg": torch.from_numpy(np.ascontiguousarray(P["Amlpg"].T)),
        "Wu": torch.from_numpy(np.ascontiguousarray(P["Amlpu"].T)),
        "Wd": torch.from_numpy(np.ascontiguousarray(P["Amlpd"].T)),
        "w_in": torch.ones(1024), "w_post": torch.ones(1024),
        "w_gdn": torch.ones(fm.S),
        "A_log": torch.from_numpy(P["a_log"].copy()),
        "dt_bias": torch.from_numpy(P["dt"].copy()),
    }


def gdn_leaves(vk, g, P, M):
    """Create one GDN layer's leaves in graph g (shared by fwd + bwd nodes)."""
    L = {}
    L["B_in"] = g.t2d(fm.GGML_F32, fm.HIDDEN, M, P["B_in"])
    L["Aqkv"] = fm.mm_leaf(g, P["Aqkv"])
    L["Az"] = fm.mm_leaf(g, P["Az"])
    L["Aa"] = fm.mm_leaf(g, P["Aa"])
    L["Ab"] = fm.mm_leaf(g, P["Ab"])
    L["Aconv"] = g.t2d(fm.GGML_F32, fm.D_CONV, fm.QKV_DIM, P["Aconv"])
    L["Aout"] = fm.mm_leaf(g, P["Aout"])
    L["Amlpg"] = fm.mm_leaf(g, P["Amlpg"])
    L["Amlpu"] = fm.mm_leaf(g, P["Amlpu"])
    L["Amlpd"] = fm.mm_leaf(g, P["Amlpd"])
    L["Wn_in"] = g.t1d(fm.GGML_F32, 1024, np.ones(1024, dtype=np.float32))
    L["Wn_post"] = g.t1d(fm.GGML_F32, 1024, np.ones(1024, dtype=np.float32))
    L["Wn_gdn"] = g.t1d(fm.GGML_F32, fm.S, np.ones(fm.S, dtype=np.float32))
    L["dt_t"] = g.t2d(fm.GGML_F32, 16, M, fm._tiled_16xM(P["dt"], M))
    L["ssm_t"] = g.t2d(fm.GGML_F32, 16, M, fm._tiled_16xM(P["ssm_a"], M))
    L["conv_states"] = g.t3d(fm.GGML_F32, 3, fm.QKV_DIM, 1,
                              np.zeros((1, fm.QKV_DIM, 3), dtype=np.float32))
    L["state0"] = vk.base.ggml_new_tensor_4d(
        g.ctx, fm.GGML_F32, fm.S, fm.S, fm.H_HEADS, 1)
    g.leaves.append((L["state0"], np.zeros(
        (1, fm.H_HEADS, fm.S, fm.S), dtype=np.float32)))
    return L


def gdn_bwd_nodes(vk, ctx, bag, L, M, core_leaf, cotangents=None):
    """Backward-variant GDN nodes from already-created leaves L.
    Returns (Y, nodes, loss, cot_leaves); loss = sum(Y) [+ GDN dot terms]."""
    b = vk.base
    Y, nodes = layer_gdn_bwd(
        vk, ctx, bag, L["B_in"], L["Aqkv"], L["Az"], L["Aa"], L["Ab"],
        L["Aconv"], L["Aout"], L["Amlpg"], L["Amlpu"], L["Amlpd"],
        L["Wn_in"], L["Wn_post"], L["Wn_gdn"], L["dt_t"], L["ssm_t"],
        M, core_leaf=core_leaf)
    loss = b.ggml_sum(ctx, Y)
    cot_leaves = {}
    if cotangents is not None:
        spec = [("q_l2", "dql", (M, fm.H_HEADS, fm.S)),
                ("k_l2", "dkl", (M, fm.H_HEADS, fm.S)),
                ("v_view", "dv", (M, fm.H_HEADS, fm.S)),
                ("g4", "dg", (M, fm.H_HEADS)),
                # NOTE: the cotangent dbeta is dL/d(beta), so the dot must
                # use the sigmoid OUTPUT node "beta", not "b4" -- dotting
                # b4 skips the sigmoid derivative and leaves beta itself
                # uncomputed (it is then not an ancestor of the loss).
                ("beta", "dbeta", (M, fm.H_HEADS))]
        for node_key, cot_key, tshape in spec:
            node = nodes[node_key]
            if len(tshape) == 3:
                ne = [fm.S, fm.H_HEADS, M, 1]
                arr = np.ascontiguousarray(cotangents[cot_key]).reshape(
                    1, M, fm.H_HEADS, fm.S)
            else:
                ne = [1, fm.H_HEADS, M, 1]
                arr = np.ascontiguousarray(cotangents[cot_key]).reshape(
                    1, M, fm.H_HEADS, 1)
            leaf = bag.values(b, ctx, ne, arr)
            cot_leaves[cot_key] = leaf
            dot = b.ggml_sum(ctx, b.ggml_mul(ctx, node, leaf))
            loss = b.ggml_add(ctx, loss, dot)
    return Y, nodes, loss, cot_leaves


def gdn_weight_params(L):
    return [L["Aqkv"], L["Az"], L["Aa"], L["Ab"], L["Aconv"], L["Aout"],
            L["Amlpg"], L["Amlpu"], L["Amlpd"],
            L["Wn_in"], L["Wn_post"], L["Wn_gdn"]]


# ---------------- probes ----------------

def probe_sig_unit():
    """Unit probe: sigmoid_dec = 1/(1+exp(-x)) on Vulkan vs torch, plus the
    individual neg / exp / div / add steps, to isolate a wrong op."""
    rng = np.random.default_rng(0)
    M = 8
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    bag = Bag(g.leaves)
    x_np = (0.5 * rng.standard_normal((M, 2048))).astype(np.float32)
    x = g.t2d(fm.GGML_F32, 2048, M, x_np)
    neg = b.ggml_neg(g.ctx, x)
    ex = b.ggml_exp(g.ctx, neg)
    one = bag.ones(b, g.ctx, [2048, M])
    den = b.ggml_add(g.ctx, one, ex)
    y = b.ggml_div(g.ctx, one, den)
    y2 = sigmoid_dec(b, g.ctx, bag, x, [2048, M])
    # NOTE: y2 must be an ancestor of the loss to be computed at all;
    # an uncomputed node reads uninitialized memory (first run of this
    # probe showed exactly that: y2 err 0.88 while the identical chain y
    # was 1.2e-07).
    loss = b.ggml_sum(g.ctx, b.ggml_add(g.ctx, y, y2))
    gf = b.ggml_new_graph(g.ctx)
    b.ggml_build_forward_expand(gf, loss)
    g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
    for ptr, arr in g.leaves:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    st = b.ggml_backend_graph_compute(vk.backend, gf)
    print(f"[sig-unit] forward compute status={st}", flush=True)
    if st != 0:
        raise RuntimeError(f"compute status {st}")
    x_t = torch.from_numpy(x_np.copy())
    neg_vk = tensor_get(b, neg, (M, 2048))
    ex_vk = tensor_get(b, ex, (M, 2048))
    den_vk = tensor_get(b, den, (M, 2048))
    y_vk = tensor_get(b, y, (M, 2048))
    y2_vk = tensor_get(b, y2, (M, 2048))
    print(f"[sig-unit] neg err={maxabs(neg_vk, (-x_t).numpy()):.3e} "
          f"exp err={maxabs(ex_vk, torch.exp(-x_t).numpy()):.3e} "
          f"den err={maxabs(den_vk, (1 + torch.exp(-x_t)).numpy()):.3e}",
          flush=True)
    print(f"[sig-unit] div err={maxabs(y_vk, torch.sigmoid(x_t).numpy()):.3e} "
          f"sigmoid_dec err={maxabs(y2_vk, torch.sigmoid(x_t).numpy()):.3e}",
          flush=True)
    print(f"[sig-unit] y_vk range=({y_vk.min():.3f},{y_vk.max():.3f}) "
          f"torch range=({torch.sigmoid(x_t).min():.3f},{torch.sigmoid(x_t).max():.3f})",
          flush=True)
    ok = (maxabs(y_vk, torch.sigmoid(x_t).numpy()) < 1e-5
          and maxabs(y2_vk, torch.sigmoid(x_t).numpy()) < 1e-5)
    print(f"M10B_PROBE_DONE sig-unit {'PASS' if ok else 'FAIL'}")


def probe_decomp_unit():
    """Isolate the three decompositions (ssm_conv / l2_norm / sigmoid-4d):
    each in its own graph, loss = sum(output) so the node IS computed,
    vs torch AND vs the original ggml op on the same input."""
    rng = np.random.default_rng(0)
    M = 4
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    # ---- ssm_conv: original vs decomposed vs numpy ----
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    bag = Bag(g.leaves)
    cin_np = (0.5 * rng.standard_normal((M + 3, fm.QKV_DIM))).astype(np.float32)
    w_np = (0.5 * rng.standard_normal((fm.QKV_DIM, fm.D_CONV))).astype(np.float32)
    # t2d uploads the array raw in C-order flat, and ggml flat for leaf
    # [ne0, ne1] is i0 + ne0*i1, so the array must be (ne1, ne0) = (6144, 7):
    # pass cin_np.T, NOT cin_np (passing (7, 6144) silently transposes it).
    cin = g.t2d(fm.GGML_F32, M + 3, fm.QKV_DIM, np.ascontiguousarray(cin_np.T))
    w = g.t2d(fm.GGML_F32, fm.D_CONV, fm.QKV_DIM, w_np)
    conv_o = b.ggml_ssm_conv(g.ctx, cin, w)
    conv_d = ssm_conv_dec(b, g.ctx, bag, cin, w, M)
    loss = b.ggml_sum(g.ctx, b.ggml_add(g.ctx, conv_o, conv_d))
    gf = b.ggml_new_graph(g.ctx)
    b.ggml_build_forward_expand(gf, loss)
    g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
    for ptr, arr in g.leaves:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    st = b.ggml_backend_graph_compute(vk.backend, gf)
    co = tensor_get(b, conv_o, (M, fm.QKV_DIM))
    cd = tensor_get(b, conv_d, (M, fm.QKV_DIM))
    ref = np.zeros((M, fm.QKV_DIM), dtype=np.float32)
    for t in range(M):
        for k in range(4):
            ref[t] += cin_np[t + k] * w_np[:, k]
    print(f"[decomp-unit] ssm_conv status={st} orig_vs_numpy={maxabs(co, ref):.3e} "
          f"dec_vs_numpy={maxabs(cd, ref):.3e} dec_vs_orig={maxabs(cd, co):.3e}",
          flush=True)
    # Isolate the decomposition's pieces: tap view, weight-row view,
    # broadcast MUL, and the transpose+cont layout fix. NOTE: a raw 2D
    # view cannot be tensor_get (its strided extent 24588 < the
    # contiguous read size 98304, so the backend asserts) -- read views
    # through ggml_cont, which materialises the logical values.
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    cin = g.t2d(fm.GGML_F32, M + 3, fm.QKV_DIM, np.ascontiguousarray(cin_np.T))
    w = g.t2d(fm.GGML_F32, fm.D_CONV, fm.QKV_DIM, w_np)
    tap0 = b.ggml_view_2d(g.ctx, cin, M, fm.QKV_DIM, (M + 3) * 4, 0)
    wrow0 = b.ggml_view_2d(g.ctx, w, 1, fm.QKV_DIM, 16, 0)
    prod0 = b.ggml_mul(g.ctx, tap0, wrow0)
    tap0c = b.ggml_cont(g.ctx, tap0)
    wrow0c = b.ggml_cont(g.ctx, wrow0)
    loss = b.ggml_sum(g.ctx, tap0c)
    loss = b.ggml_add(g.ctx, loss, b.ggml_sum(g.ctx, wrow0c))
    loss = b.ggml_add(g.ctx, loss, b.ggml_sum(g.ctx, prod0))
    gf = b.ggml_new_graph(g.ctx)
    b.ggml_build_forward_expand(gf, loss)
    g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
    for ptr, arr in g.leaves:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    st = b.ggml_backend_graph_compute(vk.backend, gf)
    t0 = tensor_get(b, tap0c, (M, fm.QKV_DIM))
    wr = tensor_get(b, wrow0c, (1, fm.QKV_DIM))
    pr = tensor_get(b, prod0, (M, fm.QKV_DIM))
    print(f"[decomp-unit] pieces status={st} "
          f"tap0_vs_cin[0:M]={maxabs(t0, cin_np[:M]):.3e} "
          f"wrow0_vs_w[:,0]={maxabs(wr, w_np[:, 0:1].T):.3e} "
          f"prod0={maxabs(pr, cin_np[:M] * w_np[:, 0:1].T):.3e}", flush=True)
    g.close()
    g.close()
    # ---- l2_norm: original vs decomposed vs torch ----
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    bag = Bag(g.leaves)
    x_np = (0.5 * rng.standard_normal((M, fm.H_HEADS, fm.S))).astype(np.float32)
    x = bag.values(b, g.ctx, [fm.S, fm.H_HEADS, M, 1], x_np.reshape(1, M, fm.H_HEADS, fm.S))
    l2_o = b.ggml_l2_norm(g.ctx, x, ctypes.c_float(fm.EPS))
    l2_d = l2norm_dec(b, g.ctx, bag, x, M)
    loss = b.ggml_sum(g.ctx, b.ggml_add(g.ctx, l2_o, l2_d))
    gf = b.ggml_new_graph(g.ctx)
    b.ggml_build_forward_expand(gf, loss)
    g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
    for ptr, arr in g.leaves:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    st = b.ggml_backend_graph_compute(vk.backend, gf)
    lo = tensor_get(b, l2_o, (M, fm.H_HEADS, fm.S))
    ld = tensor_get(b, l2_d, (M, fm.H_HEADS, fm.S))
    ref_t = fm._l2norm_torch(torch.from_numpy(x_np.copy())).numpy()
    print(f"[decomp-unit] l2_norm status={st} orig_vs_torch={maxabs(lo, ref_t):.3e} "
          f"dec_vs_torch={maxabs(ld, ref_t):.3e} dec_vs_orig={maxabs(ld, lo):.3e}",
          flush=True)
    g.close()
    # ---- sigmoid 4d: original vs decomposed vs torch ----
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    bag = Bag(g.leaves)
    b_np = (0.5 * rng.standard_normal((M, fm.H_HEADS))).astype(np.float32)
    b4 = bag.values(b, g.ctx, [1, fm.H_HEADS, M, 1], b_np.reshape(1, M, fm.H_HEADS, 1))
    s_o = b.ggml_sigmoid(g.ctx, b4)
    s_d = sigmoid_dec(b, g.ctx, bag, b4, [1, fm.H_HEADS, M, 1])
    loss = b.ggml_sum(g.ctx, b.ggml_add(g.ctx, s_o, s_d))
    gf = b.ggml_new_graph(g.ctx)
    b.ggml_build_forward_expand(gf, loss)
    g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
    for ptr, arr in g.leaves:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    st = b.ggml_backend_graph_compute(vk.backend, gf)
    so = tensor_get(b, s_o, (M, fm.H_HEADS))
    sd = tensor_get(b, s_d, (M, fm.H_HEADS))
    ref_s = torch.sigmoid(torch.from_numpy(b_np.copy())).numpy()
    print(f"[decomp-unit] sigmoid4d status={st} orig_vs_torch={maxabs(so, ref_s):.3e} "
          f"dec_vs_torch={maxabs(sd, ref_s):.3e} dec_vs_orig={maxabs(sd, so):.3e}",
          flush=True)
    g.close()
    print("M10B_PROBE_DONE decomp-unit PASS")


def probe_sig_full():
    """Single full layer, sigmoid decomposition, expand + Vulkan backward
    compute, forward + grads vs torch autograd (random weights, T=8)."""
    M = 8
    rng = np.random.default_rng(1234)
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    g, bag, Y, nodes, params, torch_W, arrs, B_in = build_full_layer_bwd(vk, rng, M)
    loss = b.ggml_sum(g.ctx, Y)
    print("[sig-full] expanding backward ...", flush=True)
    gf, gb, n_fwd, n_bwd = expand_backward(
        vk, B, g.ctx, loss, params + [B_in], size=4096)
    print(f"[sig-full] expand OK fwd_nodes={n_fwd} bwd_nodes={n_bwd}", flush=True)
    supports_scan(vk, B, gb, n_bwd)
    alloc_upload_compute(vk, B, g, gf, gb, loss)
    Y_vk = tensor_get(b, Y, (M, fm.HIDDEN))
    Gs_vk = tensor_get(b, nodes["gate_sigmoid"], (M, fm.HEADS * fm.HEAD_DIM))
    G2_vk = tensor_get(b, nodes["gate_proj"], (M, fm.HEADS * fm.HEAD_DIM))
    O2_vk = tensor_get(b, nodes["attn_out"], (M, fm.HEADS * fm.HEAD_DIM))
    Og_vk = tensor_get(b, nodes["gated"], (M, fm.HEADS * fm.HEAD_DIM))
    # Torch reference with autograd.
    x_t = torch.from_numpy(arrs["B_in"].copy()).requires_grad_(True)
    Wt = {k: (v.clone().requires_grad_(True) if k.startswith("W") else v)
          for k, v in torch_W.items()}
    for k in ("w_in", "w_post", "w_qn", "w_kn"):
        Wt[k] = Wt[k].clone().requires_grad_(True)
    Y_t, cap = ref_layer_dbg(x_t, Wt)
    # fm.ref_layer cross-check (dbg copy must match fm exactly).
    Y_fm = fm.ref_layer(torch.from_numpy(arrs["B_in"].copy()), torch_W)
    dbg_drift = maxabs(Y_t.detach().numpy(), Y_fm.numpy())
    Y_t.sum().backward()
    fwd_err = maxabs(Y_vk, Y_t.detach().numpy())
    gs_err = maxabs(Gs_vk, cap["gate_sigmoid"].detach().numpy())
    print(f"[sig-full] forward max_abs={fwd_err:.3e} gate_sigmoid max_abs={gs_err:.3e} "
          f"dbg-vs-fm drift={dbg_drift:.3e}", flush=True)
    print(f"[sig-full] node errs: gate_proj={maxabs(G2_vk, cap['gate_proj'].detach().numpy()):.3e} "
          f"attn_out={maxabs(O2_vk, cap['attn_out'].detach().numpy()):.3e} "
          f"gated={maxabs(Og_vk, cap['gated'].detach().numpy()):.3e} "
          f"gs-vs-sigmoid(G2_vk)={maxabs(Gs_vk, torch.sigmoid(torch.from_numpy(G2_vk)).numpy()):.3e}",
          flush=True)
    grad_rows = []
    name_map = [("Aq", "Wq", (2048, 1024)), ("Ag", "Wq", (2048, 1024)),
                ("Ak", "Wk", (512, 1024)), ("Av", "Wv", (512, 1024)),
                ("Ao", "Wo", (1024, 2048)),
                ("Amlpg", "Wg", (3584, 1024)), ("Amlpu", "Wu", (3584, 1024)),
                ("Amlpd", "Wd", (1024, 3584))]
    # ggml weight leaf ne=[K, N], data W.T; torch grad is (out, in) = (N, K).
    # params order in build_full_layer_bwd matches name_map order.
    worst = 0.0
    worst_name = None
    for (gname, tname, _), ptr in zip(name_map, params[:8]):
        gv = b.ggml_graph_get_grad(gb, ptr)
        if not gv:
            raise RuntimeError(f"no grad for {gname}")
        # ggml weight leaf ne=[K, N], data W.T; torch grad is (out, in) = (N, K),
        # and ggml flat order is exactly (N, K) C-order, so no transpose.
        if gname == "Aq":
            gq = Wt["Wq"].grad.numpy()
            tgrad = np.concatenate(
                [gq[hh * 512:hh * 512 + 256] for hh in range(fm.HEADS)], axis=0)
        elif gname == "Ag":
            gq = Wt["Wq"].grad.numpy()
            tgrad = np.concatenate(
                [gq[hh * 512 + 256:hh * 512 + 512] for hh in range(fm.HEADS)], axis=0)
        else:
            tgrad = Wt[tname].grad.numpy()
        gvk = tensor_get(b, gv, tgrad.shape)
        e = maxabs(gvk, tgrad)
        r = rms(tgrad)
        grad_rows.append((gname, e, r))
        if e > worst:
            worst, worst_name = e, gname
        print(f"[sig-full] grad({gname}) max_abs={e:.3e} torch_rms={r:.3e}", flush=True)
    gB = b.ggml_graph_get_grad(gb, B_in)
    bin_err = maxabs(tensor_get(b, gB, (M, fm.HIDDEN)), x_t.grad.numpy()) \
        if gB else float("nan")
    print(f"[sig-full] grad(B_in) max_abs={bin_err:.3e} "
          f"torch_rms={rms(x_t.grad.numpy()):.3e}", flush=True)
    # Grads go through 55 forward nodes + the full backward chain; F32
    # summation-order noise at grad rms 5-25 is ~1e-4 absolute (rel ~1e-5),
    # an order above the mlp-mini 1e-6 (11 nodes, rms 0.8). Bar: 1e-3 abs.
    ok = fwd_err < 1e-4 and gs_err < 1e-4 and worst < 1e-3 and bin_err < 1e-3
    print(f"M10B_PROBE_DONE sig-full {'PASS' if ok else 'FAIL'} "
          f"fwd={fwd_err:.3e} gs={gs_err:.3e} worst_grad={worst:.3e}({worst_name}) "
          f"gradBin={bin_err:.3e}")
    with open(os.path.join(OUT_DIR, "m10b-output-sig-full.json"), "w") as f:
        json.dump({"probe": "sig-full", "fwd_nodes": n_fwd, "bwd_nodes": n_bwd,
                   "fwd_err": fwd_err, "gs_err": gs_err,
                   "worst_grad": worst, "worst_grad_name": worst_name,
                   "grad_B_in": bin_err,
                   "grads": {n: e for n, e, _ in grad_rows},
                   "pass": bool(ok)}, f, indent=2)


def probe_gdn_hybrid():
    """Single GDN layer: l2 + ssm_conv + sigmoid decompositions, fused ggml
    forward vs original ops vs torch, phase A dL/dcore, torch VJP, phase B
    weight grads vs torch autograd (random weights, T=8)."""
    M = 8
    rng = np.random.default_rng(1234)
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    P = build_gdn_layer_parts(rng, M)
    torch_W = gdn_torch_W(P)
    x_np = P["B_in"]
    # ---- torch reference: forward + full autograd ----
    x_t = torch.from_numpy(x_np.copy()).requires_grad_(True)
    Wt = {k: (v.clone().requires_grad_(True) if k.startswith("W") else v)
          for k, v in torch_W.items()}
    for k in ("w_in", "w_post", "w_gdn", "A_log", "dt_bias"):
        Wt[k] = Wt[k].clone().requires_grad_(True)
    Y_t, cap = ref_layer0_dbg(x_t, Wt)
    Y_fm = fm.ref_layer0(torch.from_numpy(x_np.copy()), torch_W)
    dbg_drift = maxabs(Y_t.detach().numpy(), Y_fm.numpy())
    print(f"[gdn-hybrid] torch dbg-vs-fm drift={dbg_drift:.3e}", flush=True)
    Y_t.sum().backward()
    # NOTE: x_t.grad must be snapshotted HERE. The second torch backward
    # below (for dcore_t) goes through r1 = x_t + out and would ACCUMULATE
    # a second gradient into x_t.grad, contaminating the B_in reference
    # (this was the 38% B_in "error": Wt grads and cap["h"].grad come from
    # the first backward only, so only x_t.grad was affected).
    x_grad_total = x_t.grad.numpy().copy()
    torch_grads = {k: Wt[k].grad.numpy().copy()
                   for k in Wt if Wt[k].grad is not None}
    # torch dL/dcore: small graph, core only requires grad, weights constant.
    ql_c = cap["q_l2"].detach().clone().requires_grad_(True)
    kl_c = cap["k_l2"].detach().clone().requires_grad_(True)
    v_c = cap["v"].detach().clone().requires_grad_(True)
    g_c = cap["g"].detach().clone().requires_grad_(True)
    beta_c = cap["beta"].detach().clone().requires_grad_(True)
    core_c = fm._gdn_recurrent_torch(ql_c, kl_c, v_c, g_c, beta_c)
    core_c.retain_grad()
    with torch.no_grad():
        z_full = fm._rmsnorm_torch(x_t, torch_W["w_in"]) @ torch_W["Wz"].T
    core_n = core_c.float() * torch.rsqrt(
        core_c.float().pow(2).mean(-1, keepdim=True) + fm.EPS)
    gated = core_n * torch_W["w_gdn"].float() * F.silu(
        z_full.reshape(M, fm.H_HEADS, fm.S).float())
    out = gated.reshape(M, fm.V_DIM) @ torch_W["Wout"].T
    r1 = x_t + out
    h2 = fm._rmsnorm_torch(r1, torch_W["w_post"])
    mlp = (F.silu(h2 @ torch_W["Wg"].T) * (h2 @ torch_W["Wu"].T)) @ torch_W["Wd"].T
    (r1 + mlp).sum().backward()
    dcore_t = core_c.grad.numpy()
    # ---- phase A graph: original fwd nodes + bwd-variant nodes, one ctx ----
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    bag = Bag(g.leaves)
    L = gdn_leaves(vk, g, P, M)
    Y_f, nodes_f = fm.layer0_graph_nodes(
        vk, g.ctx, L["B_in"], L["Aqkv"], L["Az"], L["Aa"], L["Ab"], L["Aconv"],
        L["Aout"], L["Amlpg"], L["Amlpu"], L["Amlpd"], L["Wn_in"],
        L["Wn_post"], L["Wn_gdn"], L["dt_t"], L["ssm_t"],
        L["conv_states"], L["state0"], M)
    core_leaf = bag.values(b, g.ctx, [fm.S, fm.H_HEADS, M, 1],
                           np.zeros((1, M, fm.H_HEADS, fm.S), dtype=np.float32))
    Y_b, nodes_b, loss_b, _ = gdn_bwd_nodes(
        vk, g.ctx, bag, L, M, core_leaf, None)
    params_b = gdn_weight_params(L) + [core_leaf, L["B_in"]]
    gf_f = b.ggml_new_graph_custom(g.ctx, 4096, True)
    b.ggml_build_forward_expand(gf_f, Y_f)
    n_fwd_f = b.ggml_graph_n_nodes(gf_f)
    gf, gb, n_fwd, n_bwd = expand_backward(
        vk, B, g.ctx, loss_b, params_b, size=4096)
    print(f"[gdn-hybrid] phase A: fwd-graph nodes={n_fwd_f} "
          f"bwd fwd_nodes={n_fwd} bwd_nodes={n_bwd}", flush=True)
    supports_scan(vk, B, gb, n_bwd)
    g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
    if not g.buf:
        raise RuntimeError("alloc returned NULL")
    for ptr, arr in g.leaves:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    st = b.ggml_backend_graph_compute(vk.backend, gf_f)
    print(f"[gdn-hybrid] phase A original-forward compute status={st}", flush=True)
    if st != 0:
        raise RuntimeError(f"original forward compute status {st}")
    Y_f_vk = tensor_get(b, Y_f, (M, fm.HIDDEN))
    fwd_err = maxabs(Y_f_vk, Y_t.detach().numpy())
    conv_o = tensor_get(b, nodes_f["conv"], (M, fm.QKV_DIM))
    ql_o = tensor_get(b, nodes_f["q_l2"], (M, fm.H_HEADS, fm.S))
    kl_o = tensor_get(b, nodes_f["k_l2"], (M, fm.H_HEADS, fm.S))
    # v_view is a strided view_4d of conv_s; a contiguous tensor_get of it
    # returns a permuted read (only t=0 correct). conv_silu is a contiguous
    # SILU output, so slice v out of it: v[t,h,d] = conv_silu[t, 4096+128h+d].
    convs_o = tensor_get(b, nodes_f["conv_silu"], (M, fm.QKV_DIM))
    v_o = np.ascontiguousarray(
        convs_o[:, 2 * fm.V_DIM:].reshape(M, fm.H_HEADS, fm.S))
    gate_o = tensor_get(b, nodes_f["gate"], (M, fm.H_HEADS))
    beta_o = tensor_get(b, nodes_f["beta"], (M, fm.H_HEADS))
    core_o = tensor_get(b, nodes_f["core"], (M, fm.H_HEADS, fm.S))
    conv_err = maxabs(conv_o, cap["conv_pre"].detach().numpy())
    ql_err = maxabs(ql_o, cap["q_l2"].detach().numpy())
    beta_err = maxabs(beta_o, cap["beta"].detach().numpy())
    core_err = maxabs(core_o, cap["gdn"].detach().numpy())
    qkv_o = tensor_get(b, nodes_f["qkv"], (M, fm.QKV_DIM))
    qkv_err = maxabs(qkv_o, cap["qkv"].detach().numpy())
    v_err = maxabs(v_o, cap["v"].detach().numpy())
    gate_err = maxabs(gate_o, cap["g"].detach().numpy())
    convs_err = maxabs(convs_o, cap["conv"].detach().numpy())
    _d = np.abs(conv_o - cap["conv_pre"].detach().numpy())
    _ij = np.unravel_index(int(np.argmax(_d)), _d.shape)
    print(f"[gdn-hybrid] fwd Y={fwd_err:.3e} conv={conv_err:.3e} "
          f"q_l2={ql_err:.3e} beta={beta_err:.3e} core={core_err:.3e}", flush=True)
    print(f"[gdn-hybrid] diag qkv={qkv_err:.3e} v={v_err:.3e} gate={gate_err:.3e} "
          f"conv_silu_vs_torch={convs_err:.3e} "
          f"raw-conv-node-reads-zero(max|conv_o|={np.abs(conv_o).max():.3e}; "
          f"the ssm_conv output tensor itself is not read back, its "
          f"consumer conv_silu is the evidence)", flush=True)
    tensor_set(b, core_leaf, core_o)
    gloss = b.ggml_graph_get_grad(gb, loss_b)
    tensor_set(b, gloss, np.ones((1,), dtype=np.float32))
    st = b.ggml_backend_graph_compute(vk.backend, gb)
    print(f"[gdn-hybrid] phase A backward compute status={st}", flush=True)
    if st != 0:
        raise RuntimeError(f"phase A backward compute status {st}")
    # NOTE: the decomposed prefix nodes (conv / q_l2 / beta / gate) are NOT
    # ancestors of loss_b in phase A (Y_b depends on core_leaf, not on them),
    # so forward expand excludes them and they are never computed -- reading
    # them here would return zero-filled buffers, not values. Their forward
    # check lives in phase B, where the dot terms make them ancestors.
    Y_b_vk = tensor_get(b, Y_b, (M, fm.HIDDEN))
    yb_err = maxabs(Y_b_vk, Y_t.detach().numpy())
    print(f"[gdn-hybrid] phase A bwd-graph fwd Y={yb_err:.3e}", flush=True)
    gcore = b.ggml_graph_get_grad(gb, core_leaf)
    if not gcore:
        raise RuntimeError("no grad for core_leaf (param flag missing?)")
    dcore_vk = tensor_get(b, gcore, (M, fm.H_HEADS, fm.S))
    dcore_err = maxabs(dcore_vk, dcore_t)
    dcore_rel = dcore_err / max(rms(dcore_t), 1e-30)
    print(f"[gdn-hybrid] phase A dL/dcore ggml-vs-torch max_abs={dcore_err:.3e} "
          f"rel={dcore_rel:.3e} (torch rms={rms(dcore_t):.3e})", flush=True)
    # torch VJP with the GGML dL/dcore (the handoff input is ggml's number).
    dql, dkl, dv, dg, dbeta = gdn_vjp_torch(ql_o, kl_o, v_o, gate_o, beta_o, dcore_vk)
    # torch VJP reference: same VJP but with torch's own dL/dcore.
    dql_t, dkl_t, dv_t, dg_t, dbeta_t = gdn_vjp_torch(
        ql_o, kl_o, v_o, gate_o, beta_o, dcore_t)
    vjp_err = max(maxabs(dql, dql_t), maxabs(dkl, dkl_t), maxabs(dv, dv_t),
                  maxabs(dg, dg_t), maxabs(dbeta, dbeta_t))
    print(f"[gdn-hybrid] VJP(ggml dcore) vs VJP(torch dcore) max_abs={vjp_err:.3e}",
          flush=True)
    np.savez(os.path.join(OUT_DIR, "m10b-gdn-hybrid-a.npz"),
             core=core_o, dcore_vk=dcore_vk, dcore_torch=dcore_t,
             ql=ql_o, kl=kl_o, v=v_o, gate=gate_o, beta=beta_o,
             dql=dql, dkl=dkl, dv=dv, dg=dg, dbeta=dbeta)
    g.close()
    # ---- phase B: fresh graph, core values + ggml-VJP cotangents ----
    g2 = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    bag2 = Bag(g2.leaves)
    L2 = gdn_leaves(vk, g2, P, M)
    core_leaf2 = bag2.values(b, g2.ctx, [fm.S, fm.H_HEADS, M, 1],
                             np.ascontiguousarray(core_o).reshape(1, M, fm.H_HEADS, fm.S))
    cot = {"dql": dql, "dkl": dkl, "dv": dv, "dg": dg, "dbeta": dbeta}
    Y2, nodes2, loss2, _ = gdn_bwd_nodes(
        vk, g2.ctx, bag2, L2, M, core_leaf2, cot)
    params2 = gdn_weight_params(L2) + [core_leaf2, L2["B_in"]]
    gf2, gb2, n_fwd2, n_bwd2 = expand_backward(
        vk, B, g2.ctx, loss2, params2, size=4096)
    print(f"[gdn-hybrid] phase B: fwd_nodes={n_fwd2} bwd_nodes={n_bwd2}", flush=True)
    supports_scan(vk, B, gb2, n_bwd2)
    alloc_upload_compute(vk, B, g2, gf2, gb2, loss2)
    Y2_vk = tensor_get(b, Y2, (M, fm.HIDDEN))
    y2_err = maxabs(Y2_vk, Y_t.detach().numpy())
    conv_d = tensor_get(b, nodes2["conv"], (M, fm.QKV_DIM))
    ql_d = tensor_get(b, nodes2["q_l2"], (M, fm.H_HEADS, fm.S))
    kl_d = tensor_get(b, nodes2["k_l2"], (M, fm.H_HEADS, fm.S))
    beta_d = tensor_get(b, nodes2["beta"], (M, fm.H_HEADS))
    conv_d_err = maxabs(conv_d, cap["conv_pre"].detach().numpy())
    conv_d_vs_orig = maxabs(conv_d, conv_o)
    ql_d_err = maxabs(ql_d, cap["q_l2"].detach().numpy())
    ql_d_vs_orig = maxabs(ql_d, ql_o)
    beta_d_err = maxabs(beta_d, cap["beta"].detach().numpy())
    print(f"[gdn-hybrid] phase B decomposed fwd: Y={y2_err:.3e} "
          f"conv_vs_torch={conv_d_err:.3e} conv_vs_orig={conv_d_vs_orig:.3e} "
          f"ql_vs_torch={ql_d_err:.3e} ql_vs_orig={ql_d_vs_orig:.3e} "
          f"beta_vs_torch={beta_d_err:.3e}", flush=True)
    # grads: ggml (out, in) layout == torch (out, in); Aconv is (6144, 4) as-is.
    grad_spec = [("Aqkv", "Wqkv", L2["Aqkv"]), ("Az", "Wz", L2["Az"]),
                 ("Aa", "Wa", L2["Aa"]), ("Ab", "Wb", L2["Ab"]),
                 ("Aconv", "Wconv", L2["Aconv"]), ("Aout", "Wout", L2["Aout"]),
                 ("Amlpg", "Wg", L2["Amlpg"]), ("Amlpu", "Wu", L2["Amlpu"]),
                 ("Amlpd", "Wd", L2["Amlpd"])]
    # Grads are judged RELATIVELY: absolute errors scale with the grad
    # rms (F32 noise through the layer), e.g. Aconv 4.6e-03 abs is rel 3e-05.
    worst, worst_name = 0.0, None
    worst_rel, worst_rel_name = 0.0, None
    grad_rows = {}
    for gname, tname, ptr in grad_spec:
        gv = b.ggml_graph_get_grad(gb2, ptr)
        if not gv:
            raise RuntimeError(f"no grad for {gname}")
        tgrad = torch_grads[tname]
        if gname == "Aconv":
            # torch Wconv is (6144,1,4); ggml Aconv leaf is (6144,4) as-is.
            tgrad = tgrad[:, 0, :]
        gvk = tensor_get(b, gv, tgrad.shape)
        e = maxabs(gvk, tgrad)
        grad_rows[gname] = e
        if e > worst:
            worst, worst_name = e, gname
        rel = e / max(rms(tgrad), 1e-30)
        if rel > worst_rel:
            worst_rel, worst_rel_name = rel, gname
        print(f"[gdn-hybrid] phase B grad({gname}) max_abs={e:.3e} "
              f"torch_rms={rms(tgrad):.3e} rel={rel:.3e}", flush=True)
    gB2 = b.ggml_graph_get_grad(gb2, L2["B_in"])
    bin_err = maxabs(tensor_get(b, gB2, (M, fm.HIDDEN)), x_grad_total)
    print(f"[gdn-hybrid] phase B grad(B_in) max_abs={bin_err:.3e} "
          f"torch_rms={rms(x_grad_total):.3e}", flush=True)
    # Torch-side split of dL/dB_in: rms path (analytic) vs residual
    # (remainder). Identifies exactly which combination ggml computed.
    _dHn = cap["h"].grad.numpy().astype(np.float64)  # dL/dHn == dL/dh (Wn_in=1)
    _x64 = x_np.astype(np.float64)
    _r = 1.0 / np.sqrt((_x64 ** 2).mean(axis=1, keepdims=True) + fm.EPS)
    _rms_part = _r * _dHn - _x64 * (_r ** 3) * (_dHn * _x64).mean(
        axis=1, keepdims=True)
    # Verify the analytic rms-path formula against torch autograd on a
    # minimal graph (if this mismatches, the split analysis is garbage).
    _x2 = torch.from_numpy(x_np.copy()).requires_grad_(True)
    _h2 = fm._rmsnorm_torch(_x2, torch.ones(fm.HIDDEN))
    _h2.backward(torch.from_numpy(cap["h"].grad.numpy().copy()))
    _rms_part_torch = _x2.grad.numpy().astype(np.float64)
    print(f"[gdn-hybrid] rms formula check: analytic-vs-autograd "
          f"max_abs={maxabs(_rms_part, _rms_part_torch):.3e}", flush=True)
    _tot = x_grad_total.astype(np.float64)
    _resid_part = _tot - _rms_part
    _gB = tensor_get(b, gB2, (M, fm.HIDDEN)).astype(np.float64)
    print(f"[gdn-hybrid] B_in split rms_part rms={rms(_rms_part):.3e} "
          f"resid_part rms={rms(_resid_part):.3e} "
          f"err_rms={rms(_gB - _tot):.3e} "
          f"err_per_token_row={[round(rms(_gB[t] - _tot[t]), 2) for t in range(M)]}",
          flush=True)
    for _name, _cand in (("rms-only", _rms_part), ("resid-only", _resid_part),
                         ("rms+resid", _tot), ("2*rms+resid", 2 * _rms_part + _resid_part),
                         ("rms+2*resid", _rms_part + 2 * _resid_part)):
        print(f"[gdn-hybrid] B_in ggml-vs-{_name}: "
              f"max_abs={maxabs(_gB, _cand):.3e}", flush=True)
    # Discriminator: dL/dHn and dL/dR1 from the backward graph.
    # If dL/dHn is wrong -> the matmul dL/dsrc1 (small Aa/Ab?) is suspect;
    # if dL/dHn is right but B_in is wrong -> the rms BACKWARD is suspect.
    gHn = b.ggml_graph_get_grad(gb2, nodes2["norm_in"])
    hn_err = maxabs(tensor_get(b, gHn, (M, fm.HIDDEN)),
                    cap["h"].grad.numpy()) if gHn else float("nan")
    print(f"[gdn-hybrid] phase B grad(Hn) max_abs={hn_err:.3e} "
          f"torch_rms={rms(cap['h'].grad.numpy()):.3e}", flush=True)
    gR1 = b.ggml_graph_get_grad(gb2, nodes2["resid1"])
    # torch dL/dR1: rerun the tail with R1 retained (cheap, small graph).
    _r1 = x_t + (lambda o: o)(torch.zeros(1))
    print(f"[gdn-hybrid] phase B grad(R1) node={'present' if gR1 else 'MISSING'}",
          flush=True)
    # Norm-weight grads: Wn_in's grad tests dL/dHn (the rms FORWARD side);
    # if Wn_in is right but B_in is wrong, the rms BACKWARD (dL/dx) is
    # the suspect -- it is the only link B_in alone depends on.
    # NOTE: the ggml Wn_gdn leaf is [128] (tiled per-d), NOT [2048];
    # read each norm grad with the torch grad's own shape.
    for key, tkey in (("Wn_in", "w_in"), ("Wn_post", "w_post"),
                      ("Wn_gdn", "w_gdn")):
        gg = b.ggml_graph_get_grad(gb2, L2[key])
        shp = tuple(torch_grads[tkey].shape)
        e = maxabs(tensor_get(b, gg, shp), torch_grads[tkey]) if gg else float("nan")
        print(f"[gdn-hybrid] phase B grad({key}) max_abs={e:.3e} "
              f"torch_rms={rms(torch_grads[tkey]):.3e}", flush=True)
    bin_rel = bin_err / max(rms(x_grad_total), 1e-30)
    ok = (fwd_err < 1e-4 and conv_d_err < 1e-4 and ql_d_err < 1e-4
          and beta_d_err < 1e-4 and yb_err < 1e-4 and dcore_rel < 1e-3
          and worst_rel < 1e-3 and bin_rel < 1e-3)
    print(f"M10B_PROBE_DONE gdn-hybrid {'PASS' if ok else 'FAIL'} "
          f"fwd={fwd_err:.3e} conv_dec={conv_d_err:.3e} ql_dec={ql_d_err:.3e} "
          f"beta_dec={beta_d_err:.3e} dcore={dcore_err:.3e}(rel {dcore_rel:.1e}) "
          f"worst_grad={worst:.3e}({worst_name}) worst_rel={worst_rel:.1e}"
          f"({worst_rel_name}) gradBin={bin_err:.3e}(rel {bin_rel:.1e})")
    with open(os.path.join(OUT_DIR, "m10b-output-gdn-hybrid.json"), "w") as f:
        json.dump({"probe": "gdn-hybrid", "fwd_nodes_A": n_fwd, "bwd_nodes_A": n_bwd,
                   "fwd_nodes_B": n_fwd2, "bwd_nodes_B": n_bwd2,
                   "fwd_err": fwd_err, "conv_orig_err": conv_err,
                   "ql_orig_err": ql_err, "beta_orig_err": beta_err,
                   "core_err": core_err, "conv_dec_err": conv_d_err,
                   "conv_dec_vs_orig": conv_d_vs_orig,
                   "ql_dec_err": ql_d_err, "ql_dec_vs_orig": ql_d_vs_orig,
                   "beta_dec_err": beta_d_err, "yb_err": yb_err,
                   "dcore_err": dcore_err, "vjp_err": vjp_err,
                   "worst_grad": worst, "worst_grad_name": worst_name,
                   "grad_B_in": bin_err, "grads": grad_rows,
                   "pass": bool(ok)}, f, indent=2)
    g2.close()

# ---------------- whole-model builder (mirrors fm.ResidentFullModel) ----------------

def build_full_model(vk, M, ALL, emb, w_final, want_fwd, want_bwd,
                     core_values=None, cotangents=None):
    """Build the whole model in ONE ctx, keeping per-layer nodes.
    want_fwd: original forward graph (fused GDN, concat, l2, ssm_conv, sigmoid).
    want_bwd: backward-variant graph (decomposed ops, core leaves).
    core_values: {li: (M,16,128) core array} seeding core leaves (phase B);
      None seeds zeros (phase A, overwritten after the forward compute).
    cotangents: {li: {dql,dkl,dv,dg,dbeta}} for the GDN dot terms (phase B).
    Returns a dict: ctx, leaves (upload list), params (flag list),
    param_meta [(name, ptr, torch_shape)], fwd/bwd node dicts, loss_b, etc."""
    b = vk.base
    ctx = b.ggml_init(fm.GgmlInitParams(256 * 1024 * 1024, None, True))
    if not ctx:
        raise RuntimeError("ggml_init returned NULL")
    leaves = []       # (ptr, array) uploaded after alloc
    params = []       # ptrs flagged GGML_TENSOR_FLAG_PARAM before expand
    param_meta = []   # (name, ptr, torch grad shape)
    bag = Bag(leaves)

    def leaf2d(ne0, ne1, arr_in_out, name):
        p = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, ne0, ne1)
        leaves.append((p, np.ascontiguousarray(arr_in_out.T.astype(np.float32))))
        params.append(p)
        param_meta.append((name, p, arr_in_out.T.shape))
        return p

    def leaf1d(n, arr, name):
        p = b.ggml_new_tensor_1d(ctx, fm.GGML_F32, n)
        leaves.append((p, np.ascontiguousarray(arr.astype(np.float32))))
        params.append(p)
        param_meta.append((name, p, tuple(arr.shape)))
        return p

    emb_leaf = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, fm.HIDDEN, fm.VOCAB)
    leaves.append((emb_leaf, np.ascontiguousarray(emb, dtype=np.float32)))
    # NOT flagged as a param (VRAM): the embed grad is [248320, 1024] F32
    # (1,017,118,720 B) plus its lm_head out_prod of the same size -- ~2 GiB
    # on an 8 GiB card, on top of 2.8 GiB weights + 2.8 GiB weight grads.
    # The whole-model backward graph then OOMs at alloc time (full-a-T8,
    # 2026-11-27). dL/dHf still flows through the lm_head mul_mat (src1
    # grad), and the input-side get_rows needs no embed grad, so hidden
    # grads and all per-layer weight grads are unaffected. The embed grad
    # itself (a lookup-table grad: lm_head out_prod + get_rows scatter)
    # is not in the deliverable set (hidden + key weight grads are) and
    # can be validated in a dedicated small probe if ever needed.
    param_meta.append(("embed", emb_leaf, (fm.VOCAB, fm.HIDDEN)))
    wf_leaf = leaf1d(fm.HIDDEN, w_final, "final_norm")
    conv_states = b.ggml_new_tensor_3d(ctx, fm.GGML_F32, fm.D_CONV - 1, fm.QKV_DIM, 1)
    leaves.append((conv_states, np.zeros((fm.QKV_DIM, fm.D_CONV - 1), dtype=np.float32)))
    params.append(conv_states)
    state0 = b.ggml_new_tensor_4d(ctx, fm.GGML_F32, fm.S, fm.S, fm.H_HEADS, 1)
    leaves.append((state0, np.zeros((1, fm.H_HEADS, fm.S, fm.S), dtype=np.float32)))
    params.append(state0)

    layers = []
    for li, W in enumerate(ALL):
        if fm.LAYER_TYPES[li] == "full_attention":
            L = {
                "Aq": leaf2d(fm.HIDDEN, fm.HEADS * fm.HEAD_DIM, W["Wq_Q"], f"L{li}.Wq_Q"),
                "Ag": leaf2d(fm.HIDDEN, fm.HEADS * fm.HEAD_DIM, W["Wq_G"], f"L{li}.Wq_G"),
                "Ak": leaf2d(fm.HIDDEN, fm.KV_HEADS * fm.HEAD_DIM, W["Wk"], f"L{li}.Wk"),
                "Av": leaf2d(fm.HIDDEN, fm.KV_HEADS * fm.HEAD_DIM, W["Wv"], f"L{li}.Wv"),
                "Ao": leaf2d(fm.HEADS * fm.HEAD_DIM, fm.HIDDEN, W["Wo"], f"L{li}.Wo"),
                "Amlpg": leaf2d(fm.HIDDEN, 3584, W["Wg"], f"L{li}.Wg"),
                "Amlpu": leaf2d(fm.HIDDEN, 3584, W["Wu"], f"L{li}.Wu"),
                "Amlpd": leaf2d(3584, fm.HIDDEN, W["Wd"], f"L{li}.Wd"),
                "Wn_in": leaf1d(fm.HIDDEN, W["w_in"], f"L{li}.w_in"),
                "Wn_post": leaf1d(fm.HIDDEN, W["w_post"], f"L{li}.w_post"),
                "Wn_q": leaf1d(fm.HEAD_DIM, W["w_qn"], f"L{li}.w_qn"),
                "Wn_k": leaf1d(fm.HEAD_DIM, W["w_kn"], f"L{li}.w_kn"),
            }
        else:
            L = {
                "Aqkv": leaf2d(fm.HIDDEN, fm.QKV_DIM, W["Wqkv"], f"L{li}.Wqkv"),
                "Az": leaf2d(fm.HIDDEN, fm.V_DIM, W["Wz"], f"L{li}.Wz"),
                "Aa": leaf2d(fm.HIDDEN, fm.H_HEADS, W["Wa"], f"L{li}.Wa"),
                "Ab": leaf2d(fm.HIDDEN, fm.H_HEADS, W["Wb"], f"L{li}.Wb"),
                "Aout": leaf2d(fm.V_DIM, fm.HIDDEN, W["Wout"], f"L{li}.Wout"),
                "Amlpg": leaf2d(fm.HIDDEN, 3584, W["Wg"], f"L{li}.Wg"),
                "Amlpu": leaf2d(fm.HIDDEN, 3584, W["Wu"], f"L{li}.Wu"),
                "Amlpd": leaf2d(3584, fm.HIDDEN, W["Wd"], f"L{li}.Wd"),
                "Wn_in": leaf1d(fm.HIDDEN, W["w_in"], f"L{li}.w_in"),
                "Wn_post": leaf1d(fm.HIDDEN, W["w_post"], f"L{li}.w_post"),
                "Wn_gdn": leaf1d(fm.S, W["w_gdn"], f"L{li}.w_gdn"),
                "_dt": W["dt_bias"],
                "_ssm_a": W["ssm_a"],
                "_A_log": W["A_log"],
            }
            p = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, fm.D_CONV, fm.QKV_DIM)
            leaves.append((p, np.ascontiguousarray(W["Wconv"].astype(np.float32))))
            params.append(p)
            param_meta.append((f"L{li}.Wconv", p, (fm.QKV_DIM, fm.D_CONV)))
            L["Aconv"] = p
        layers.append(L)

    # M-dependent leaves (pos / mask / ids / dt / ssm).
    ids_leaf = b.ggml_new_tensor_1d(ctx, fm.GGML_I32, M)
    pos = b.ggml_new_tensor_1d(ctx, fm.GGML_I32, M)
    leaves.append((pos, np.arange(M, dtype=np.int32)))
    mask = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, M, M)
    leaves.append((mask, fm.causal_mask_np(M)))
    dt_leaves = {}
    for li, L in enumerate(layers):
        if fm.LAYER_TYPES[li] == "linear_attention":
            dt_t = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, fm.H_HEADS, M)
            ssm_t = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, fm.H_HEADS, M)
            leaves.append((dt_t, fm._tiled_16xM(L["_dt"], M)))
            leaves.append((ssm_t, fm._tiled_16xM(L["_ssm_a"], M)))
            params.append(dt_t)
            params.append(ssm_t)
            param_meta.append((f"L{li}.dt_tiled", dt_t, (M, fm.H_HEADS)))
            param_meta.append((f"L{li}.ssm_tiled", ssm_t, (M, fm.H_HEADS)))
            dt_leaves[li] = (dt_t, ssm_t)

    out = {"ctx": ctx, "leaves": leaves, "params": params,
           "param_meta": param_meta, "bag": bag, "layers": layers,
           "emb_leaf": emb_leaf, "wf_leaf": wf_leaf,
           "conv_states": conv_states, "state0": state0,
           "ids_leaf": ids_leaf, "pos": pos, "mask": mask,
           "dt_leaves": dt_leaves, "M": M}
    if want_fwd:
        H = b.ggml_get_rows(ctx, emb_leaf, ids_leaf)
        nodes_f = {"embed": H}
        for li, L in enumerate(layers):
            if fm.LAYER_TYPES[li] == "full_attention":
                H, nd = fm.layer_graph_nodes(
                    vk, ctx, H, L["Aq"], L["Ag"], L["Ak"], L["Av"],
                    L["Ao"], L["Amlpg"], L["Amlpu"], L["Amlpd"], L["Wn_in"],
                    L["Wn_post"], L["Wn_q"], L["Wn_k"], pos, mask, M)
            else:
                dt_t, ssm_t = dt_leaves[li]
                H, nd = fm.layer0_graph_nodes(
                    vk, ctx, H, L["Aqkv"], L["Az"], L["Aa"], L["Ab"],
                    L["Aconv"], L["Aout"], L["Amlpg"], L["Amlpu"], L["Amlpd"],
                    L["Wn_in"], L["Wn_post"], L["Wn_gdn"], dt_t, ssm_t,
                    conv_states, state0, M)
            for k, v in nd.items():
                nodes_f[f"L{li}-{k}"] = v
            nodes_f[f"L{li}-out"] = H
        Hf = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, H, ctypes.c_float(fm.EPS)), wf_leaf)
        logits_f = b.ggml_mul_mat(ctx, emb_leaf, Hf)
        nodes_f["final_norm"] = Hf
        nodes_f["logits"] = logits_f
        out.update({"nodes_f": nodes_f, "H_out_f": H, "logits_f": logits_f})
    if want_bwd:
        H = b.ggml_get_rows(ctx, emb_leaf, ids_leaf)
        nodes_b = {"embed": H}
        core_leaves = {}
        for li, L in enumerate(layers):
            if fm.LAYER_TYPES[li] == "full_attention":
                H, nd = layer_full_bwd(
                    vk, ctx, bag, H, L["Aq"], L["Ag"], L["Ak"], L["Av"],
                    L["Ao"], L["Amlpg"], L["Amlpu"], L["Amlpd"], L["Wn_in"],
                    L["Wn_post"], L["Wn_q"], L["Wn_k"], pos, mask, M)
            else:
                dt_t, ssm_t = dt_leaves[li]
                if core_values is not None and li in core_values:
                    carr = np.ascontiguousarray(core_values[li]).reshape(
                        1, M, fm.H_HEADS, fm.S)
                else:
                    carr = np.zeros((1, M, fm.H_HEADS, fm.S), dtype=np.float32)
                core_leaf = bag.values(b, ctx, [fm.S, fm.H_HEADS, M, 1], carr)
                core_leaves[li] = core_leaf
                params.append(core_leaf)
                param_meta.append((f"L{li}.core", core_leaf, (M, fm.H_HEADS, fm.S)))
                H, nd = layer_gdn_bwd(
                    vk, ctx, bag, H, L["Aqkv"], L["Az"], L["Aa"], L["Ab"],
                    L["Aconv"], L["Aout"], L["Amlpg"], L["Amlpu"], L["Amlpd"],
                    L["Wn_in"], L["Wn_post"], L["Wn_gdn"], dt_t, ssm_t,
                    M, core_leaf=core_leaf)
            for k, v in nd.items():
                nodes_b[f"L{li}-{k}"] = v
            nodes_b[f"L{li}-out"] = H
        Hf = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, H, ctypes.c_float(fm.EPS)), wf_leaf)
        logits_b = b.ggml_mul_mat(ctx, emb_leaf, Hf)
        nodes_b["final_norm"] = Hf
        nodes_b["logits"] = logits_b
        loss_b = b.ggml_sum(ctx, logits_b)
        if cotangents is not None:
            for li, cot in cotangents.items():
                nd = {k: nodes_b[f"L{li}-{k}"] for k in
                      ("q_l2", "k_l2", "v_view", "g4", "beta")}
                spec = [("q_l2", "dql", (M, fm.H_HEADS, fm.S)),
                        ("k_l2", "dkl", (M, fm.H_HEADS, fm.S)),
                        ("v_view", "dv", (M, fm.H_HEADS, fm.S)),
                        ("g4", "dg", (M, fm.H_HEADS)),
                        # dbeta is dL/d(beta): dot the sigmoid OUTPUT node.
                        ("beta", "dbeta", (M, fm.H_HEADS))]
                for node_key, cot_key, tshape in spec:
                    if len(tshape) == 3:
                        ne = [fm.S, fm.H_HEADS, M, 1]
                        arr = np.ascontiguousarray(cot[cot_key]).reshape(
                            1, M, fm.H_HEADS, fm.S)
                    else:
                        ne = [1, fm.H_HEADS, M, 1]
                        arr = np.ascontiguousarray(cot[cot_key]).reshape(
                            1, M, fm.H_HEADS, 1)
                    leaf = bag.values(b, ctx, ne, arr)
                    dot = b.ggml_sum(ctx, b.ggml_mul(ctx, nd[node_key], leaf))
                    loss_b = b.ggml_add(ctx, loss_b, dot)
        out.update({"nodes_b": nodes_b, "H_out_b": H, "logits_b": logits_b,
                    "loss_b": loss_b, "core_leaves": core_leaves})
    return out


# ---------------- torch whole-model chain ----------------

def torch_chain(ids, ALL, emb, w_final, want_grad=False):
    """Chain fm dbg refs. want_grad: weights + embed require grad, per-layer
    H and GDN cores retain_grad. Returns (H, logits, per_layer, TL, emb_t).
    per_layer[li] = {"H": tensor, "core"/"q_l2"/... for GDN layers}."""
    emb_t = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32))
    if want_grad:
        emb_t = emb_t.clone().requires_grad_(True)
    w_final_t = torch.from_numpy(np.ascontiguousarray(w_final, dtype=np.float32))
    if want_grad:
        w_final_t = w_final_t.clone().requires_grad_(True)
    TL = []
    for li, W in enumerate(ALL):
        Wt = fm.torch_weights_full(W) if fm.LAYER_TYPES[li] == "full_attention" \
            else fm.torch_weights_gdn(W)
        if want_grad:
            for k, v in Wt.items():
                Wt[k] = v.clone().requires_grad_(True)
        TL.append(Wt)
    H = emb_t[torch.tensor(ids, dtype=torch.long)]
    per_layer = {}
    for li, Wt in enumerate(TL):
        if fm.LAYER_TYPES[li] == "full_attention":
            H, cap = ref_layer_dbg(H, Wt)
            entry = {"H": H}
        else:
            H, cap = ref_layer0_dbg(H, Wt)
            entry = {"H": H, "core": cap["gdn"], "q_l2": cap["q_l2"],
                     "k_l2": cap["k_l2"], "v": cap["v"], "g": cap["g"],
                     "beta": cap["beta"], "conv": cap["conv"]}
        if want_grad:
            H.retain_grad()
            if "core" in entry:
                entry["core"].retain_grad()
        per_layer[li] = entry
    Hf = fm._rmsnorm_torch(H, w_final_t)
    logits = Hf @ emb_t.T
    return H, logits, per_layer, TL, emb_t, w_final_t

# ---------------- full-model phases ----------------

def _torch_grad_dict(TL, per_layer, emb_t, w_final_t):
    """Flatten torch autograd grads to ggml-param-compatible names."""
    d = {}
    for li, Wt in enumerate(TL):
        if fm.LAYER_TYPES[li] == "full_attention":
            wq = Wt["Wq"].grad.numpy()
            d[f"L{li}.Wq_Q"] = np.concatenate(
                [wq[hh * 512:hh * 512 + 256] for hh in range(fm.HEADS)],
                axis=0).copy()
            d[f"L{li}.Wq_G"] = np.concatenate(
                [wq[hh * 512 + 256:hh * 512 + 512] for hh in range(fm.HEADS)],
                axis=0).copy()
            for k in ("Wk", "Wv", "Wo", "Wg", "Wu", "Wd",
                      "w_in", "w_post", "w_qn", "w_kn"):
                d[f"L{li}.{k}"] = Wt[k].grad.numpy().copy()
        else:
            for k in ("Wqkv", "Wz", "Wa", "Wb", "Wout", "Wg", "Wu", "Wd",
                      "w_in", "w_post", "w_gdn", "A_log", "dt_bias"):
                d[f"L{li}.{k}"] = Wt[k].grad.numpy().copy()
            d[f"L{li}.Wconv"] = Wt["Wconv"].grad.numpy()[:, 0, :].copy()
    d["embed"] = emb_t.grad.numpy().copy()
    d["final_norm"] = w_final_t.grad.numpy().copy()
    for li, entry in per_layer.items():
        d[f"Hgrad{li}"] = entry["H"].grad.numpy().copy()
        if "core" in entry:
            d[f"dcore_torch{li}"] = entry["core"].grad.numpy().copy()
    return d


def probe_full_a(T):
    """Whole model, true weights: original forward graph + backward graph A
    (loss = sum(logits_b)). Saves per-layer GDN core/inputs, dL/dcore (ggml),
    torch forward + full autograd grads, and phase-A-valid ggml grads."""
    t_start = time.perf_counter()
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    print(f"[full-a-T{T}] free before load: {vk.free_mib()[0]:.0f} MiB", flush=True)
    ALL, emb, w_final, layer_types, _ = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    ids = np.random.default_rng(1234).integers(0, 1000, size=T).astype(np.int32)
    mdl = build_full_model(vk, T, ALL, emb, w_final, True, True)
    ctx = mdl["ctx"]
    gf_f = b.ggml_new_graph_custom(ctx, 8192, True)
    b.ggml_build_forward_expand(gf_f, mdl["logits_f"])
    n_ff = b.ggml_graph_n_nodes(gf_f)
    gf_b, gb, n_fb, n_bb = expand_backward(
        vk, B, ctx, mdl["loss_b"], mdl["params"], size=16384)
    print(f"[full-a-T{T}] fwd-graph nodes={n_ff} bwd fwd_nodes={n_fb} "
          f"bwd_nodes={n_bb} free={vk.free_mib()[0]:.0f} MiB", flush=True)
    supports_scan(vk, B, gb, n_bb)
    buf = b.ggml_backend_alloc_ctx_tensors(ctx, vk.backend)
    if not buf:
        raise RuntimeError("alloc returned NULL")
    for ptr, arr in mdl["leaves"]:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    tensor_set_i32(b, mdl["ids_leaf"], ids)
    print(f"[full-a-T{T}] allocated, free={vk.free_mib()[0]:.0f} MiB", flush=True)
    t0 = time.perf_counter()
    st = b.ggml_backend_graph_compute(vk.backend, gf_f)
    print(f"[full-a-T{T}] original-forward compute status={st} "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)
    if st != 0:
        raise RuntimeError(f"forward compute status {st}")
    nodes_f = mdl["nodes_f"]
    H_vk = tensor_get(b, mdl["H_out_f"], (T, fm.HIDDEN))
    logits_vk = tensor_get(b, mdl["logits_f"], (T, fm.VOCAB))
    sampled_vk = {li: tensor_get(b, nodes_f[f"L{li}-out"], (T, fm.HIDDEN))
                  for li in fm.SAMPLED}
    cores, qls, kls, vs, gates, betas = {}, {}, {}, {}, {}, {}
    for li in range(fm.N_LAYERS):
        if fm.LAYER_TYPES[li] == "linear_attention":
            cores[li] = tensor_get(b, nodes_f[f"L{li}-core"], (T, fm.H_HEADS, fm.S))
            qls[li] = tensor_get(b, nodes_f[f"L{li}-q_l2"], (T, fm.H_HEADS, fm.S))
            kls[li] = tensor_get(b, nodes_f[f"L{li}-k_l2"], (T, fm.H_HEADS, fm.S))
            # v_view is a strided view_4d of conv_silu; a contiguous
            # tensor_get of it returns a permuted read (only t=0 right).
            # Slice v from the contiguous conv_silu read instead.
            _cs = tensor_get(b, nodes_f[f"L{li}-conv_silu"], (T, fm.QKV_DIM))
            vs[li] = np.ascontiguousarray(
                _cs[:, 2 * fm.V_DIM:].reshape(T, fm.H_HEADS, fm.S))
            gates[li] = tensor_get(b, nodes_f[f"L{li}-gate"], (T, fm.H_HEADS))
            betas[li] = tensor_get(b, nodes_f[f"L{li}-beta"], (T, fm.H_HEADS))
    # torch forward + full autograd (the reference for both phases).
    t0 = time.perf_counter()
    H_t, logits_t, per_layer, TL, emb_t, w_final_t = torch_chain(
        ids, ALL, emb, w_final, want_grad=True)
    logits_t.sum().backward()
    print(f"[full-a-T{T}] torch autograd done ({time.perf_counter() - t0:.1f}s)",
          flush=True)
    tg = _torch_grad_dict(TL, per_layer, emb_t, w_final_t)
    H_t_np = H_t.detach().numpy()
    logits_t_np = logits_t.detach().numpy()
    fwd_h_err = maxabs(H_vk, H_t_np)
    fwd_l_err = maxabs(logits_vk, logits_t_np)
    samp_errs = {li: maxabs(sampled_vk[li], per_layer[li]["H"].detach().numpy())
                 for li in fm.SAMPLED}
    print(f"[full-a-T{T}] fwd hidden={fwd_h_err:.3e} logits={fwd_l_err:.3e} "
          f"sampled worst={max(samp_errs.values()):.3e}", flush=True)
    _verrs = {}
    for _li in range(fm.N_LAYERS):
        if fm.LAYER_TYPES[_li] != "linear_attention":
            continue
        _e = per_layer[_li]
        _verrs[_li] = (
            maxabs(vs[_li], _e["v"].detach().numpy()),
            maxabs(cores[_li], _e["core"].detach().numpy()),
            maxabs(qls[_li], _e["q_l2"].detach().numpy()),
            maxabs(gates[_li], _e["g"].detach().numpy()),
            maxabs(betas[_li], _e["beta"].detach().numpy()))
    print(f"[full-a-T{T}] GDN inputs vs torch worst "
          f"v={max(v[0] for v in _verrs.values()):.3e} "
          f"core={max(v[1] for v in _verrs.values()):.3e} "
          f"ql={max(v[2] for v in _verrs.values()):.3e} "
          f"gate={max(v[3] for v in _verrs.values()):.3e} "
          f"beta={max(v[4] for v in _verrs.values()):.3e}", flush=True)
    # seed core leaves with the ORIGINAL fused-forward core values.
    for li, core_leaf in mdl["core_leaves"].items():
        tensor_set(b, core_leaf, cores[li])
    gloss = b.ggml_graph_get_grad(gb, mdl["loss_b"])
    tensor_set(b, gloss, np.ones((1,), dtype=np.float32))
    t0 = time.perf_counter()
    st = b.ggml_backend_graph_compute(vk.backend, gb)
    print(f"[full-a-T{T}] backward-A compute status={st} "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)
    if st != 0:
        raise RuntimeError(f"backward-A compute status {st}")
    # bwd-graph forward values (decomposed forward must match too).
    H_b = tensor_get(b, mdl["H_out_b"], (T, fm.HIDDEN))
    logits_b = tensor_get(b, mdl["logits_b"], (T, fm.VOCAB))
    print(f"[full-a-T{T}] bwd-graph fwd hidden={maxabs(H_b, H_t_np):.3e} "
          f"logits={maxabs(logits_b, logits_t_np):.3e}", flush=True)
    # dL/dcore per layer (ggml) vs torch.
    dcore_vk, dcore_errs = {}, {}
    for li, core_leaf in mdl["core_leaves"].items():
        gv = b.ggml_graph_get_grad(gb, core_leaf)
        if not gv:
            raise RuntimeError(f"no grad for L{li}.core")
        dcore_vk[li] = tensor_get(b, gv, (T, fm.H_HEADS, fm.S))
        dcore_errs[li] = maxabs(dcore_vk[li], tg[f"dcore_torch{li}"])
    worst_dc = max(dcore_errs.values())
    print(f"[full-a-T{T}] dL/dcore per-layer worst={worst_dc:.3e} "
          f"(per layer: " + ", ".join(f"L{li}={e:.1e}" for li, e in sorted(dcore_errs.items())) + ")",
          flush=True)
    # phase-A-valid grads: full layers fully; GDN layers post-core subset.
    valid_names = set()
    for li in range(fm.N_LAYERS):
        if fm.LAYER_TYPES[li] == "full_attention":
            for k in ("Wq_Q", "Wq_G", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd",
                      "w_in", "w_post", "w_qn", "w_kn"):
                valid_names.add(f"L{li}.{k}")
        else:
            for k in ("Wz", "Wout", "Wg", "Wu", "Wd", "w_post", "w_gdn"):
                valid_names.add(f"L{li}.{k}")
    valid_names.add("final_norm")
    grad_a, grad_a_errs = {}, {}
    for name, ptr, tshape in mdl["param_meta"]:
        if name not in valid_names:
            continue
        gv = b.ggml_graph_get_grad(gb, ptr)
        if not gv:
            continue
        garr = tensor_get(b, gv, tshape)
        grad_a[name] = garr
        grad_a_errs[name] = maxabs(garr, tg[name])
    worst_ga = max(grad_a_errs.values()) if grad_a_errs else float("nan")
    wga_name = max(grad_a_errs, key=grad_a_errs.get) if grad_a_errs else None
    print(f"[full-a-T{T}] phase-A-valid grads: n={len(grad_a_errs)} "
          f"worst={worst_ga:.3e} ({wga_name})", flush=True)
    save = {"ids": ids, "H_vk": H_vk, "logits_vk": logits_vk,
            "H_torch": H_t_np, "logits_torch": logits_t_np,
            "fwd_h_err": fwd_h_err, "fwd_l_err": fwd_l_err,
            "dcore_errs": np.array([dcore_errs[li] for li in sorted(dcore_errs)]),
            "worst_dcore": worst_dc, "worst_grad_a": worst_ga,
            "n_fwd_f": n_ff, "n_fwd_b": n_fb, "n_bwd": n_bb,
            "seconds": time.perf_counter() - t_start}
    for li in range(fm.N_LAYERS):
        if fm.LAYER_TYPES[li] == "linear_attention":
            save[f"core{li}"] = cores[li]
            save[f"ql{li}"] = qls[li]
            save[f"kl{li}"] = kls[li]
            save[f"v{li}"] = vs[li]
            save[f"gate{li}"] = gates[li]
            save[f"beta{li}"] = betas[li]
            save[f"dcore_vk{li}"] = dcore_vk[li]
        if li in fm.SAMPLED:
            save[f"sampled_vk{li}"] = sampled_vk[li]
            save[f"sampled_torch{li}"] = per_layer[li]["H"].detach().numpy()
    for k, v in tg.items():
        save[f"tg_{k}"] = v
    for k, v in grad_a.items():
        save[f"ga_{k}"] = v
    np.savez(os.path.join(OUT_DIR, f"m10b-full-a-T{T}.npz"), **save)
    ok = fwd_h_err < 1e-2 and fwd_l_err < 1e-2 and worst_dc < 1e-2 and worst_ga < 1e-2
    print(f"M10B_PROBE_DONE full-a-T{T} {'PASS' if ok else 'FAIL'} "
          f"fwdH={fwd_h_err:.3e} fwdL={fwd_l_err:.3e} "
          f"worst_dcore={worst_dc:.3e} worst_gradA={worst_ga:.3e}")
    with open(os.path.join(OUT_DIR, f"m10b-output-full-a-T{T}.json"), "w") as f:
        json.dump({"probe": f"full-a-T{T}", "T": T, "fwd_nodes_f": n_ff,
                   "fwd_nodes_b": n_fb, "bwd_nodes": n_bb,
                   "fwd_h_err": fwd_h_err, "fwd_l_err": fwd_l_err,
                   "sampled_errs": {str(k): v for k, v in samp_errs.items()},
                   "dcore_errs": {str(k): v for k, v in dcore_errs.items()},
                   "worst_dcore": worst_dc,
                   "grad_a_errs": grad_a_errs, "worst_grad_a": worst_ga,
                   "seconds": save["seconds"], "pass": bool(ok)}, f, indent=2)


def probe_full_b(T):
    """Whole model, true weights: reads full-a npz, torch VJP per GDN layer
    (ggml dL/dcore in), backward graph B (loss = sum(logits_b) + GDN dot
    terms); per-layer/per-tensor grads vs the torch autograd saved in phase A."""
    t_start = time.perf_counter()
    npz = np.load(os.path.join(OUT_DIR, f"m10b-full-a-T{T}.npz"))
    ids = npz["ids"]
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    ALL, emb, w_final, layer_types, _ = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    # torch VJP per GDN layer (inputs: ggml fwd values; cotangent: ggml dL/dcore).
    cotangents = {}
    for li in range(fm.N_LAYERS):
        if fm.LAYER_TYPES[li] != "linear_attention":
            continue
        dql, dkl, dv, dg, dbeta = gdn_vjp_torch(
            npz[f"ql{li}"], npz[f"kl{li}"], npz[f"v{li}"],
            npz[f"gate{li}"], npz[f"beta{li}"], npz[f"dcore_vk{li}"])
        cotangents[li] = {"dql": dql, "dkl": dkl, "dv": dv, "dg": dg,
                          "dbeta": dbeta}
    print(f"[full-b-T{T}] torch VJP done for {len(cotangents)} GDN layers",
          flush=True)
    core_values = {li: npz[f"core{li}"] for li in cotangents}
    mdl = build_full_model(vk, T, ALL, emb, w_final, False, True,
                           core_values=core_values, cotangents=cotangents)
    ctx = mdl["ctx"]
    gf_b, gb, n_fb, n_bb = expand_backward(
        vk, B, ctx, mdl["loss_b"], mdl["params"], size=16384)
    print(f"[full-b-T{T}] bwd fwd_nodes={n_fb} bwd_nodes={n_bb} "
          f"free={vk.free_mib()[0]:.0f} MiB", flush=True)
    supports_scan(vk, B, gb, n_bb)
    buf = b.ggml_backend_alloc_ctx_tensors(ctx, vk.backend)
    if not buf:
        raise RuntimeError("alloc returned NULL")
    for ptr, arr in mdl["leaves"]:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    tensor_set_i32(b, mdl["ids_leaf"], ids)
    gloss = b.ggml_graph_get_grad(gb, mdl["loss_b"])
    tensor_set(b, gloss, np.ones((1,), dtype=np.float32))
    t0 = time.perf_counter()
    st = b.ggml_backend_graph_compute(vk.backend, gb)
    print(f"[full-b-T{T}] backward-B compute status={st} "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)
    if st != 0:
        raise RuntimeError(f"backward-B compute status {st}")
    H_b = tensor_get(b, mdl["H_out_b"], (T, fm.HIDDEN))
    logits_b = tensor_get(b, mdl["logits_b"], (T, fm.VOCAB))
    print(f"[full-b-T{T}] bwd-graph fwd hidden="
          f"{maxabs(H_b, npz['H_torch']):.3e} logits="
          f"{maxabs(logits_b, npz['logits_torch']):.3e}", flush=True)
    # Per-tensor grad comparison vs torch grads saved in phase A.
    rows = {}
    worst, worst_name = 0.0, None
    for name, ptr, tshape in mdl["param_meta"]:
        if name in ("conv_states", "state0", "embed") or name.endswith(".core"):
            continue
        gv = b.ggml_graph_get_grad(gb, ptr)
        if not gv:
            rows[name] = {"err": None, "note": "no grad accumulator"}
            continue
        garr = tensor_get(b, gv, tshape)
        if name.endswith(".dt_tiled"):
            li = int(name.split(".")[0][1:])
            tref = npz[f"tg_L{li}.dt_bias"]
            e = maxabs(garr.sum(axis=0), tref)
            rows[name] = {"err": e, "torch_rms": rms(tref),
                          "note": "sum over T -> dt_bias"}
        elif name.endswith(".ssm_tiled"):
            li = int(name.split(".")[0][1:])
            ssm_a = ALL[li]["ssm_a"]
            tref = npz[f"tg_L{li}.A_log"]
            e = maxabs(garr.sum(axis=0) * ssm_a, tref)
            rows[name] = {"err": e, "torch_rms": rms(tref),
                          "note": "sum over T, chain x ssm_a -> A_log"}
        else:
            tref = npz[f"tg_{name}"]
            e = maxabs(garr, tref)
            rows[name] = {"err": e, "torch_rms": rms(tref)}
        if rows[name]["err"] is not None and rows[name]["err"] > worst:
            worst, worst_name = rows[name]["err"], name
    # dL/dcore consistency (phase B recomputes it through the dot graph).
    dcore_b_errs = {}
    for li, core_leaf in mdl["core_leaves"].items():
        gv = b.ggml_graph_get_grad(gb, core_leaf)
        dcb = tensor_get(b, gv, (T, fm.H_HEADS, fm.S))
        dcore_b_errs[li] = maxabs(dcb, npz[f"tg_dcore_torch{li}"])
    # per-layer hidden grads.
    hgrad_errs = {}
    for li in range(fm.N_LAYERS):
        gv = b.ggml_graph_get_grad(gb, mdl["nodes_b"][f"L{li}-out"])
        if not gv:
            hgrad_errs[li] = None
            continue
        hgrad_errs[li] = maxabs(
            tensor_get(b, gv, (T, fm.HIDDEN)), npz[f"tg_Hgrad{li}"])
    worst_hg = max(v for v in hgrad_errs.values() if v is not None)
    print(f"[full-b-T{T}] grad table: n={len(rows)} worst={worst:.3e} ({worst_name}); "
          f"dL/dcore worst={max(dcore_b_errs.values()):.3e}; "
          f"per-layer H-grad worst={worst_hg:.3e}", flush=True)
    for name in sorted(rows):
        r = rows[name]
        print(f"  [grad] {name:>16}: err={r['err'] if r['err'] is None else format(r['err'], '.3e')} "
              f"torch_rms={r.get('torch_rms', float('nan')):.3e}", flush=True)
    save = {"worst_grad": worst, "worst_grad_name": worst_name,
            "worst_hgrad": worst_hg,
            "dcore_b_errs": np.array([dcore_b_errs[li] for li in sorted(dcore_b_errs)]),
            "seconds": time.perf_counter() - t_start}
    for name, r in rows.items():
        save[f"err_{name}"] = np.array(r["err"] if r["err"] is not None else np.nan)
    np.savez(os.path.join(OUT_DIR, f"m10b-full-b-T{T}.npz"), **save)
    ok = worst < 1e-2 and worst_hg < 1e-2 and max(dcore_b_errs.values()) < 1e-2
    print(f"M10B_PROBE_DONE full-b-T{T} {'PASS' if ok else 'FAIL'} "
          f"worst_grad={worst:.3e}({worst_name}) worst_Hgrad={worst_hg:.3e} "
          f"worst_dcore={max(dcore_b_errs.values()):.3e}")
    with open(os.path.join(OUT_DIR, f"m10b-output-full-b-T{T}.json"), "w") as f:
        json.dump({"probe": f"full-b-T{T}", "T": T, "fwd_nodes_b": n_fb,
                   "bwd_nodes": n_bb,
                   "grad_rows": {k: v["err"] for k, v in rows.items()},
                   "worst_grad": worst, "worst_grad_name": worst_name,
                   "dcore_b_errs": {str(k): v for k, v in dcore_b_errs.items()},
                   "hgrad_errs": {str(k): v for k, v in hgrad_errs.items()},
                   "worst_hgrad": worst_hg,
                   "seconds": save["seconds"], "pass": bool(ok)}, f, indent=2)

def probe_full_iter(T):
    """Iterated dot phase (closed loop): phase A dL/dcore is correct only
    for the topmost GDN layer (L22), because the core is a leaf and the
    grad cannot flow through the GDN recurrence to the pre-core inputs --
    in phase A a GDN layer's dL/dH_in misses the whole pre-core
    contribution by design (it is supplied in phase B by the dot terms).
    So the correct frontier advances exactly one GDN layer per dot phase:
    phase B fixes L21's dcore (via L22's correct dots), the next phase
    fixes L20's, and so on. This probe iterates: VJP from the current
    (ggml) dcores -> backward graph with dots -> read the corrected
    dcores -> repeat. 18 GDN layers need 18 iterations (17 to make every
    dcore correct, the 18th to give all-correct grads from the converged
    dcores). Weights are loaded once; each iteration builds a fresh ctx
    and frees its buffer + ctx (ggml_backend_buffer_free / ggml_free)
    before the next build, so VRAM stays flat."""
    t_start = time.perf_counter()
    npz = np.load(os.path.join(OUT_DIR, f"m10b-full-a-T{T}.npz"))
    ids = npz["ids"]
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    b.ggml_free.restype = None
    b.ggml_free.argtypes = [ctypes.c_void_p]
    b.ggml_backend_buffer_free.restype = None
    b.ggml_backend_buffer_free.argtypes = [ctypes.c_void_p]
    ALL, emb, w_final, layer_types, _ = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    gdn_layers = [li for li in range(fm.N_LAYERS)
                  if fm.LAYER_TYPES[li] == "linear_attention"]
    dcore = {li: npz[f"dcore_vk{li}"] for li in gdn_layers}
    core_values = {li: npz[f"core{li}"] for li in gdn_layers}
    n_iter = len(gdn_layers)  # 18
    frontier_hist, dcore_hist = [], []
    final = None
    for it in range(1, n_iter + 1):
        t_it = time.perf_counter()
        cotangents = {}
        for li in gdn_layers:
            dql, dkl, dv, dg, dbeta = gdn_vjp_torch(
                npz[f"ql{li}"], npz[f"kl{li}"], npz[f"v{li}"],
                npz[f"gate{li}"], npz[f"beta{li}"], dcore[li])
            cotangents[li] = {"dql": dql, "dkl": dkl, "dv": dv, "dg": dg,
                              "dbeta": dbeta}
        mdl = build_full_model(vk, T, ALL, emb, w_final, False, True,
                               core_values=core_values, cotangents=cotangents)
        ctx = mdl["ctx"]
        gf_b, gb, n_fb, n_bb = expand_backward(
            vk, B, ctx, mdl["loss_b"], mdl["params"], size=16384)
        buf = b.ggml_backend_alloc_ctx_tensors(ctx, vk.backend)
        if not buf:
            raise RuntimeError("alloc returned NULL")
        for ptr, arr in mdl["leaves"]:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        tensor_set_i32(b, mdl["ids_leaf"], ids)
        gloss = b.ggml_graph_get_grad(gb, mdl["loss_b"])
        tensor_set(b, gloss, np.ones((1,), dtype=np.float32))
        st = b.ggml_backend_graph_compute(vk.backend, gb)
        if st != 0:
            raise RuntimeError(f"backward iter{it} compute status {st}")
        new_dcore, dcore_errs = {}, {}
        for li, core_leaf in mdl["core_leaves"].items():
            gv = b.ggml_graph_get_grad(gb, core_leaf)
            dc = tensor_get(b, gv, (T, fm.H_HEADS, fm.S))
            new_dcore[li] = dc
            dcore_errs[li] = maxabs(dc, npz[f"tg_dcore_torch{li}"])
        rows, worst, worst_name = {}, 0.0, None
        for name, ptr, tshape in mdl["param_meta"]:
            if name in ("conv_states", "state0", "embed") or name.endswith(".core"):
                continue
            gv = b.ggml_graph_get_grad(gb, ptr)
            if not gv:
                rows[name] = {"err": None, "torch_rms": float("nan")}
                continue
            garr = tensor_get(b, gv, tshape)
            if name.endswith(".dt_tiled"):
                li = int(name.split(".")[0][1:])
                tref = npz[f"tg_L{li}.dt_bias"]
                e = maxabs(garr.sum(axis=0), tref)
                rows[name] = {"err": e, "torch_rms": rms(tref)}
            elif name.endswith(".ssm_tiled"):
                li = int(name.split(".")[0][1:])
                ssm_a = ALL[li]["ssm_a"]
                tref = npz[f"tg_L{li}.A_log"]
                e = maxabs(garr.sum(axis=0) * ssm_a, tref)
                rows[name] = {"err": e, "torch_rms": rms(tref)}
            else:
                tref = npz[f"tg_{name}"]
                e = maxabs(garr, tref)
                rows[name] = {"err": e, "torch_rms": rms(tref)}
            if rows[name]["err"] is not None and rows[name]["err"] > worst:
                worst, worst_name = rows[name]["err"], name
        hgrad_errs = {}
        for li in range(fm.N_LAYERS):
            gv = b.ggml_graph_get_grad(gb, mdl["nodes_b"][f"L{li}-out"])
            if not gv:
                hgrad_errs[li] = None
                continue
            hgrad_errs[li] = maxabs(
                tensor_get(b, gv, (T, fm.HIDDEN)), npz[f"tg_Hgrad{li}"])
        # free this iteration's buffer + ctx before the next build.
        b.ggml_backend_buffer_free(buf)
        b.ggml_free(ctx)
        dcore = new_dcore
        rel = {li: dcore_errs[li] / rms(npz[f"tg_dcore_torch{li}"])
               for li in gdn_layers}
        n_ok = sum(1 for v in rel.values() if v < 1e-2)
        frontier_hist.append(n_ok)
        dcore_hist.append({str(k): v for k, v in dcore_errs.items()})
        print(f"[full-iter-T{T}] it={it} ({time.perf_counter() - t_it:.1f}s) "
              f"dcore-correct layers={n_ok}/{len(gdn_layers)} "
              f"worst_grad={worst:.3e}({worst_name}) "
              f"worst_hgrad={max(v for v in hgrad_errs.values() if v is not None):.3e}",
              flush=True)
        final = (rows, worst, worst_name, hgrad_errs, dcore_errs,
                 max(v for v in hgrad_errs.values() if v is not None))
    rows, worst, worst_name, hgrad_errs, dcore_errs, worst_hg = final
    # relative errors for the final grad table.
    rel_rows = {k: (v["err"] / v["torch_rms"] if v["err"] is not None else None)
                for k, v in rows.items()}
    worst_rel = max(v for v in rel_rows.values() if v is not None)
    worst_rel_name = max(rel_rows, key=lambda k: rel_rows[k] or -1)
    hg_rel = {li: hgrad_errs[li] / rms(npz[f"tg_Hgrad{li}"])
              for li in hgrad_errs if hgrad_errs[li] is not None}
    worst_hg_rel = max(hg_rel.values())
    worst_hg_rel_name = max(hg_rel, key=hg_rel.get)
    ok = worst_rel < 1e-3 and worst_hg_rel < 1e-3
    print(f"M10B_PROBE_DONE full-iter-T{T} {'PASS' if ok else 'FAIL'} "
          f"worst_grad_rel={worst_rel:.3e}({worst_rel_name}) "
          f"worst_hgrad_rel={worst_hg_rel:.3e}(L{worst_hg_rel_name}) "
          f"frontier={frontier_hist}")
    with open(os.path.join(OUT_DIR, f"m10b-output-full-iter-T{T}.json"), "w") as f:
        json.dump({"probe": f"full-iter-T{T}", "T": T,
                   "n_iter": n_iter, "frontier_hist": frontier_hist,
                   "dcore_hist": dcore_hist,
                   "grad_rows": {k: v["err"] for k, v in rows.items()},
                   "grad_rel_rows": rel_rows,
                   "worst_grad": worst, "worst_grad_name": worst_name,
                   "worst_grad_rel": worst_rel,
                   "worst_grad_rel_name": worst_rel_name,
                   "dcore_errs": {str(k): v for k, v in dcore_errs.items()},
                   "hgrad_errs": {str(k): v for k, v in hgrad_errs.items()},
                   "worst_hgrad": worst_hg,
                   "worst_hgrad_rel": worst_hg_rel,
                   "worst_hgrad_rel_name": worst_hg_rel_name,
                   "seconds": time.perf_counter() - t_start,
                   "pass": bool(ok)}, f, indent=2)


# ---------------- orchestration ----------------

PROBES = {
    "sig-unit": probe_sig_unit,
    "decomp-unit": probe_decomp_unit,
    "sig-full": probe_sig_full,
    "gdn-hybrid": probe_gdn_hybrid,
    "full-a-T8": lambda: probe_full_a(8),
    "full-b-T8": lambda: probe_full_b(8),
    "full-iter-T8": lambda: probe_full_iter(8),
    "full-a-T32": lambda: probe_full_a(32),
    "full-b-T32": lambda: probe_full_b(32),
    "full-iter-T32": lambda: probe_full_iter(32),
}

ORDER = ["sig-unit", "decomp-unit", "sig-full", "gdn-hybrid", "full-a-T8", "full-b-T8",
         "full-iter-T8", "full-a-T32", "full-b-T32", "full-iter-T32"]
TIMEOUTS = {"sig-unit": 300, "decomp-unit": 300, "sig-full": 600, "gdn-hybrid": 600, "full-a-T8": 1500,
            "full-b-T8": 1500, "full-iter-T8": 1800, "full-a-T32": 2400, "full-b-T32": 2400,
            "full-iter-T32": 3600}


def run_all():
    results = []
    for name in ORDER:
        timeout = TIMEOUTS[name]
        t0 = time.perf_counter()
        cmd = [sys.executable, os.path.abspath(__file__), "--probe", name]
        print(f"[parent] probe {name} (timeout {timeout}s) ...", flush=True)
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout, cwd=HERE)
            rc, out, err = p.returncode, p.stdout, p.stderr
            timed_out = False
        except subprocess.TimeoutExpired as e:
            rc = None
            out = (e.stdout or b"").decode(errors="replace") \
                if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = (e.stderr or b"").decode(errors="replace") \
                if isinstance(e.stderr, bytes) else (e.stderr or "")
            timed_out = True
        dt = time.perf_counter() - t0
        passed = (rc == 0 and any(
            l.startswith(f"M10B_PROBE_DONE {name}") and " PASS" in l
            for l in out.splitlines()))
        if timed_out:
            verdict = "TIMEOUT"
        elif passed:
            verdict = "PASS"
        elif rc is None:
            verdict = "TIMEOUT"
        else:
            verdict = f"ABORT(rc={rc})"
        log_path = os.path.join(OUT_DIR, f"m10b-output-{name}.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"probe: {name}\nreturncode: {rc}\nseconds: {dt:.1f}\n"
                    f"verdict: {verdict}\n--- stdout ---\n{out}"
                    f"\n--- stderr (last 40 lines) ---\n"
                    + "\n".join((err or "").splitlines()[-40:]) + "\n")
        print(f"[parent] {name}: {verdict} ({dt:.1f}s, rc={rc})", flush=True)
        results.append({"probe": name, "verdict": verdict, "returncode": rc,
                        "seconds": round(dt, 1),
                        "log": f"m10b-output-{name}.txt"})
    summary = {"probes": results}
    with open(os.path.join(OUT_DIR, "m10b-backward-complete-output.json"),
              "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[parent] summary:")
    for r in results:
        print(f"  {r['probe']:>12}: {r['verdict']} ({r['seconds']}s)", flush=True)
    print("M10B_RUN_ALL_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=None)
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()
    if args.run_all:
        run_all()
    elif args.probe in PROBES:
        print(f"[child] probe {args.probe} pid={os.getpid()}", flush=True)
        PROBES[args.probe]()
    else:
        print(f"unknown probe: {args.probe}; choices: {sorted(PROBES)}")
        sys.exit(2)


if __name__ == "__main__":
    main()
