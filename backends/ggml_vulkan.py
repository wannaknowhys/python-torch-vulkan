"""RX 590 ggml-Vulkan backend (Step 5).

Wraps the moved 590 code (full-model-vk.py + the decode graph of
step3-gated-decode-vk.py) behind backends.base.Backend. This module never
imports core: the gate / strategy state machine and the run loop live in
the job; this backend only loads weights, binds graphs, steps, and applies
the steering delta the job hands it.

Provenance of the graph code: DecodeModel below is GatedDecodeFullModel
from step3-gated-decode-vk.py with the gate/strategy parts removed --
the graph construction, the steer-leaf ADD nodes after L15/L19, the K/V
cache writeback and the GDN conv/state writeback are verbatim. What changed:
  * no `from core import ...` (the gate / steering decision lived in __init__/step);
  * set_steer() is called by the JOB before each step (the leaf used to be
    set inside step() from the latched gate state);
  * step() returns (logits, sampled) and no longer observes the gate;
  * reset() zeroes the caches/state/leaves so an arena worker can reuse
    the bound graph for the next task.
The old CLI (step3-gated-decode-vk.py) is untouched and keeps working.

Memory order (enforced): the resident prefill graph and the decode graph
each hold a full copy of the weights, so prefill() refuses to run once
prepare() has bound the decode graph. The job runs prefill() first, then
prepare(), exactly as run_task did (prefill -> construct -> bind -> feed).
The arena worker never calls prefill(): it uses the chunked-prefill path
of core.forward, which steps the prompt through decode_step.
"""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .base import (
    MEASURE_CTX_HI,
    MEASURE_CTX_LO,
    Backend,
    check_logits_finite,
    PrefillResult,
    StepResult,
)
from . import ggml_model as fm


def _cfg_get(config: Any, name: str) -> Any:
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get(name)
    return getattr(config, name, None)


# ---------------------------------------------------------------------------
# Decode graph (verbatim from step3-gated-decode-vk.py, gate removed)
# ---------------------------------------------------------------------------

def decode_full_layer_nodes(vk, gctx, B, Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
                            Wn_in, Wn_post, Wn_q, Wn_k, pos_ptr, mask_ptr,
                            Kcache, Vcache, ctx):
    """Verbatim copy of step3-gated-decode-vk.py decode_full_layer_nodes
    (L70-125). One full_attention layer at M=1 with KV cache."""
    b = vk.base
    Hn = b.ggml_mul(gctx, b.ggml_rms_norm(gctx, B, ctypes.c_float(fm.EPS)), Wn_in)
    Q2 = b.ggml_mul_mat(gctx, Aq, Hn)
    G2 = b.ggml_mul_mat(gctx, Ag, Hn)
    K2 = b.ggml_mul_mat(gctx, Ak, Hn)
    V2 = b.ggml_mul_mat(gctx, Av, Hn)
    Q3 = b.ggml_reshape_3d(gctx, Q2, fm.HEAD_DIM, fm.HEADS, 1)
    K3 = b.ggml_reshape_3d(gctx, K2, fm.HEAD_DIM, fm.KV_HEADS, 1)
    V3 = b.ggml_reshape_3d(gctx, V2, fm.HEAD_DIM, fm.KV_HEADS, 1)
    Qn = b.ggml_mul(gctx, b.ggml_rms_norm(gctx, Q3, ctypes.c_float(fm.EPS)), Wn_q)
    Kn = b.ggml_mul(gctx, b.ggml_rms_norm(gctx, K3, ctypes.c_float(fm.EPS)), Wn_k)
    Qr = fm.rope_node(vk, gctx, Qn, pos_ptr)
    Kr = fm.rope_node(vk, gctx, Kn, pos_ptr)
    Qp = b.ggml_permute(gctx, Qr, 0, 2, 1, 3)   # (256, 1, 8)
    Kp = b.ggml_permute(gctx, Kr, 0, 2, 1, 3)   # (256, 1, 2)
    Vp = b.ggml_permute(gctx, V3, 0, 2, 1, 3)   # (256, 1, 2)
    Qp = b.ggml_cont(gctx, Qp)
    Kp = b.ggml_cont(gctx, Kp)
    S_past = b.ggml_mul_mat(gctx, Kcache, Qp)    # (ctx, 1, 8); cache leaf is contiguous
    S_cur = b.ggml_mul_mat(gctx, Kp, Qp)         # (1, 1, 8)
    S = b.ggml_concat(gctx, S_past, S_cur, 0)    # (ctx+1, 1, 8)
    P = b.ggml_soft_max_ext(gctx, S, mask_ptr, fm.SCALE, 0.0)
    Vt_past = b.ggml_cont(gctx, b.ggml_transpose(gctx, Vcache))  # (ctx, 256, 2)
    Vt_cur = b.ggml_cont(gctx, b.ggml_transpose(gctx, Vp))       # (1, 256, 2)
    Vt = b.ggml_concat(gctx, Vt_past, Vt_cur, 0)  # (ctx+1, 256, 2)
    O3 = b.ggml_mul_mat(gctx, Vt, P)              # (256, 1, 8)
    O3p = b.ggml_permute(gctx, O3, 0, 2, 1, 3)
    O2 = b.ggml_cont_2d(gctx, O3p, fm.HEADS * fm.HEAD_DIM, 1)  # (2048, 1)
    Gs = b.ggml_sigmoid(gctx, G2)
    Og = b.ggml_mul(gctx, O2, Gs)
    Ao_out = b.ggml_mul_mat(gctx, Ao, Og)         # (1024, 1)
    R1 = b.ggml_add(gctx, B, Ao_out)
    H2 = b.ggml_mul(gctx, b.ggml_rms_norm(gctx, R1, ctypes.c_float(fm.EPS)), Wn_post)
    Gm = b.ggml_mul_mat(gctx, Amlpg, H2)
    Um = b.ggml_mul_mat(gctx, Amlpu, H2)
    Hm = b.ggml_swiglu_split(gctx, Gm, Um)
    Ym = b.ggml_mul_mat(gctx, Amlpd, Hm)
    Y = b.ggml_add(gctx, R1, Ym)
    nodes = {"norm_in": Hn, "q_proj": Q2, "gate_proj": G2, "k_proj": K2,
             "v_proj": V2, "q_norm": Qn, "k_norm": Kn, "rope_q": Qr,
             "rope_k": Kr, "scores_past": S_past, "scores_cur": S_cur,
             "scores": S, "softmax": P, "v_cont_past": Vt_past,
             "v_cont_cur": Vt_cur, "pv": O3, "attn_out": O2,
             "gate_sigmoid": Gs, "gated": Og, "o_proj": Ao_out,
             "resid1": R1, "norm_post": H2, "mlp_gate": Gm, "mlp_up": Um,
             "mlp_h": Hm, "mlp_out": Ym, "out": Y}
    return Y, nodes


class DecodeModel:
    """One backend/ctx/graph/buffer for the WHOLE model at M=1, ctx positions.

    Copy of step3.DecodeFullModel (via GatedDecodeFullModel) with the gate
    removed: the steer leaves are still there (one host-updatable (1024,)
    F32 leaf per steered layer, uploaded as zeros, set per step by the job
    via set_steer()), and sampled_ptrs still point at the ADD output, i.e.
    the STEERED residual -- exactly as before.
    """

    def __init__(self, vk, ALL, emb, w_final, ctx, steer_layers=(15, 19)):
        self.vk = vk
        self.b = vk.base
        self.gctx = self.b.ggml_init(fm.GgmlInitParams(256 * 1024 * 1024, None, True))
        if not self.gctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.graph = None
        self.ctx = ctx
        self.uploads = []
        self.steer_layers = tuple(steer_layers)

        def leaf2d(ne0, ne1, arr_in_out):
            p = self.b.ggml_new_tensor_2d(self.gctx, fm.GGML_F32, ne0, ne1)
            self.uploads.append((p, np.ascontiguousarray(arr_in_out.T.astype(np.float32))))
            return p

        def leaf1d(n, arr):
            p = self.b.ggml_new_tensor_1d(self.gctx, fm.GGML_F32, n)
            self.uploads.append((p, np.ascontiguousarray(arr.astype(np.float32))))
            return p

        self.emb_leaf = self.b.ggml_new_tensor_2d(self.gctx, fm.GGML_F32, fm.HIDDEN, fm.VOCAB)
        self._emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.uploads.append((self.emb_leaf, self._emb))
        self.wf_leaf = leaf1d(fm.HIDDEN, w_final)
        self.layers = []
        for li, W in enumerate(ALL):
            if fm.LAYER_TYPES[li] == "full_attention":
                L = {
                    "Aq": leaf2d(fm.HIDDEN, fm.HEADS * fm.HEAD_DIM, W["Wq_Q"]),
                    "Ag": leaf2d(fm.HIDDEN, fm.HEADS * fm.HEAD_DIM, W["Wq_G"]),
                    "Ak": leaf2d(fm.HIDDEN, fm.KV_HEADS * fm.HEAD_DIM, W["Wk"]),
                    "Av": leaf2d(fm.HIDDEN, fm.KV_HEADS * fm.HEAD_DIM, W["Wv"]),
                    "Ao": leaf2d(fm.HEADS * fm.HEAD_DIM, fm.HIDDEN, W["Wo"]),
                    "Amlpg": leaf2d(fm.HIDDEN, 3584, W["Wg"]),
                    "Amlpu": leaf2d(fm.HIDDEN, 3584, W["Wu"]),
                    "Amlpd": leaf2d(3584, fm.HIDDEN, W["Wd"]),
                    "Wn_in": leaf1d(fm.HIDDEN, W["w_in"]),
                    "Wn_post": leaf1d(fm.HIDDEN, W["w_post"]),
                    "Wn_q": leaf1d(fm.HEAD_DIM, W["w_qn"]),
                    "Wn_k": leaf1d(fm.HEAD_DIM, W["w_kn"]),
                }
                Kc = self.b.ggml_new_tensor_3d(self.gctx, fm.GGML_F32, 256, ctx, 2)
                Vc = self.b.ggml_new_tensor_3d(self.gctx, fm.GGML_F32, 256, ctx, 2)
                self.uploads.append((Kc, np.zeros((2, ctx, 256), dtype=np.float32)))
                self.uploads.append((Vc, np.zeros((2, ctx, 256), dtype=np.float32)))
                L["Kcache"] = Kc
                L["Vcache"] = Vc
            else:
                L = {
                    "Aqkv": leaf2d(fm.HIDDEN, fm.QKV_DIM, W["Wqkv"]),
                    "Az": leaf2d(fm.HIDDEN, fm.V_DIM, W["Wz"]),
                    "Aa": leaf2d(fm.HIDDEN, fm.H_HEADS, W["Wa"]),
                    "Ab": leaf2d(fm.HIDDEN, fm.H_HEADS, W["Wb"]),
                    "Aout": leaf2d(fm.V_DIM, fm.HIDDEN, W["Wout"]),
                    "Amlpg": leaf2d(fm.HIDDEN, 3584, W["Wg"]),
                    "Amlpu": leaf2d(fm.HIDDEN, 3584, W["Wu"]),
                    "Amlpd": leaf2d(3584, fm.HIDDEN, W["Wd"]),
                    "Wn_in": leaf1d(fm.HIDDEN, W["w_in"]),
                    "Wn_post": leaf1d(fm.HIDDEN, W["w_post"]),
                    "Wn_gdn": leaf1d(fm.S, W["w_gdn"]),
                    "_dt": W["dt_bias"],
                    "_ssm_a": W["ssm_a"],
                }
                p = self.b.ggml_new_tensor_2d(self.gctx, fm.GGML_F32, fm.D_CONV, fm.QKV_DIM)
                self.uploads.append((p, np.ascontiguousarray(W["Wconv"].astype(np.float32))))
                L["Aconv"] = p
                cs = self.b.ggml_new_tensor_3d(self.gctx, fm.GGML_F32, fm.D_CONV - 1, fm.QKV_DIM, 1)
                st = self.b.ggml_new_tensor_4d(self.gctx, fm.GGML_F32, fm.S, fm.S, fm.H_HEADS, 1)
                self.uploads.append((cs, np.zeros((fm.QKV_DIM, fm.D_CONV - 1), dtype=np.float32)))
                self.uploads.append((st, np.zeros((fm.H_HEADS, fm.S, fm.S), dtype=np.float32)))
                L["conv_states"] = cs
                L["state"] = st
            self.layers.append(L)
        self.weight_bytes = sum(int(a.nbytes) for _, a in self.uploads)
        self.conv_hist = {li: np.zeros((fm.QKV_DIM, fm.D_CONV - 1), dtype=np.float32)
                          for li in range(len(ALL)) if fm.LAYER_TYPES[li] == "linear_attention"}
        # Steer leaves: one host-updatable (1024,) F32 leaf per steered
        # layer, uploaded as zeros; the job sets them per step via
        # set_steer() (tensor_set, like ids_leaf/pos/mask).
        self.steer_zero = np.zeros((fm.HIDDEN,), dtype=np.float32)
        self.steer_leaf = {}
        for li in self.steer_layers:
            p = self.b.ggml_new_tensor_1d(self.gctx, fm.GGML_F32, fm.HIDDEN)
            self.uploads.append((p, self.steer_zero.copy()))
            self.steer_leaf[li] = p
        # Zero arrays for reset() (same shapes as the state uploads).
        self._kv_zero = np.zeros((2, ctx, 256), dtype=np.float32)
        self._conv_zero = np.zeros((fm.QKV_DIM, fm.D_CONV - 1), dtype=np.float32)
        self._state_zero = np.zeros((fm.H_HEADS, fm.S, fm.S), dtype=np.float32)

    def set_steer(self, layer: int, vec_or_zero: np.ndarray | None) -> None:
        arr = self.steer_zero if vec_or_zero is None else np.ascontiguousarray(
            np.asarray(vec_or_zero, dtype=np.float32))
        self.b.ggml_backend_tensor_set(
            self.steer_leaf[layer], arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)

    def bind(self):
        b = self.b
        if self.graph is not None:
            raise RuntimeError("bind() called twice")
        self.ids_leaf = b.ggml_new_tensor_1d(self.gctx, fm.GGML_I32, 1)
        self.pos = b.ggml_new_tensor_1d(self.gctx, fm.GGML_I32, 1)
        self.mask = b.ggml_new_tensor_2d(self.gctx, fm.GGML_F32, self.ctx + 1, 1)
        bind_uploads = []
        dt_leaves = {}
        for li, L in enumerate(self.layers):
            if fm.LAYER_TYPES[li] == "linear_attention":
                dt_t = b.ggml_new_tensor_2d(self.gctx, fm.GGML_F32, fm.H_HEADS, 1)
                ssm_t = b.ggml_new_tensor_2d(self.gctx, fm.GGML_F32, fm.H_HEADS, 1)
                bind_uploads.append((dt_t, fm._tiled_16xM(L["_dt"], 1)))
                bind_uploads.append((ssm_t, fm._tiled_16xM(L["_ssm_a"], 1)))
                dt_leaves[li] = (dt_t, ssm_t)
        H = b.ggml_get_rows(self.gctx, self.emb_leaf, self.ids_leaf)
        nodes_all = {"embed": H}
        sampled_ptrs = {}
        self.readbacks = {}
        for li, L in enumerate(self.layers):
            if fm.LAYER_TYPES[li] == "full_attention":
                H, nd = decode_full_layer_nodes(
                    self.vk, self.gctx, H, L["Aq"], L["Ag"], L["Ak"], L["Av"],
                    L["Ao"], L["Amlpg"], L["Amlpu"], L["Amlpd"], L["Wn_in"],
                    L["Wn_post"], L["Wn_q"], L["Wn_k"], self.pos, self.mask,
                    L["Kcache"], L["Vcache"], self.ctx)
                self.readbacks[li] = {"kr": nd["rope_k"], "v2": nd["v_proj"]}
            else:
                dt_t, ssm_t = dt_leaves[li]
                H, nd = fm.layer0_graph_nodes(
                    self.vk, self.gctx, H, L["Aqkv"], L["Az"], L["Aa"], L["Ab"],
                    L["Aconv"], L["Aout"], L["Amlpg"], L["Amlpu"], L["Amlpd"],
                    L["Wn_in"], L["Wn_post"], L["Wn_gdn"], dt_t, ssm_t,
                    L["conv_states"], L["state"], 1)
                self.readbacks[li] = {"qkv": nd["qkv"], "gdn": nd["gdn"]}
            # Steer ADD after L15/L19: the ADD output flows to the next
            # layer AND is what sampled_ptrs reads (steered residual).
            if li in self.steer_layers:
                H = b.ggml_add(self.gctx, H, self.steer_leaf[li])
                nodes_all[f"L{li}-steer"] = H
            for k, v in nd.items():
                nodes_all[f"L{li}-{k}"] = v
            if li in fm.SAMPLED:
                sampled_ptrs[li] = H
        self.H_out = H
        self.sampled_ptrs = sampled_ptrs
        Hf = b.ggml_mul(self.gctx, b.ggml_rms_norm(
            self.gctx, H, ctypes.c_float(fm.EPS)), self.wf_leaf)
        logits = b.ggml_mul_mat(self.gctx, self.emb_leaf, Hf)
        nodes_all["final_norm"] = Hf
        nodes_all["logits"] = logits
        self.logits = logits
        for name, node in nodes_all.items():
            if not self.vk.supports(node):
                raise RuntimeError(f"supports_op({name}) == false on Vulkan")
        self.n_nodes = len(nodes_all)
        graph = b.ggml_new_graph(self.gctx)
        b.ggml_build_forward_expand(graph, logits)
        t_alloc0 = time.perf_counter()
        self.buf = b.ggml_backend_alloc_ctx_tensors(self.gctx, self.vk.backend)
        self.alloc_ms = (time.perf_counter() - t_alloc0) * 1e3
        if not self.buf:
            raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
        for ptr, arr in self.uploads:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        for ptr, arr in bind_uploads:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        self.graph = graph

    def step(self, tok_id, pos):
        """One decode step: feed token tok_id at absolute position pos.

        Returns (logits (248320,), sampled {layer: (1024,)}). Caches for the
        NEXT step are written back on the host before returning.
        The job must have called set_steer() for this step already.
        """
        b = self.b
        ids = np.array([tok_id], dtype=np.int32)
        pp = np.array([pos], dtype=np.int32)
        mask = np.full((self.ctx + 1,), -np.inf, dtype=np.float32)
        mask[:pos] = 0.0
        mask[self.ctx] = 0.0
        b.ggml_backend_tensor_set(self.ids_leaf, ids.ctypes.data_as(ctypes.c_void_p), 0, ids.nbytes)
        b.ggml_backend_tensor_set(self.pos, pp.ctypes.data_as(ctypes.c_void_p), 0, pp.nbytes)
        b.ggml_backend_tensor_set(self.mask, mask.ctypes.data_as(ctypes.c_void_p), 0, mask.nbytes)
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        if status != 0:
            raise RuntimeError(f"graph_compute status {status} at pos {pos}")
        logits = np.empty((fm.VOCAB,), dtype=np.float32)
        b.ggml_backend_tensor_get(self.logits, logits.ctypes.data_as(ctypes.c_void_p), 0, logits.nbytes)
        sampled = {}
        for li, ptr in self.sampled_ptrs.items():
            s = np.empty((fm.HIDDEN,), dtype=np.float32)
            b.ggml_backend_tensor_get(ptr, s.ctypes.data_as(ctypes.c_void_p), 0, s.nbytes)
            sampled[li] = s
        for li, rb in self.readbacks.items():
            if fm.LAYER_TYPES[li] == "full_attention":
                kr = np.empty((512,), dtype=np.float32)
                b.ggml_backend_tensor_get(rb["kr"], kr.ctypes.data_as(ctypes.c_void_p), 0, kr.nbytes)
                v2 = np.empty((512,), dtype=np.float32)
                b.ggml_backend_tensor_get(rb["v2"], v2.ctypes.data_as(ctypes.c_void_p), 0, v2.nbytes)
                Kc = self.layers[li]["Kcache"]
                Vc = self.layers[li]["Vcache"]
                for h in range(2):
                    kh = np.ascontiguousarray(kr[h * 256:(h + 1) * 256])
                    vh = np.ascontiguousarray(v2[h * 256:(h + 1) * 256])
                    off = (h * self.ctx + pos) * 256 * 4
                    b.ggml_backend_tensor_set(Kc, kh.ctypes.data_as(ctypes.c_void_p), off, 1024)
                    b.ggml_backend_tensor_set(Vc, vh.ctypes.data_as(ctypes.c_void_p), off, 1024)
            else:
                qkv = np.empty((6144,), dtype=np.float32)
                b.ggml_backend_tensor_get(rb["qkv"], qkv.ctypes.data_as(ctypes.c_void_p), 0, qkv.nbytes)
                state = np.empty((262144,), dtype=np.float32)
                b.ggml_backend_tensor_get(rb["gdn"], state.ctypes.data_as(ctypes.c_void_p),
                                          8192, state.nbytes)
                hist = self.conv_hist[li]
                hist[:, 0] = hist[:, 1]
                hist[:, 1] = hist[:, 2]
                hist[:, 2] = qkv
                L = self.layers[li]
                b.ggml_backend_tensor_set(L["conv_states"], hist.ctypes.data_as(ctypes.c_void_p),
                                          0, hist.nbytes)
                b.ggml_backend_tensor_set(L["state"], state.ctypes.data_as(ctypes.c_void_p),
                                          0, state.nbytes)
        return logits, sampled

    def reset(self) -> None:
        """Zero the caches / GDN state / steer leaves for the next task."""
        b = self.b
        for li, L in enumerate(self.layers):
            if fm.LAYER_TYPES[li] == "full_attention":
                for key in ("Kcache", "Vcache"):
                    ptr = L[key]
                    b.ggml_backend_tensor_set(ptr, self._kv_zero.ctypes.data_as(ctypes.c_void_p),
                                              0, self._kv_zero.nbytes)
            else:
                b.ggml_backend_tensor_set(L["conv_states"],
                                          self._conv_zero.ctypes.data_as(ctypes.c_void_p),
                                          0, self._conv_zero.nbytes)
                b.ggml_backend_tensor_set(L["state"],
                                          self._state_zero.ctypes.data_as(ctypes.c_void_p),
                                          0, self._state_zero.nbytes)
                self.conv_hist[li][:] = 0.0
        for li in self.steer_layers:
            b.ggml_backend_tensor_set(self.steer_leaf[li],
                                      self.steer_zero.ctypes.data_as(ctypes.c_void_p),
                                      0, self.steer_zero.nbytes)

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.gctx:
            self.b.ggml_free(self.gctx)
            self.gctx = None


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

class VulkanBackend(Backend):
    """RX 590 ggml-Vulkan backend (name 'vulkan')."""

    name = "vulkan"

    def __init__(self):
        self._fm = None
        self._vk = None
        self._ALL = None
        self._emb = None
        self._w_final = None
        self._dec: DecodeModel | None = None
        self._ctx: int | None = None
        self._pending_steer: dict[int, np.ndarray | None] = {}
        self._weights_bytes: int | None = None
        self._kv_bytes_per_token: int | None = None

    # -- lifecycle ----------------------------------------------------------
    def load(self, model_dir: Path | str, config: Any = None) -> None:
        self._fm = fm
        ggml_bin = _cfg_get(config, "GGML_BIN_DIR")
        if ggml_bin:
            fm.BIN_DIR = str(ggml_bin)
        fm.MODEL_DIR = str(model_dir)
        self._vk = fm.GgmlVk()
        self.sampled_layers = tuple(fm.SAMPLED)
        self.hidden_size = fm.HIDDEN
        self.vocab_size = fm.VOCAB
        ALL, emb, w_final, layer_types, text_params = fm.load_all_weights()
        fm.LAYER_TYPES = layer_types
        self._ALL, self._emb, self._w_final = ALL, emb, w_final
        # Phase 6c: weight bytes are the loaded F32 text weights
        # (text_params is asserted == 752393024 inside load_all_weights).
        # DecodeModel.weight_bytes must NOT be used here: it also counts
        # the KV cache (ctx-dependent) and the fixed DeltaNet state.
        self._weights_bytes = int(text_params) * 4
        n_full = sum(1 for t in layer_types if t == "full_attention")
        self._kv_bytes_per_token = 2 * n_full * fm.KV_HEADS * fm.HEAD_DIM * 4
        print(f"[vulkan] {self._vk.device_desc} free_MiB={self._vk.free_mib()[0]:.0f} "
              f"ggml={self._vk.ggml_version} text_params={text_params}", flush=True)
        print("[vulkan] weights_bytes=%d kv_bytes_per_token=%d" % (self._weights_bytes, self._kv_bytes_per_token), flush=True)

    @property
    def prepared_ctx(self) -> int | None:
        return self._ctx if self._dec is not None else None

    @property
    def kv_bytes_per_token(self):
        if self._kv_bytes_per_token is None:
            raise RuntimeError("kv_bytes_per_token before load()")
        return self._kv_bytes_per_token

    @property
    def weights_bytes(self):
        if self._weights_bytes is None:
            raise RuntimeError("weights_bytes before load()")
        return self._weights_bytes

    def free_excluding_weights_bytes(self):
        # Phase 6d, Q2: weights are host RAM until bind, so the
        # formula's free (defined as excluding weights) is free
        # minus weights. After the Step 7 load/prepare split the
        # weights are resident from load() and this subtraction
        # disappears; the formula does not change.
        free_mib, _total_mib = self.free_mib()
        return int(free_mib * 1048576) - int(self.weights_bytes)

    def measure_effective_bytes_per_token(self, ctx_lo=MEASURE_CTX_LO, ctx_hi=MEASURE_CTX_HI):
        # Differential measurement (Phase 6d, Q3): bind at two ctx
        # values and read free after each. The fixed arena part
        # (weights) cancels in the difference; the slope is KV +
        # intermediates per token. Each probe bind is unprepared
        # again so the worker rebinds at the configured ctx
        # afterwards (a 20000 arena left bound would waste about
        # 850 MB VRAM).
        if self._vk is None:
            raise RuntimeError("measure before load()")
        if int(ctx_hi) <= int(ctx_lo):
            raise ValueError("measure needs ctx_hi > ctx_lo")
        try:
            self.prepare(int(ctx_lo))
            free_lo_mib, _ = self.free_mib()
        finally:
            self.unprepare()
        try:
            self.prepare(int(ctx_hi))
            free_hi_mib, _ = self.free_mib()
        finally:
            self.unprepare()
        free_lo = int(free_lo_mib * 1048576)
        free_hi = int(free_hi_mib * 1048576)
        rate = (free_lo - free_hi) // (int(ctx_hi) - int(ctx_lo))
        kv = int(self.kv_bytes_per_token)
        print(f"[vulkan] effective bytes/token: free_lo={free_lo} free_hi={free_hi} rate={rate} kv={kv}", flush=True)
        if rate <= 0 or rate < kv:
            raise RuntimeError(f"implausible measured rate {rate} (kv {kv}); refusing to use it")
        return int(rate)

    def probe_max_single_alloc_bytes(self, rounds=10):
        # Bisect the largest single ggml tensor allocation (same method
        # as probes/vram-arena-probe.py: one F32 tensor, graph, alloc).
        # hi is capped at the backend max_buffer_size, so attempts stay
        # under the cap and fail with NULL instead of a C++ throw.
        if self._vk is None:
            raise RuntimeError("probe before load()")
        free_mib, _total_mib = self.free_mib()
        cap = int(os.environ.get("GGML_VK_FORCE_MAX_BUFFER_SIZE", str(2 * 1024 * 1024 * 1024)))
        hi = min(int(free_mib * 1048576), cap)
        lo = 0
        best = 0
        vk = self._vk
        for _round in range(int(rounds)):
            mid = (lo + hi) // 2
            mid = (mid // 4) * 4
            if mid <= 0:
                break
            gctx = None
            buf = None
            ok = False
            try:
                gctx = vk.base.ggml_init(fm.GgmlInitParams(16 * 1024 * 1024, None, True))
                if not gctx:
                    raise RuntimeError("ggml_init returned NULL")
                tensor = vk.base.ggml_new_tensor_1d(gctx, fm.GGML_F32, mid // 4)
                if not tensor:
                    raise RuntimeError("ggml_new_tensor_1d returned NULL")
                graph = vk.base.ggml_new_graph(gctx)
                vk.base.ggml_build_forward_expand(graph, tensor)
                buf = vk.base.ggml_backend_alloc_ctx_tensors(gctx, vk.backend)
                if not buf:
                    raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
                ok = True
            except Exception:
                ok = False
            finally:
                try:
                    if buf and vk._buffer_free is not None:
                        vk._buffer_free(buf)
                except Exception:
                    pass
                try:
                    if gctx:
                        vk.base.ggml_free(gctx)
                except Exception:
                    pass
            if ok:
                best = mid
                lo = mid + 4
            else:
                hi = mid - 4
        return int(best)

    def prefill(self, prompt_ids: list[int]) -> PrefillResult:
        """Resident full-prompt forward (fm.ResidentFullModel).

        Must run BEFORE prepare(): the resident graph and the decode graph
        each hold a full copy of the weights, so they must never be alive
        at the same time on the 590. The chunked-prefill path (core.forward)
        does not call this -- it steps the prompt through decode_step.
        """
        if self._dec is not None:
            raise RuntimeError(
                "vulkan prefill() after prepare(): the resident graph and "
                "the decode graph each hold the weights -- run prefill "
                "before prepare, or use chunked prefill (core.forward).")
        fm = self._fm
        t0 = time.perf_counter()
        res = fm.ResidentFullModel(self._vk, self._ALL, self._emb, self._w_final)
        res.bind(len(prompt_ids))
        print(f"[prefill] bind_ms={(time.perf_counter() - t0) * 1e3:.0f} nodes={res.n_nodes} "
              f"weight_MiB={res.weight_bytes / 1048576:.1f}", flush=True)
        _, logits, sampled = res.run(list(prompt_ids))
        print(f"[prefill] run done in {(time.perf_counter() - t0):.1f}s total; "
              f"last_top1={int(logits[-1].argmax())}", flush=True)
        res.close()
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        return PrefillResult(logits=logits,
                             sampled={li: np.ascontiguousarray(s, dtype=np.float32)
                                      for li, s in sampled.items()},
                             logits_last=np.ascontiguousarray(logits[-1]))

    def prepare(self, ctx: int) -> None:
        # A failed bind leaves _dec set with _ctx None: the next
        # prepare() must rebind, not compare against None (6c degrade).
        if self._dec is not None and self._ctx is not None and int(ctx) <= self._ctx:
            # Arena reuse: already bound at a sufficient ctx.
            return
        if self._dec is not None:
            # Larger ctx needed: rebind (close + rebuild).
            self._dec.close()
            self._dec = None
        t0 = time.perf_counter()
        self._dec = DecodeModel(self._vk, self._ALL, self._emb, self._w_final,
                                int(ctx), steer_layers=self.steer_layers)
        self._dec.bind()
        self._ctx = int(ctx)
        # Apply any deltas stashed by set_steer() before prepare().
        for li, vec in self._pending_steer.items():
            self._dec.set_steer(li, vec)
        self._pending_steer = {}
        free1, _ = self._vk.free_mib()
        print(f"[decode] bind_ms={(time.perf_counter() - t0) * 1e3:.0f} alloc_ms={self._dec.alloc_ms:.0f} "
              f"nodes={self._dec.n_nodes} weight_MiB={self._dec.weight_bytes / 1048576:.1f} "
              f"free_after={free1:.0f}", flush=True)

    def decode_step(self, tok_id: int, pos: int) -> StepResult:
        if self._dec is None:
            raise RuntimeError("decode_step() before prepare()")
        logits, sampled = self._dec.step(int(tok_id), int(pos))
        # Logits finiteness (Vulkan NaN fix, 2026-11-29): a non-finite
        # logit means the forward itself broke -- fail loudly here
        # instead of silently completing with garbage tokens.
        check_logits_finite(logits, backend_name=self.name,
                            tok_id=int(tok_id), pos=int(pos))
        # Gate input on the 590 is the STEERED h19 (sampled pointer sits
        # after the steer ADD node) -- see backends/base.py.
        return StepResult(logits=logits, sampled=sampled,
                          gate_h19=sampled.get(self.gate_layer))

    def set_steer(self, layer: int, vec_or_zero: np.ndarray | None) -> None:
        if layer not in self.steer_layers:
            raise ValueError(f"layer {layer} is not a steer layer {self.steer_layers}")
        if self._dec is None:
            # Stash until prepare() binds the graph (lets the job set the
            # always-mode delta before prefill, uniformly with torch).
            self._pending_steer[layer] = None if vec_or_zero is None else np.ascontiguousarray(
                np.asarray(vec_or_zero, dtype=np.float32))
            return
        self._dec.set_steer(layer, vec_or_zero)

    def reset(self) -> None:
        if self._dec is None:
            raise RuntimeError("reset() before prepare()")
        self._dec.reset()
        self._pending_steer = {}

    def unprepare(self) -> None:
        if self._dec is not None:
            self._dec.close()
            self._dec = None
        self._ctx = None
        self._pending_steer = {}

    def close(self) -> None:
        if self._dec is not None:
            self._dec.close()
            self._dec = None
        # The GgmlVk backend itself is process-lifetime (as in the old
        # scripts, which just exited); the graphs above hold the memory
        # that matters and are freed here.

    def free_mib(self) -> tuple[float, float]:
        return self._vk.free_mib()
