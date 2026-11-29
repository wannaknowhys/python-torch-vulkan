# full-model-vk.py -- Step 2: Qwen3.5-0.8B WHOLE model forward on RX 590 Vulkan,
# one resident graph: embedding (GET_ROWS) -> 24 layers (18 GDN + 6 full) ->
# final RMSNorm -> lm_head (tied embed weight), prefill. Step 3 adds greedy
# decode on top of this graph (T=1 GDN state / conv history writeback is NOT
# in this file).
#
# Wiring authority (do NOT re-derive; verified M9/M13, PROGRESS.md §9):
#   (1) transformers modeling_qwen3_5.py (CUDA通路 / HF Python): Qwen3_5Attention
#       (:770-815), Qwen3_5DecoderLayer (:869-909), Qwen3_5RMSNorm (:835-849,
#       zero-centered (1+w)), Qwen3_5GatedDeltaNet (:547-656) +
#       torch_recurrent_gated_delta_rule (:429-493) + Qwen3_5RMSNormGated
#       (:204-220, raw weight, NO +1); eager_attention_forward (:717-739).
#   (2) llama.cpp O:\llama.cpp\src\models\qwen35.cpp build_layer_attn /
#       build_layer_attn_linear (:339-471) + delta-net-base.cpp build_conv_state
#       (:449) + build_delta_net_fused (:373).
#   (3) ggml ops (O:\llama.cpp\ggml\src\ggml.c + ggml.h): get_rows returns
#       [n_embd, n_rows]; mul_mat(A,B) = A @ B.T; RMSNorm F32 only.
#
# Step 2 weight decision (decided BEFORE building, numbers from probe_step2.py):
#   F32 ALL weights. Text model = 752,393,024 params (safetensors total
#   873,438,784 includes a ~121M-param vision tower that is NOT part of the
#   text model; per-layer totals verified: GDN layer 21,555,360, full layer
#   18,352,640; embed 254,279,680, tied lm_head = same leaf, no copy).
#   F32 text weights = 3,009,572,096 B = 2.80 GiB. Activations at T=336 are
#   estimated ~1.9 GiB (logits alone 336*248320*4 = 334 MB), total buffer
#   ~4.7 GiB < free 7,368 MiB. Allocation: ggml_backend_alloc_ctx_tensors
#   SPLITS into multiple buffers automatically when the running total exceeds
#   the buft max_size (ggml-alloc.c:1168 ggml_backend_alloc_ctx_tensors_from_
#   buft_impl; Vulkan buft max_size = suballocation_block_size <= 2 GiB
#   default), so the TOTAL is not capped by one buffer. The binding caps are
#   PER TENSOR: ggml_vk_create_buffer throws if one buffer > max_buffer_size
#   (2 GiB default; ggml-vulkan.cpp:3414) and supports_op rejects any op with
#   a src/dst tensor > max_buffer_size (:18059). Largest single tensor here is
#   the embed leaf, 254,279,680*4 = 1,017,118,720 B = 0.95 GiB < 2 GiB; logits
#   0.31 GiB. No GGML_VK_FORCE_MAX_BUFFER_SIZE needed. F16 weights were
#   REJECTED for Step 2 (not for VRAM -- they would fit easily -- but for
#   validity): F16 is validated only for MLP/linear mul_mat (M5/M7); GDN
#   projections, the ssm_conv kernel, get_rows(F16) and lm_head(F16) are
#   unvalidated combinations, and introducing them across ~700 nodes at once
#   would confound any error with the wiring. F32 is the validated path for
#   BOTH layer types (M9 5.07e-04, M13 7.39e-06 vs tol 2e-03). F16 stays the
#   documented fallback if F32 bind OOMs -- that would be a fork to report,
#   not a silent rotation.
#   Whole-model tol TOL_MODEL = 1e-02 for hidden/logits/sampled (pre-registered):
#   24 layers accumulate the single-layer 2e-03-tol errors; M9's BF16-vs-F32
#   floor is already ~1e-02 at ONE layer, so 1e-02 F32-vs-F32 sits at the
#   BF16 noise floor, not above it. Every check ALSO prints max_abs vs 2e-03
#   for the record. Last-position Top-1 agreement is a separate hard gate.
#
# Reference: torch CPU, same F32 weights, M9/M13 layer refs chained verbatim.
# No P100 model run, no CUDA. Inputs: random token ids (T=8/32) + the golden
# prompt ids (T=336, golden_prompt_ids.json).
#
# Step 7 split (2026-11-29): this file is now the FACADE. The model
# pieces moved to sibling modules (see p7-apply/SPLIT-DESIGN.md):
#   ggml_constants.py (model constants/paths), ggml_ctypes.py (GgmlVk),
#   ggml_rope.py (rope_node), ggml_weights.py (load_all_weights),
#   ggml_graph.py (layer graph nodes, Graph), ggml_ref.py (torch ref).
# Everything is re-exported below, so `from . import ggml_model as fm`
# keeps working unchanged. LAYER_TYPES stays here: it is mutable
# shared state, assigned by VulkanBackend.load() and by main().

import ctypes
import json
import os
import statistics
import subprocess
import sys
import time

# The standalone probe is run as a module from the repo root:
#   python -m backends.ggml_model
# (Running the file directly as `python backends/ggml_model.py` sets
# __package__ to None and breaks the relative imports below. The
# path bootstrap that used to paper over that is gone -- rule 5
# forbids it here, and -m is the standard invocation.)

import numpy as np
import torch
from safetensors import safe_open

from .ggml_constants import (
    BIN_DIR,
    D_CONV,
    EPS,
    GGML_F32,
    GGML_I32,
    GGML_ROPE_TYPE_NEOX,
    H_HEADS,
    HEAD_DIM,
    HEADS,
    HIDDEN,
    KV_HEADS,
    MODEL_DIR,
    N_LAYERS,
    QKV_DIM,
    REPO_ROOT,
    ROT_DIM,
    ROPE_N_CTX_ORIG,
    ROPE_THETA,
    S,
    SAFETENSORS,
    SAMPLED,
    SCALE,
    TOL_MODEL,
    TOL_SINGLE,
    V_DIM,
    VENV_PY,
    VOCAB,
)
from .ggml_ctypes import GgmlInitParams, GgmlVk
from .ggml_graph import Graph, _tiled_16xM, layer0_graph_nodes, layer_graph_nodes, mm_leaf
from .ggml_ref import (
    _gdn_recurrent_torch,
    _l2norm_torch,
    _rmsnorm_torch,
    _rope_cos_sin,
    _rope_torch,
    _rotate_half,
    ref_full_model,
    ref_layer,
    ref_layer0,
)
from .ggml_rope import causal_mask_np, rope_node
from .ggml_weights import (
    FULL_EXPECTED,
    FULL_NAMES,
    GDN_EXPECTED,
    GDN_NAMES,
    load_all_weights,
    torch_weights_full,
    torch_weights_gdn,
)

__all__ = [
    "BIN_DIR",
    "D_CONV",
    "EPS",
    "FULL_EXPECTED",
    "FULL_NAMES",
    "GDN_EXPECTED",
    "GDN_NAMES",
    "GGML_F32",
    "GGML_I32",
    "GGML_ROPE_TYPE_NEOX",
    "GgmlInitParams",
    "GgmlVk",
    "Graph",
    "HEADS",
    "HEAD_DIM",
    "HIDDEN",
    "H_HEADS",
    "KV_HEADS",
    "MODEL_DIR",
    "N_LAYERS",
    "QKV_DIM",
    "REPO_ROOT",
    "ROPE_N_CTX_ORIG",
    "ROPE_THETA",
    "ROT_DIM",
    "S",
    "SAFETENSORS",
    "SAMPLED",
    "SCALE",
    "TOL_MODEL",
    "TOL_SINGLE",
    "VENV_PY",
    "VOCAB",
    "WeightStore",
    "V_DIM",
    "_gdn_recurrent_torch",
    "_l2norm_torch",
    "_rmsnorm_torch",
    "_rope_cos_sin",
    "_rope_torch",
    "_rotate_half",
    "_tiled_16xM",
    "causal_mask_np",
    "layer0_graph_nodes",
    "layer_graph_nodes",
    "load_all_weights",
    "mm_leaf",
    "ref_full_model",
    "ref_layer",
    "ref_layer0",
    "rope_node",
    "torch_weights_full",
    "torch_weights_gdn",
]


LAYER_TYPES = None  # filled from config.json in main()


# ---------------- resident whole model (one ctx / graph / buffer) ----------------

class WeightStore:
    """Persistent resident VRAM segment for the model weights (Step 7).

    Owns one ggml ctx holding ONLY the weight leaves (emb, w_final, and the
    per-layer weight leaves). Created at VulkanBackend.load() and bound once
    (alloc + upload), so the weights are resident from load() to close().
    DecodeModel and ResidentFullModel take the store and build their graphs
    in their own ctx, referencing these leaves -- the weights are never
    duplicated and never re-uploaded. This is the standard llama.cpp
    pattern (model tensors in one ctx, compute graphs in another).
    """

    def __init__(self, vk, ALL, emb, w_final):
        self.vk = vk
        self.b = vk.base
        self.gctx = self.b.ggml_init(GgmlInitParams(256 * 1024 * 1024, None, True))
        if not self.gctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.uploads = []  # (ptr, array), uploaded once in bind()

        def leaf2d(ne0, ne1, arr_in_out):
            # Weight leaf ne=[K, N], data W.T (M6/M9 convention).
            p = self.b.ggml_new_tensor_2d(self.gctx, GGML_F32, ne0, ne1)
            self.uploads.append(
                (p, np.ascontiguousarray(arr_in_out.T.astype(np.float32))))
            return p

        def leaf1d(n, arr):
            p = self.b.ggml_new_tensor_1d(self.gctx, GGML_F32, n)
            self.uploads.append(
                (p, np.ascontiguousarray(arr.astype(np.float32))))
            return p

        self.emb_leaf = self.b.ggml_new_tensor_2d(
            self.gctx, GGML_F32, HIDDEN, VOCAB)
        self._emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.uploads.append((self.emb_leaf, self._emb))
        self.wf_leaf = leaf1d(HIDDEN, w_final)

        self.layers = []
        for li, W in enumerate(ALL):
            if LAYER_TYPES[li] == "full_attention":
                L = {
                    "Aq": leaf2d(HIDDEN, HEADS * HEAD_DIM, W["Wq_Q"]),
                    "Ag": leaf2d(HIDDEN, HEADS * HEAD_DIM, W["Wq_G"]),
                    "Ak": leaf2d(HIDDEN, KV_HEADS * HEAD_DIM, W["Wk"]),
                    "Av": leaf2d(HIDDEN, KV_HEADS * HEAD_DIM, W["Wv"]),
                    "Ao": leaf2d(HEADS * HEAD_DIM, HIDDEN, W["Wo"]),
                    "Amlpg": leaf2d(HIDDEN, 3584, W["Wg"]),
                    "Amlpu": leaf2d(HIDDEN, 3584, W["Wu"]),
                    "Amlpd": leaf2d(3584, HIDDEN, W["Wd"]),
                    "Wn_in": leaf1d(HIDDEN, W["w_in"]),
                    "Wn_post": leaf1d(HIDDEN, W["w_post"]),
                    "Wn_q": leaf1d(HEAD_DIM, W["w_qn"]),
                    "Wn_k": leaf1d(HEAD_DIM, W["w_kn"]),
                }
            else:
                L = {
                    "Aqkv": leaf2d(HIDDEN, QKV_DIM, W["Wqkv"]),
                    "Az": leaf2d(HIDDEN, V_DIM, W["Wz"]),
                    "Aa": leaf2d(HIDDEN, H_HEADS, W["Wa"]),
                    "Ab": leaf2d(HIDDEN, H_HEADS, W["Wb"]),
                    "Aout": leaf2d(V_DIM, HIDDEN, W["Wout"]),
                    "Amlpg": leaf2d(HIDDEN, 3584, W["Wg"]),
                    "Amlpu": leaf2d(HIDDEN, 3584, W["Wu"]),
                    "Amlpd": leaf2d(3584, HIDDEN, W["Wd"]),
                    "Wn_in": leaf1d(HIDDEN, W["w_in"]),
                    "Wn_post": leaf1d(HIDDEN, W["w_post"]),
                    "Wn_gdn": leaf1d(S, W["w_gdn"]),
                    "_dt": W["dt_bias"],
                    "_ssm_a": W["ssm_a"],
                }
                # conv kernel leaf: ne=[4, 6144], data (6144, 4) as-is (M13).
                p = self.b.ggml_new_tensor_2d(self.gctx, GGML_F32, D_CONV, QKV_DIM)
                self.uploads.append(
                    (p, np.ascontiguousarray(W["Wconv"].astype(np.float32))))
                L["Aconv"] = p
            self.layers.append(L)
        self.weight_bytes = sum(int(a.nbytes) for _, a in self.uploads)
        # dt_bias / ssm_a are weights too, but they are NOT store leaves:
        # they are tiled per-M at bind time (_tiled_16xM) into dt_t/ssm_t
        # leaves, so they stay as host numpy here. weight_bytes counts only
        # the uploaded leaves; weight_bytes + dt_ssm_bytes == text_params*4.
        self.dt_ssm_bytes = sum(
            int(L["_dt"].nbytes) + int(L["_ssm_a"].nbytes)
            for L in self.layers if "_dt" in L
        )

    def bind(self):
        """Allocate the weight buffer and upload the weights (once)."""
        if self.buf is not None:
            raise RuntimeError("WeightStore.bind() called twice")
        self.buf = self.b.ggml_backend_alloc_ctx_tensors(self.gctx, self.vk.backend)
        if not self.buf:
            raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
        for ptr, arr in self.uploads:
            self.b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                           0, arr.nbytes)

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.gctx:
            self.b.ggml_free(self.gctx)
            self.gctx = None


class ResidentFullModel:
    """One backend/ctx/graph/buffer for the WHOLE model at one fixed T.
    Weight leaves come from the shared WeightStore (Step 7) -- this
    graph references them, it does not duplicate them. The embed leaf
    is shared by get_rows and lm_head (tied weights, one copy).
    pos/mask leaves are shared by all 6 full layers; conv_states/state0 zero
    leaves are shared by all 18 GDN layers. Per-call only the token ids are
    swapped (tensor_set on the ids leaf)."""

    def __init__(self, vk, store):
        self.vk = vk
        self.b = vk.base
        self.ctx = self.b.ggml_init(GgmlInitParams(256 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.graph = None
        self.M = None
        self.uploads = []  # (ptr, array), M-independent, uploaded in bind()
        # Weight leaves come from the shared WeightStore (Step 7): this
        # graph references them, it does not duplicate them. Only the
        # zero state leaves live in this ctx.
        self.emb_leaf = store.emb_leaf
        self.wf_leaf = store.wf_leaf
        self.layers = [dict(W) for W in store.layers]
        self.weight_bytes = store.weight_bytes
        self.conv_states = self.b.ggml_new_tensor_3d(
            self.ctx, GGML_F32, D_CONV - 1, QKV_DIM, 1)
        self._conv_states = np.zeros((QKV_DIM, D_CONV - 1), dtype=np.float32)
        self.uploads.append((self.conv_states, self._conv_states))
        self.state0 = self.b.ggml_new_tensor_4d(
            self.ctx, GGML_F32, S, S, H_HEADS, 1)
        self._state0 = np.zeros((H_HEADS, S, S), dtype=np.float32)
        self.uploads.append((self.state0, self._state0))

    def bind(self, M):
        b = self.b
        if self.graph is not None:
            raise RuntimeError("bind() called twice on one ResidentFullModel; "
                               "make one instance per seq length")
        self.M = M
        self.ids_leaf = b.ggml_new_tensor_1d(self.ctx, GGML_I32, M)
        self.pos = b.ggml_new_tensor_1d(self.ctx, GGML_I32, M)
        self._pos = np.arange(M, dtype=np.int32)
        self.mask = b.ggml_new_tensor_2d(self.ctx, GGML_F32, M, M)
        self._mask = causal_mask_np(M)
        bind_uploads = [(self.pos, self._pos), (self.mask, self._mask)]
        dt_leaves = {}
        for li, L in enumerate(self.layers):
            if LAYER_TYPES[li] == "linear_attention":
                dt_t = b.ggml_new_tensor_2d(self.ctx, GGML_F32, H_HEADS, M)
                ssm_t = b.ggml_new_tensor_2d(self.ctx, GGML_F32, H_HEADS, M)
                bind_uploads.append((dt_t, _tiled_16xM(L["_dt"], M)))
                bind_uploads.append((ssm_t, _tiled_16xM(L["_ssm_a"], M)))
                dt_leaves[li] = (dt_t, ssm_t)
        H = b.ggml_get_rows(self.ctx, self.emb_leaf, self.ids_leaf)
        nodes_all = {"embed": H}
        sampled_ptrs = {}
        for li, L in enumerate(self.layers):
            if LAYER_TYPES[li] == "full_attention":
                H, nd = layer_graph_nodes(
                    self.vk, self.ctx, H, L["Aq"], L["Ag"], L["Ak"], L["Av"],
                    L["Ao"], L["Amlpg"], L["Amlpu"], L["Amlpd"], L["Wn_in"],
                    L["Wn_post"], L["Wn_q"], L["Wn_k"], self.pos, self.mask, M)
            else:
                dt_t, ssm_t = dt_leaves[li]
                H, nd = layer0_graph_nodes(
                    self.vk, self.ctx, H, L["Aqkv"], L["Az"], L["Aa"], L["Ab"],
                    L["Aconv"], L["Aout"], L["Amlpg"], L["Amlpu"], L["Amlpd"],
                    L["Wn_in"], L["Wn_post"], L["Wn_gdn"], dt_t, ssm_t,
                    self.conv_states, self.state0, M)
            for k, v in nd.items():
                nodes_all[f"L{li}-{k}"] = v
            if li in SAMPLED:
                sampled_ptrs[li] = H
        self.H_out = H
        self.sampled_ptrs = sampled_ptrs
        Hf = b.ggml_mul(self.ctx, b.ggml_rms_norm(
            self.ctx, H, ctypes.c_float(EPS)), self.wf_leaf)
        logits = b.ggml_mul_mat(self.ctx, self.emb_leaf, Hf)
        nodes_all["final_norm"] = Hf
        nodes_all["logits"] = logits
        self.logits = logits
        for name, node in nodes_all.items():
            if not self.vk.supports(node):
                raise RuntimeError(f"supports_op({name}) == false on Vulkan")
        self.n_nodes = len(nodes_all)
        graph = b.ggml_new_graph(self.ctx)
        b.ggml_build_forward_expand(graph, logits)
        t_alloc0 = time.perf_counter()
        self.buf = b.ggml_backend_alloc_ctx_tensors(self.ctx, self.vk.backend)
        self.alloc_ms = (time.perf_counter() - t_alloc0) * 1e3
        if not self.buf:
            raise RuntimeError("ggml_backend_alloc_ctx_tensors returned NULL")
        for ptr, arr in self.uploads:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        for ptr, arr in bind_uploads:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        self.graph = graph

    def run(self, ids):
        b = self.b
        arr = np.ascontiguousarray(np.array(ids, dtype=np.int32))
        if arr.shape != (self.M,):
            raise ValueError(f"run: ids shape {arr.shape} != ({self.M},)")
        b.ggml_backend_tensor_set(
            self.ids_leaf, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        if status != 0:
            raise RuntimeError(f"graph_compute status {status}")
        H = np.empty((self.M, HIDDEN), dtype=np.float32)
        b.ggml_backend_tensor_get(
            self.H_out, H.ctypes.data_as(ctypes.c_void_p), 0, H.nbytes)
        logits = np.empty((self.M, VOCAB), dtype=np.float32)
        b.ggml_backend_tensor_get(
            self.logits, logits.ctypes.data_as(ctypes.c_void_p), 0, logits.nbytes)
        sampled = {}
        for li, ptr in self.sampled_ptrs.items():
            s = np.empty((self.M, HIDDEN), dtype=np.float32)
            b.ggml_backend_tensor_get(
                ptr, s.ctypes.data_as(ctypes.c_void_p), 0, s.nbytes)
            sampled[li] = s
        return H, logits, sampled

    def run_stages(self, ids):
        b = self.b
        arr = np.ascontiguousarray(np.array(ids, dtype=np.int32))
        t0 = time.perf_counter()
        b.ggml_backend_tensor_set(
            self.ids_leaf, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        t1 = time.perf_counter()
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        t2 = time.perf_counter()
        if status != 0:
            raise RuntimeError(f"graph_compute status {status}")
        H, logits, sampled = self._get_all()
        t3 = time.perf_counter()
        return (H, logits, sampled), ((t1 - t0) * 1e3, (t2 - t1) * 1e3,
                                      (t3 - t2) * 1e3)

    def _get_all(self):
        b = self.b
        H = np.empty((self.M, HIDDEN), dtype=np.float32)
        b.ggml_backend_tensor_get(
            self.H_out, H.ctypes.data_as(ctypes.c_void_p), 0, H.nbytes)
        logits = np.empty((self.M, VOCAB), dtype=np.float32)
        b.ggml_backend_tensor_get(
            self.logits, logits.ctypes.data_as(ctypes.c_void_p), 0, logits.nbytes)
        sampled = {}
        for li, ptr in self.sampled_ptrs.items():
            s = np.empty((self.M, HIDDEN), dtype=np.float32)
            b.ggml_backend_tensor_get(
                ptr, s.ctypes.data_as(ctypes.c_void_p), 0, s.nbytes)
            sampled[li] = s
        return H, logits, sampled

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.ctx:
            self.b.ggml_free(self.ctx)
            self.ctx = None


# ---------------- probe: get_rows + final norm + lm_head (subprocess) ----------------

def probe_embed_lm(vk):
    """Rebuild T=8 graph: get_rows(embed, ids) -> rms_norm*(1+w_final) ->
    mul_mat(embed, .) -- validates the two NEW Step-2 pieces (get_rows and the
    shared embed leaf as lm_head) before the resident whole model is built.
    Loads ONLY embed + final norm (fast)."""
    path = os.path.join(MODEL_DIR, SAFETENSORS)
    with safe_open(path, framework="pt") as h:
        emb = np.ascontiguousarray(
            h.get_tensor("model.language_model.embed_tokens.weight").float().numpy())
        w_final = 1.0 + h.get_tensor(
            "model.language_model.norm.weight").float().numpy()
    rng = np.random.default_rng(1234)
    ids = rng.integers(0, VOCAB, size=8).astype(np.int32)
    emb_t = torch.from_numpy(emb)
    w_final_t = torch.from_numpy(w_final)
    E_ref = emb_t[torch.tensor(ids, dtype=torch.long)]
    Hf_ref = _rmsnorm_torch(E_ref, w_final_t)
    L_ref = (Hf_ref @ emb_t.T).numpy()
    with Graph(vk) as g:
        E_leaf = g.t2d(GGML_F32, HIDDEN, VOCAB, emb)
        ids_leaf = g.t1d(GGML_I32, 8, ids)
        wf_leaf = g.t1d(GGML_F32, HIDDEN, w_final)
        E_out = g.b.ggml_get_rows(g.ctx, E_leaf, ids_leaf)
        if not vk.supports(E_out):
            print("[probe-embed_lm] supports_op(get_rows)==false pass=False")
            return 1
        Hf = g.b.ggml_mul(g.ctx, g.b.ggml_rms_norm(
            g.ctx, E_out, ctypes.c_float(EPS)), wf_leaf)
        L = g.b.ggml_mul_mat(g.ctx, E_leaf, Hf)
        if not vk.supports(L):
            print("[probe-embed_lm] supports_op(lm_head mul_mat)==false pass=False")
            return 1
        out = g.run(L, (8, VOCAB), np.float32)
    ok = check("probe-embed_lm", out, L_ref, TOL_SINGLE, True, None,
               "get_rows + final norm + lm_head (shared embed leaf), T=8")
    return 0 if ok else 1


def run_probe_subprocess(probe_name):
    env = dict(os.environ)
    env["FULL_PROBE"] = probe_name
    try:
        r = subprocess.run([sys.executable, "-m", "backends.ggml_model"],
                           env=env, capture_output=True, text=True, timeout=900,
                           cwd=REPO_ROOT)
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:])
        print(f"[probe-subprocess {probe_name}] returncode={r.returncode} tail: {tail}")
        return r.returncode == 0 and "pass=True" in r.stdout
    except Exception as e:
        print(f"[probe-subprocess {probe_name}] harness error: {type(e).__name__}: {e}")
        return False


def top256(logits_last):
    """Top-256 probs + idx of one logits row (float64 softmax, float32 out)."""
    x = logits_last.astype(np.float64)
    x = x - x.max()
    p = np.exp(x)
    p /= p.sum()
    idx = np.argsort(p)[::-1][:256].astype(np.int32)
    return p[idx].astype(np.float32), idx


# ---------------- check / timed (verbatim M9) ----------------

def check(name, out, ref, tol, supports_op=True, vk_ms=None, variant=""):
    diff = np.abs(out.astype(np.float64) - ref.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    max_rel = float((diff / np.abs(ref.astype(np.float64)).clip(min=1.0)).max())
    ref_absmax = float(np.abs(ref.astype(np.float64)).max())
    ref_rms = float(np.sqrt((ref.astype(np.float64) ** 2).mean()))
    ok = bool(supports_op and max_abs < tol)
    ms = f" vk_median_ms={vk_ms:.2f}" if vk_ms is not None else ""
    print(f"[{name}] shape {tuple(ref.shape)} max_abs_diff={max_abs:.3e} "
          f"max_rel_diff={max_rel:.3e} ref_absmax={ref_absmax:.3e} "
          f"ref_rms={ref_rms:.3e} tol={tol:.0e} supports_op={supports_op} "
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


def maxabs(out, ref):
    return float(np.abs(out.astype(np.float64) - ref.astype(np.float64)).max())


# ---------------- main ----------------

def main():
    global LAYER_TYPES
    vk = GgmlVk()
    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}")
    print(f"ggml_version={vk.ggml_version}")
    free0, total0 = vk.free_mib()
    print(f"vk_device_count={vk.device_count} vk_device_0={vk.device_desc} "
          f"backend_is_vk={vk.is_vk} free_MiB={free0:.0f} total_MiB={total0:.0f}")
    print("Step 2: Qwen3.5-0.8B WHOLE model resident forward (F32), "
          "torch CPU ref; tol_model 1e-2 (see header), single-layer tol 2e-3")

    probe = os.environ.get("FULL_PROBE")
    if probe == "embed_lm":
        return probe_embed_lm(vk)
    if probe:
        print(f"[probe] unknown FULL_PROBE={probe}")
        return 2

    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        print(f"[nvidia-smi] {r.stdout.strip()} "
              f"(read-only snapshot; torch ref is CPU, no P100 run)")
    except Exception as e:
        print(f"[nvidia-smi] unavailable: {type(e).__name__}: {e}")

    probe_ok = run_probe_subprocess("embed_lm")
    print(f"[probe-gate] embed_lm subprocess pass={probe_ok}")
    if not probe_ok:
        print("[probe-gate] STOP: embed/lm_head probe failed -- see tail above")
        return 2

    ALL, emb, w_final, layer_types, text_params = load_all_weights()
    LAYER_TYPES = layer_types
    TL = [torch_weights_full(W) if t == "full_attention" else torch_weights_gdn(W)
          for W, t in zip(ALL, layer_types)]
    emb_f = torch.from_numpy(emb)
    w_final_t = torch.from_numpy(w_final)
    store = WeightStore(vk, ALL, emb, w_final)
    free_pre_store, _ = vk.free_mib()
    store.bind()
    free_post_store, _ = vk.free_mib()
    print(f"[weightstore] weight_MiB={store.weight_bytes / 1048576:.1f} "
          f"free_before={free_pre_store:.0f} free_after={free_post_store:.0f} "
          f"free_delta={free_pre_store - free_post_store:.1f} MiB", flush=True)
    with open(REPO_ROOT / "golden_prompt_ids.json", encoding="utf-8") as f:
        golden = json.load(f)
    assert len(golden["input_ids"]) == 336, \
        f"golden prompt T={len(golden['input_ids'])} != 336"
    rng = np.random.default_rng(1234)
    all_ok = True

    for T, ids, tag in (
            (8, rng.integers(0, VOCAB, size=8).tolist(), "random-ids"),
            (32, rng.integers(0, VOCAB, size=32).tolist(), "random-ids"),
            (336, [int(x) for x in golden["input_ids"]], "golden-prompt")):
        t0 = time.perf_counter()
        H_ref, logits_ref, sampled_ref = ref_full_model(ids, TL, emb_f, w_final_t, LAYER_TYPES)
        ref_ms = (time.perf_counter() - t0) * 1e3
        print(f"[ref-T{T}] torch CPU full-model ref_ms={ref_ms:.0f} "
              f"ref_last_top1={int(logits_ref[-1].argmax())} tag={tag}")
        free_before, _ = vk.free_mib()
        t_bind0 = time.perf_counter()
        res = ResidentFullModel(vk, store)
        res.bind(T)
        bind_ms = (time.perf_counter() - t_bind0) * 1e3
        free_after, _ = vk.free_mib()
        print(f"[resident-T{T}] bind_ms={bind_ms:.0f} alloc_ms={res.alloc_ms:.0f} "
              f"nodes={res.n_nodes} weight_MiB={res.weight_bytes / 1048576:.1f} "
              f"free_before={free_before:.0f} free_after={free_after:.0f} "
              f"free_delta={free_before - free_after:.1f} MiB")
        H_vk, logits_vk, sampled_vk = res.run(ids)
        ok_h = check(f"fullmodel-hidden-T{T}", H_vk, H_ref.numpy(), TOL_MODEL,
                     True, None, f"{tag}; max_abs_vs_2e-3={maxabs(H_vk, H_ref.numpy()):.3e}")
        ok_l = check(f"fullmodel-logits-T{T}", logits_vk, logits_ref.numpy(),
                     TOL_MODEL, True, None,
                     f"{tag}; max_abs_vs_2e-3={maxabs(logits_vk, logits_ref.numpy()):.3e}")
        top1_vk = int(logits_vk[-1].argmax())
        top1_ref = int(logits_ref[-1].argmax())
        agree_all = float(np.mean(
            logits_vk.argmax(axis=-1) == logits_ref.numpy().argmax(axis=-1)))
        top5_vk = set(logits_vk[-1].argsort()[::-1][:5].tolist())
        top5_ref = set(logits_ref[-1].argsort(descending=True)[:5].tolist())
        ok_top1 = top1_vk == top1_ref
        print(f"[fullmodel-top1-T{T}] vk={top1_vk} ref={top1_ref} match={ok_top1} "
              f"top1_agree_all_positions={agree_all:.4f} "
              f"top5_overlap={len(top5_vk & top5_ref)}/5")
        ok_s = True
        for li in SAMPLED:
            ok_s &= check(f"fullmodel-sampled-L{li}-T{T}", sampled_vk[li],
                          sampled_ref[li].numpy(), TOL_MODEL, True, None,
                          f"{tag}; max_abs_vs_2e-3="
                          f"{maxabs(sampled_vk[li], sampled_ref[li].numpy()):.3e}")
        H2, _, _ = res.run(ids)
        swap_diff = float(np.abs(H2.astype(np.float64)
                                 - H_vk.astype(np.float64)).max())
        ok_swap = swap_diff == 0.0
        print(f"[fullmodel-swap-T{T}] rerun_same_ids_hidden_diff={swap_diff:.3e} "
              f"pass={ok_swap} (must be exactly 0.0)")
        all_ok = all_ok and ok_h and ok_l and ok_top1 and ok_s and ok_swap

        n_warm, n_timed = (3, 10) if T < 336 else (2, 5)
        med, ts = timed(lambda: res.run(ids), n_warm=n_warm, n_timed=n_timed)
        print(f"[fullmodel-timing-T{T}] resident_median_ms={med:.2f} "
              f"min_ms={min(ts):.2f} max_ms={max(ts):.2f} "
              f"(warmup={n_warm} timed={n_timed})")
        _, stages = res.run_stages(ids)
        print(f"[fullmodel-stages-T{T}] set_ids_ms={stages[0]:.2f} "
              f"compute_ms={stages[1]:.2f} get_all_ms={stages[2]:.2f} "
              f"sum_ms={sum(stages):.2f}")

        if T == 336:
            p_vk, i_vk = top256(logits_vk[-1])
            p_ref, i_ref = top256(logits_ref[-1].numpy())
            out_path = REPO_ROOT / "full-model-prefill-336.npz"
            np.savez(out_path,
                     ids=np.array(ids, dtype=np.int32),
                     vk_hidden=H_vk, ref_hidden=H_ref.numpy(),
                     vk_sampled=np.stack([sampled_vk[li] for li in SAMPLED]),
                     ref_sampled=np.stack(
                         [sampled_ref[li].numpy() for li in SAMPLED]),
                     sampled_layers=np.array(SAMPLED, dtype=np.int32),
                     vk_top256_probs=p_vk, vk_top256_idx=i_vk,
                     ref_top256_probs=p_ref, ref_top256_idx=i_ref)
            print(f"[fullmodel-save] wrote {out_path} "
                  f"({os.path.getsize(out_path)} bytes)")
        res.close()

    store.close()
    print(f"ALL_PASS={bool(all_ok)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
