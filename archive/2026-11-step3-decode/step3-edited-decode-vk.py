"""Step 3 (edited-weights variant): greedy decode of golden task abc390_b
(and optionally abc388_b) on RX 590 with a static weight edit applied in memory.
Decode graph / generation logic are verbatim step3-golden-decode-vk.py; only
--edit handling, apply_edit(), and output filenames differ.

T=1 resident decode graph over the FIXED (ggml_cont) whole-model graph from
full-model-vk.py -- that file is imported, never edited. New code in THIS file:
  * DecodeFullModel: one graph, M=1. Full layers use per-layer K/V cache leaves
    [256, Tmax, 2] + the current token's K/V appended as the LAST row of S/PV
    (concat trick), so the stale cache column for the current position is never
    read (it is masked with -inf); host tensor_set writes the current K/V into
    the cache after each step for future steps. GDN layers use per-layer
    conv-history leaves [3, 6144] and state leaves [128, 128, 16], written back
    on the host after each step (llama.cpp build_conv_state / build_recurrent_attn
    pattern: new conv history = last 3 rows of conv_input; new state = the state
    segment of the fused GDN output at flat offset 2048*M floats).
  * Prompt feed = validation: decode steps over the prompt are compared
    position-by-position against a fresh ResidentFullModel prefill run of the
    same prompt (logits max_abs + Top-1 agreement + sampled-layer max_abs).
    Generation proceeds only if the decode machinery is sane (gate in main).
  * Greedy generation with a manual replica of StreamingBudgetForcer semantics
    (think_budget=None, code_budget=2048, stop_after_code=16, max 2048):
    think close on </think> (248069), code close on the first closed ```python
    block after </think>, stop 16 tokens after code close; EOS 248044 stops.

Modes (--mode): raw (336 prompt tokens), qwen (apply_chat_template, 348),
openai (same ChatML string with the trailing pre-placed '<think>\n\n</think>\n\n'
stripped, generation prompt ends at '<|im_start|>assistant\n', 344).
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from transformers import AutoTokenizer

WORK = Path(__file__).resolve().parent
BASE_DIR = Path(r"F:\Dev\llm-info-geometry")
MODEL_DIR = BASE_DIR / "models" / "Qwen3.5-0.8B"
MAX_NEW = 2048
STOP_AFTER_CODE = 16
EOS_ID = 248044
THINK_SUFFIX = "<think>\n\n</think>\n\n"


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fm = _load_mod("full_model_vk", WORK / "full-model-vk.py")
s3 = _load_mod("step3_bf", BASE_DIR / "step3-budget-forcing.py")

HIDDEN = fm.HIDDEN
VOCAB = fm.VOCAB
SAMPLED = fm.SAMPLED


def decode_full_layer_nodes(vk, ctx, B, Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
                            Wn_in, Wn_post, Wn_q, Wn_k, pos_ptr, mask_ptr,
                            Kcache, Vcache, Tmax):
    """One full_attention layer at M=1 with KV cache. Mirrors fm.layer_graph_nodes
    up to O3, but S/PV run over Tmax past rows + 1 current row (concat trick).
    mask is [Tmax+1, 1]: 0 for rows < pos and for the last (current) row, -inf else.
    Returns (Y_ptr, nodes dict) with 'rope_k' (Kr) and 'v_proj' (V2) for readback."""
    b = vk.base
    Hn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, B, ctypes.c_float(fm.EPS)), Wn_in)
    Q2 = b.ggml_mul_mat(ctx, Aq, Hn)
    G2 = b.ggml_mul_mat(ctx, Ag, Hn)
    K2 = b.ggml_mul_mat(ctx, Ak, Hn)
    V2 = b.ggml_mul_mat(ctx, Av, Hn)
    Q3 = b.ggml_reshape_3d(ctx, Q2, fm.HEAD_DIM, fm.HEADS, 1)
    K3 = b.ggml_reshape_3d(ctx, K2, fm.HEAD_DIM, fm.KV_HEADS, 1)
    V3 = b.ggml_reshape_3d(ctx, V2, fm.HEAD_DIM, fm.KV_HEADS, 1)
    Qn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, Q3, ctypes.c_float(fm.EPS)), Wn_q)
    Kn = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, K3, ctypes.c_float(fm.EPS)), Wn_k)
    Qr = fm.rope_node(vk, ctx, Qn, pos_ptr)
    Kr = fm.rope_node(vk, ctx, Kn, pos_ptr)
    Qp = b.ggml_permute(ctx, Qr, 0, 2, 1, 3)   # (256, 1, 8)
    Kp = b.ggml_permute(ctx, Kr, 0, 2, 1, 3)   # (256, 1, 2)
    Vp = b.ggml_permute(ctx, V3, 0, 2, 1, 3)   # (256, 1, 2)
    # FIX (diag (c)) applies here too: contiguous Qp/Kp before S, else the
    # Vulkan mul_mat path downcasts non-contiguous F32 inputs to FP16.
    Qp = b.ggml_cont(ctx, Qp)
    Kp = b.ggml_cont(ctx, Kp)
    S_past = b.ggml_mul_mat(ctx, Kcache, Qp)    # (Tmax, 1, 8); cache leaf is contiguous
    S_cur = b.ggml_mul_mat(ctx, Kp, Qp)         # (1, 1, 8)
    S = b.ggml_concat(ctx, S_past, S_cur, 0)    # (Tmax+1, 1, 8)
    P = b.ggml_soft_max_ext(ctx, S, mask_ptr, fm.SCALE, 0.0)
    Vt_past = b.ggml_cont(ctx, b.ggml_transpose(ctx, Vcache))  # (Tmax, 256, 2)
    Vt_cur = b.ggml_cont(ctx, b.ggml_transpose(ctx, Vp))       # (1, 256, 2)
    Vt = b.ggml_concat(ctx, Vt_past, Vt_cur, 0)  # (Tmax+1, 256, 2)
    O3 = b.ggml_mul_mat(ctx, Vt, P)              # (256, 1, 8)
    O3p = b.ggml_permute(ctx, O3, 0, 2, 1, 3)
    O2 = b.ggml_cont_2d(ctx, O3p, fm.HEADS * fm.HEAD_DIM, 1)  # (2048, 1)
    Gs = b.ggml_sigmoid(ctx, G2)
    Og = b.ggml_mul(ctx, O2, Gs)
    Ao_out = b.ggml_mul_mat(ctx, Ao, Og)         # (1024, 1)
    R1 = b.ggml_add(ctx, B, Ao_out)
    H2 = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, R1, ctypes.c_float(fm.EPS)), Wn_post)
    Gm = b.ggml_mul_mat(ctx, Amlpg, H2)
    Um = b.ggml_mul_mat(ctx, Amlpu, H2)
    Hm = b.ggml_swiglu_split(ctx, Gm, Um)
    Ym = b.ggml_mul_mat(ctx, Amlpd, Hm)
    Y = b.ggml_add(ctx, R1, Ym)
    nodes = {"norm_in": Hn, "q_proj": Q2, "gate_proj": G2, "k_proj": K2,
             "v_proj": V2, "q_norm": Qn, "k_norm": Kn, "rope_q": Qr,
             "rope_k": Kr, "scores_past": S_past, "scores_cur": S_cur,
             "scores": S, "softmax": P, "v_cont_past": Vt_past,
             "v_cont_cur": Vt_cur, "pv": O3, "attn_out": O2,
             "gate_sigmoid": Gs, "gated": Og, "o_proj": Ao_out,
             "resid1": R1, "norm_post": H2, "mlp_gate": Gm, "mlp_up": Um,
             "mlp_h": Hm, "mlp_out": Ym, "out": Y}
    return Y, nodes


class DecodeFullModel:
    """One backend/ctx/graph/buffer for the WHOLE model at M=1, Tmax positions."""

    def __init__(self, vk, ALL, emb, w_final, Tmax):
        self.vk = vk
        self.b = vk.base
        self.ctx = self.b.ggml_init(fm.GgmlInitParams(256 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.graph = None
        self.Tmax = Tmax
        self.uploads = []

        def leaf2d(ne0, ne1, arr_in_out):
            p = self.b.ggml_new_tensor_2d(self.ctx, fm.GGML_F32, ne0, ne1)
            self.uploads.append((p, np.ascontiguousarray(arr_in_out.T.astype(np.float32))))
            return p

        def leaf1d(n, arr):
            p = self.b.ggml_new_tensor_1d(self.ctx, fm.GGML_F32, n)
            self.uploads.append((p, np.ascontiguousarray(arr.astype(np.float32))))
            return p

        self.emb_leaf = self.b.ggml_new_tensor_2d(self.ctx, fm.GGML_F32, HIDDEN, VOCAB)
        self._emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.uploads.append((self.emb_leaf, self._emb))
        self.wf_leaf = leaf1d(HIDDEN, w_final)
        self.layers = []
        for li, W in enumerate(ALL):
            if fm.LAYER_TYPES[li] == "full_attention":
                L = {
                    "Aq": leaf2d(HIDDEN, fm.HEADS * fm.HEAD_DIM, W["Wq_Q"]),
                    "Ag": leaf2d(HIDDEN, fm.HEADS * fm.HEAD_DIM, W["Wq_G"]),
                    "Ak": leaf2d(HIDDEN, fm.KV_HEADS * fm.HEAD_DIM, W["Wk"]),
                    "Av": leaf2d(HIDDEN, fm.KV_HEADS * fm.HEAD_DIM, W["Wv"]),
                    "Ao": leaf2d(fm.HEADS * fm.HEAD_DIM, HIDDEN, W["Wo"]),
                    "Amlpg": leaf2d(HIDDEN, 3584, W["Wg"]),
                    "Amlpu": leaf2d(HIDDEN, 3584, W["Wu"]),
                    "Amlpd": leaf2d(3584, HIDDEN, W["Wd"]),
                    "Wn_in": leaf1d(HIDDEN, W["w_in"]),
                    "Wn_post": leaf1d(HIDDEN, W["w_post"]),
                    "Wn_q": leaf1d(fm.HEAD_DIM, W["w_qn"]),
                    "Wn_k": leaf1d(fm.HEAD_DIM, W["w_kn"]),
                }
                Kc = self.b.ggml_new_tensor_3d(self.ctx, fm.GGML_F32, 256, Tmax, 2)
                Vc = self.b.ggml_new_tensor_3d(self.ctx, fm.GGML_F32, 256, Tmax, 2)
                self.uploads.append((Kc, np.zeros((2, Tmax, 256), dtype=np.float32)))
                self.uploads.append((Vc, np.zeros((2, Tmax, 256), dtype=np.float32)))
                L["Kcache"] = Kc
                L["Vcache"] = Vc
            else:
                L = {
                    "Aqkv": leaf2d(HIDDEN, fm.QKV_DIM, W["Wqkv"]),
                    "Az": leaf2d(HIDDEN, fm.V_DIM, W["Wz"]),
                    "Aa": leaf2d(HIDDEN, fm.H_HEADS, W["Wa"]),
                    "Ab": leaf2d(HIDDEN, fm.H_HEADS, W["Wb"]),
                    "Aout": leaf2d(fm.V_DIM, HIDDEN, W["Wout"]),
                    "Amlpg": leaf2d(HIDDEN, 3584, W["Wg"]),
                    "Amlpu": leaf2d(HIDDEN, 3584, W["Wu"]),
                    "Amlpd": leaf2d(3584, HIDDEN, W["Wd"]),
                    "Wn_in": leaf1d(HIDDEN, W["w_in"]),
                    "Wn_post": leaf1d(HIDDEN, W["w_post"]),
                    "Wn_gdn": leaf1d(fm.S, W["w_gdn"]),
                    "_dt": W["dt_bias"],
                    "_ssm_a": W["ssm_a"],
                }
                p = self.b.ggml_new_tensor_2d(self.ctx, fm.GGML_F32, fm.D_CONV, fm.QKV_DIM)
                self.uploads.append((p, np.ascontiguousarray(W["Wconv"].astype(np.float32))))
                L["Aconv"] = p
                cs = self.b.ggml_new_tensor_3d(self.ctx, fm.GGML_F32, fm.D_CONV - 1, fm.QKV_DIM, 1)
                st = self.b.ggml_new_tensor_4d(self.ctx, fm.GGML_F32, fm.S, fm.S, fm.H_HEADS, 1)
                self.uploads.append((cs, np.zeros((fm.QKV_DIM, fm.D_CONV - 1), dtype=np.float32)))
                self.uploads.append((st, np.zeros((fm.H_HEADS, fm.S, fm.S), dtype=np.float32)))
                L["conv_states"] = cs
                L["state"] = st
            self.layers.append(L)
        self.weight_bytes = sum(int(a.nbytes) for _, a in self.uploads)
        self.conv_hist = {li: np.zeros((fm.QKV_DIM, fm.D_CONV - 1), dtype=np.float32)
                          for li in range(len(ALL)) if fm.LAYER_TYPES[li] == "linear_attention"}

    def bind(self):
        b = self.b
        if self.graph is not None:
            raise RuntimeError("bind() called twice")
        self.ids_leaf = b.ggml_new_tensor_1d(self.ctx, fm.GGML_I32, 1)
        self.pos = b.ggml_new_tensor_1d(self.ctx, fm.GGML_I32, 1)
        self.mask = b.ggml_new_tensor_2d(self.ctx, fm.GGML_F32, self.Tmax + 1, 1)
        bind_uploads = []
        dt_leaves = {}
        for li, L in enumerate(self.layers):
            if fm.LAYER_TYPES[li] == "linear_attention":
                dt_t = b.ggml_new_tensor_2d(self.ctx, fm.GGML_F32, fm.H_HEADS, 1)
                ssm_t = b.ggml_new_tensor_2d(self.ctx, fm.GGML_F32, fm.H_HEADS, 1)
                bind_uploads.append((dt_t, fm._tiled_16xM(L["_dt"], 1)))
                bind_uploads.append((ssm_t, fm._tiled_16xM(L["_ssm_a"], 1)))
                dt_leaves[li] = (dt_t, ssm_t)
        H = b.ggml_get_rows(self.ctx, self.emb_leaf, self.ids_leaf)
        nodes_all = {"embed": H}
        sampled_ptrs = {}
        self.readbacks = {}
        for li, L in enumerate(self.layers):
            if fm.LAYER_TYPES[li] == "full_attention":
                H, nd = decode_full_layer_nodes(
                    self.vk, self.ctx, H, L["Aq"], L["Ag"], L["Ak"], L["Av"],
                    L["Ao"], L["Amlpg"], L["Amlpu"], L["Amlpd"], L["Wn_in"],
                    L["Wn_post"], L["Wn_q"], L["Wn_k"], self.pos, self.mask,
                    L["Kcache"], L["Vcache"], self.Tmax)
                self.readbacks[li] = {"kr": nd["rope_k"], "v2": nd["v_proj"]}
            else:
                dt_t, ssm_t = dt_leaves[li]
                H, nd = fm.layer0_graph_nodes(
                    self.vk, self.ctx, H, L["Aqkv"], L["Az"], L["Aa"], L["Ab"],
                    L["Aconv"], L["Aout"], L["Amlpg"], L["Amlpu"], L["Amlpd"],
                    L["Wn_in"], L["Wn_post"], L["Wn_gdn"], dt_t, ssm_t,
                    L["conv_states"], L["state"], 1)
                self.readbacks[li] = {"qkv": nd["qkv"], "gdn": nd["gdn"]}
            for k, v in nd.items():
                nodes_all[f"L{li}-{k}"] = v
            if li in SAMPLED:
                sampled_ptrs[li] = H
        self.H_out = H
        self.sampled_ptrs = sampled_ptrs
        Hf = b.ggml_mul(self.ctx, b.ggml_rms_norm(
            self.ctx, H, ctypes.c_float(fm.EPS)), self.wf_leaf)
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
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        for ptr, arr in bind_uploads:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        self.graph = graph

    def step(self, tok_id, pos):
        """One decode step: feed token tok_id at absolute position pos.
        Returns (logits (248320,), sampled {layer: (1024,)}). Caches for the
        NEXT step are written back on the host before returning."""
        b = self.b
        ids = np.array([tok_id], dtype=np.int32)
        pp = np.array([pos], dtype=np.int32)
        mask = np.full((self.Tmax + 1,), -np.inf, dtype=np.float32)
        mask[:pos] = 0.0
        mask[self.Tmax] = 0.0
        b.ggml_backend_tensor_set(self.ids_leaf, ids.ctypes.data_as(ctypes.c_void_p), 0, ids.nbytes)
        b.ggml_backend_tensor_set(self.pos, pp.ctypes.data_as(ctypes.c_void_p), 0, pp.nbytes)
        b.ggml_backend_tensor_set(self.mask, mask.ctypes.data_as(ctypes.c_void_p), 0, mask.nbytes)
        status = b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        if status != 0:
            raise RuntimeError(f"graph_compute status {status} at pos {pos}")
        logits = np.empty((VOCAB,), dtype=np.float32)
        b.ggml_backend_tensor_get(self.logits, logits.ctypes.data_as(ctypes.c_void_p), 0, logits.nbytes)
        sampled = {}
        for li, ptr in self.sampled_ptrs.items():
            s = np.empty((HIDDEN,), dtype=np.float32)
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
                    off = (h * self.Tmax + pos) * 256 * 4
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

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.ctx:
            self.b.ggml_free(self.ctx)
            self.ctx = None


def build_prompts(tok, task_row):
    raw_prompt = (task_row["question_content"]
                  + "\n\nWrite a complete Python program that reads from standard input "
                  "and writes the answer to standard output.")
    raw_ids = tok(raw_prompt, return_tensors=None)["input_ids"]
    templ = tok.apply_chat_template([{"role": "user", "content": raw_prompt}],
                                    tokenize=False, add_generation_prompt=True)
    assert templ.endswith(THINK_SUFFIX), f"Qwen template tail changed: {templ[-80:]!r}"
    qwen_ids = tok(templ, return_tensors=None)["input_ids"]
    openai_prompt = templ[: -len(THINK_SUFFIX)]
    assert openai_prompt.endswith("<|im_start|>assistant\n"), repr(openai_prompt[-40:])
    openai_ids = tok(openai_prompt, return_tensors=None)["input_ids"]
    return {"raw": [int(x) for x in raw_ids],
            "qwen": [int(x) for x in qwen_ids],
            "openai": [int(x) for x in openai_ids]}



ASTRA_NPZ = BASE_DIR / "external" / "astra-0.8b" / "astra_edit" / "edit.npz"
P3_EDITS = Path(r"O:\llm-info-geometry\runs\p3-edits.npz")


def _bf16_bits_to_f32(bits_u16):
    """BF16 bit pattern (uint16) -> float32, exact (bits << 16)."""
    return (bits_u16.astype(np.uint32) << 16).view(np.float32)


def _hf_down_proj(layer):
    """Fresh HF-orientation down_proj (1024, 3584) F32 from the safetensors file,
    independent of fm.load_all_weights (used only for the cross-check)."""
    from safetensors import safe_open
    sf = next(MODEL_DIR.glob("*.safetensors"))
    with safe_open(str(sf), framework="pt") as h:
        return h.get_tensor(
            f"model.language_model.layers.{layer}.mlp.down_proj.weight").float().numpy()


def apply_edit(ALL, edit):
    """Apply a static weight edit to ALL[15/19]['Wd'] in memory (process-local;
    no file is overwritten, original weights are reloaded fresh next run).

    Vulkan side ALL[L]['Wd'] is (3584, 1024) = HF down_proj (1024, 3584).T, F32.
    Math is verbatim the P100 side (llm-info-geometry/step7-08b-causal.py):
      astra: flat[idx] = bf16(val) on the HF (1024, 3584) weight, idx row-major
             (t0_* -> L15, t1_* -> L19); a VALUE REPLACEMENT, not additive.
      dw:    W += dW * (gamma / base_gamma), gamma = base_gamma = 4.0 -> scale 1.0,
             dW = dw_crit_signed_l{L}_dw (1024, 3584) F32 from p3-edits.npz.
    Each layer is cross-checked: edited ALL['Wd'].T vs the same edit recomputed
    from a fresh safetensors load (must be exactly 0.0); the run aborts otherwise.
    """
    if edit == "astra":
        ez = np.load(str(ASTRA_NPZ))
        for lnum, ik, vk in ((15, "t0_idx", "t0_val"), (19, "t1_idx", "t1_val")):
            idx = ez[ik].astype(np.int64)
            val = _bf16_bits_to_f32(ez[vk].astype(np.uint16))
            assert ALL[lnum]["Wd"].shape == (3584, 1024), ALL[lnum]["Wd"].shape
            w_before = np.ascontiguousarray(ALL[lnum]["Wd"].T)
            w_after = w_before.copy()
            w_after.reshape(-1)[idx] = val
            delta = w_after - w_before
            ALL[lnum]["Wd"] = np.ascontiguousarray(w_after.T)
            w_ref = _hf_down_proj(lnum)
            ref = w_ref.copy()
            ref.reshape(-1)[idx] = val
            maxdiff = float(np.abs(ALL[lnum]["Wd"].T - ref).max())
            n_dup = len(idx) - len(np.unique(idx))
            print(f"[edit:astra] L{lnum}: entries={len(idx)} dup_idx={n_dup} "
                  f"changed={(delta != 0).sum()} max|d|={float(np.abs(delta).max()):.6f} "
                  f"||d||_F={float(np.linalg.norm(delta)):.4f} "
                  f"crosscheck_maxdiff={maxdiff:.3e}", flush=True)
            assert maxdiff == 0.0, f"astra L{lnum} cross-check failed: {maxdiff}"
    elif edit == "dw":
        ez = np.load(str(P3_EDITS))
        for lnum in (15, 19):
            dw = ez[f"dw_crit_signed_l{lnum}_dw"].astype(np.float32) * (4.0 / 4.0)
            cols = ez[f"dw_crit_signed_l{lnum}_cols"]
            assert ALL[lnum]["Wd"].shape == (3584, 1024), ALL[lnum]["Wd"].shape
            w_before = np.ascontiguousarray(ALL[lnum]["Wd"].T)
            w_after = w_before + dw
            ALL[lnum]["Wd"] = np.ascontiguousarray(w_after.T)
            w_ref = _hf_down_proj(lnum)
            ref = w_ref + dw
            maxdiff = float(np.abs(ALL[lnum]["Wd"].T - ref).max())
            nz_cols = np.unique(np.where(np.any(dw != 0, axis=0))[0])
            print(f"[edit:dw] L{lnum}: gamma=4.0 scale=1.0 nnz={int((dw != 0).sum())}/{dw.size} "
                  f"nz_cols={len(nz_cols)} cols_match={bool(np.array_equal(nz_cols, np.sort(cols)))} "
                  f"max|dW|={float(np.abs(dw).max()):.6f} ||dW||_F={float(np.linalg.norm(dw)):.4f} "
                  f"crosscheck_maxdiff={maxdiff:.3e}", flush=True)
            assert maxdiff == 0.0, f"dw L{lnum} cross-check failed: {maxdiff}"
    else:
        raise ValueError(f"unknown edit {edit!r}")
    print(f"[edit] {edit} applied to L15/L19 mlp.down_proj (in-memory only)", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["raw", "qwen", "openai"], required=True)
    ap.add_argument("--task", default="abc390_b")
    ap.add_argument("--edit", choices=["astra", "dw"], required=True,
                    help="static weight edit: astra (MIT Astra rank-1, edit.npz) or "
                         "dw (dw_crit_signed gamma=4.0, p3-edits.npz)")
    ap.add_argument("--no-prefill", action="store_true",
                    help="reuse saved prefill npz instead of re-running prefill")
    args = ap.parse_args()
    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    think_end_id = int(tok.convert_tokens_to_ids("</think>"))
    tasks = {t["task_id"]: t for t in json.loads((BASE_DIR / "livecodebench" / "tasks-100.json").read_text(encoding="utf-8"))}
    row = tasks[args.task]
    prompts = build_prompts(tok, row)
    prompt_ids = prompts[args.mode]
    P = len(prompt_ids)
    Tmax = P + MAX_NEW
    print(f"[step3-edited] edit={args.edit} mode={args.mode} task={args.task} prompt_len={P} Tmax={Tmax} "
          f"lens raw={len(prompts['raw'])} qwen={len(prompts['qwen'])} openai={len(prompts['openai'])} "
          f"think_end_id={think_end_id} eos={EOS_ID}", flush=True)
    if args.task == "abc390_b":
        golden = json.loads((WORK / "golden_prompt_ids.json").read_text(encoding="utf-8"))
        assert prompts["raw"] == [int(x) for x in golden["input_ids"]], "raw ids != golden_prompt_ids.json"
        print("[step3] raw ids == golden_prompt_ids.json (336)", flush=True)
    vk = fm.GgmlVk()
    free0, total0 = vk.free_mib()
    print(f"[step3] vk {vk.device_desc} free_MiB={free0:.0f} total_MiB={total0:.0f} ggml={vk.ggml_version}", flush=True)
    ALL, emb, w_final, layer_types, text_params = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    print(f"[step3] weights loaded text_params={text_params} load_s={(time.perf_counter() - t_start):.1f}", flush=True)
    apply_edit(ALL, args.edit)
    pre_path = WORK / f"step3-prefill-{args.mode}-{args.edit}-{args.task}.npz"
    if not args.no_prefill:
        t0 = time.perf_counter()
        res = fm.ResidentFullModel(vk, ALL, emb, w_final)
        res.bind(P)
        print(f"[prefill] bind_ms={(time.perf_counter() - t0) * 1e3:.0f} nodes={res.n_nodes} "
              f"weight_MiB={res.weight_bytes / 1048576:.1f}", flush=True)
        H_vk, logits_vk, sampled_vk = res.run(prompt_ids)
        print(f"[prefill] run done in {(time.perf_counter() - t0):.1f}s total; "
              f"last_top1={int(logits_vk[-1].argmax())}", flush=True)
        np.savez(pre_path, ids=np.array(prompt_ids, dtype=np.int32), logits=logits_vk,
                 sampled=np.stack([sampled_vk[li] for li in SAMPLED]),
                 sampled_layers=np.array(SAMPLED, dtype=np.int32))
        print(f"[prefill] saved {pre_path} ({os.path.getsize(pre_path)} bytes)", flush=True)
        res.close()
    else:
        pre = np.load(pre_path)
        logits_vk = pre["logits"]
        sampled_vk_stack = pre["sampled"]
        print(f"[prefill] reused {pre_path}", flush=True)
    t0 = time.perf_counter()
    dec = DecodeFullModel(vk, ALL, emb, w_final, Tmax)
    dec.bind()
    free1, _ = vk.free_mib()
    print(f"[decode] bind_ms={(time.perf_counter() - t0) * 1e3:.0f} alloc_ms={dec.alloc_ms:.0f} "
          f"nodes={dec.n_nodes} weight_MiB={dec.weight_bytes / 1048576:.1f} free_after={free1:.0f}", flush=True)
    val_max, val_top1, val_samp = [], [], []
    t_feed0 = time.perf_counter()
    logits_cur, sampled_cur = None, None
    for p in range(P):
        logits_cur, sampled_cur = dec.step(prompt_ids[p], p)
        ref = logits_vk[p].astype(np.float64)
        val_max.append(float(np.abs(logits_cur.astype(np.float64) - ref).max()))
        val_top1.append(bool(int(logits_cur.argmax()) == int(ref.argmax())))
        if args.no_prefill:
            sref = sampled_vk_stack[:, p, :]
        else:
            sref = None
        if sref is not None:
            s_vk = np.stack([sampled_cur[li] for li in SAMPLED]).astype(np.float64)
            val_samp.append(float(np.abs(s_vk - sref.astype(np.float64)).max()))
        if p % 48 == 0 or p == P - 1:
            print(f"[feed] pos={p} logits_maxabs={val_max[-1]:.3e} top1_match={val_top1[-1]} "
                  f"elapsed={(time.perf_counter() - t_feed0):.1f}s", flush=True)
    feed_s = time.perf_counter() - t_feed0
    val_max = np.array(val_max)
    agree = float(np.mean(val_top1))
    n_flip = int(np.sum(~np.array(val_top1)))
    flip_pos = [int(i) for i, ok in enumerate(val_top1) if not ok]
    print(f"[feed-validate] positions={P} top1_agree={agree:.4f} flips={n_flip} flip_pos={flip_pos[:20]} "
          f"logits_maxabs max={val_max.max():.3e} median={np.median(val_max):.3e} p95={np.percentile(val_max, 95):.3e} "
          f"feed_s={feed_s:.1f} ms_per_step={feed_s / P * 1e3:.1f}", flush=True)
    if val_samp:
        print(f"[feed-validate] sampled_maxabs max={max(val_samp):.3e} median={float(np.median(val_samp)):.3e}", flush=True)
    (WORK / f"step3-{args.mode}-{args.edit}-{args.task}-validation.json").write_text(json.dumps({
        "mode": args.mode, "edit": args.edit, "task": args.task, "prompt_len": P, "top1_agree": agree,
        "n_flip": n_flip, "flip_pos": flip_pos, "logits_maxabs_max": float(val_max.max()),
        "logits_maxabs_median": float(np.median(val_max)),
        "logits_maxabs_p95": float(np.percentile(val_max, 95)),
        "sampled_maxabs_max": (max(val_samp) if val_samp else None),
        "feed_s": round(feed_s, 1)}, indent=2), encoding="utf-8")
    if agree < 0.99 or val_max.max() > 5e-2:
        print("DECODE_VALIDATION_FAIL: decode does not match prefill; not generating", flush=True)
        return 2
    gen_ids: list[int] = []
    top_probs: list[np.ndarray] = []
    top_idx: list[np.ndarray] = []
    p_rest: list[float] = []
    residuals: list[np.ndarray] = []
    closed = False
    close_step = None
    code_closed_step = None
    stop_reason = None
    step_times: list[float] = []
    t_gen0 = time.perf_counter()
    for i in range(MAX_NEW):
        p_top, i_top = fm.top256(logits_cur)
        top_probs.append(p_top)
        top_idx.append(i_top)
        p_rest.append(float(1.0 - p_top.sum()))
        residuals.append(np.stack([sampled_cur[li] for li in SAMPLED]).astype(np.float16))
        tok_id = int(i_top[0])
        gen_ids.append(tok_id)
        step_n = len(gen_ids)
        if not closed and tok_id == think_end_id:
            closed = True
            close_step = step_n - 1
        elif (closed and code_closed_step is None and step_n > close_step + 1
              and "`" in tok.decode([tok_id])):
            after_text = tok.decode(gen_ids[close_step + 1:], skip_special_tokens=True)
            if re.search(r"```python\s*.*?```", after_text, re.DOTALL):
                code_closed_step = step_n - 1
        if code_closed_step is not None and (step_n - code_closed_step - 1) >= STOP_AFTER_CODE:
            stop_reason = "stop_after_code"
            break
        if closed and (step_n - close_step - 1) >= MAX_NEW:
            stop_reason = "code_budget"
            break
        if step_n >= MAX_NEW:
            stop_reason = "max_total"
            break
        if tok_id in (EOS_ID,):
            stop_reason = "eos"
            break
        t_s = time.perf_counter()
        logits_cur, sampled_cur = dec.step(tok_id, P + i)
        step_times.append(time.perf_counter() - t_s)
        if step_n % 64 == 0:
            print(f"[gen] step={step_n} last_tok={tok_id} closed={closed} "
                  f"elapsed={(time.perf_counter() - t_gen0):.1f}s", flush=True)
    gen_s = time.perf_counter() - t_gen0
    dec.close()
    n_new = len(gen_ids)
    gen_text = tok.decode(gen_ids, skip_special_tokens=True)
    code = s3.extract_code(gen_text)
    if not code:
        n_ok, n_tot, fail_reason = 0, len(row["public_test_cases"]), "no code extracted"
    else:
        n_ok, n_tot, fail_reason = s3.run_io_tests(code, row["public_test_cases"])
    passed = n_ok == n_tot and n_tot > 0
    ended_by_eos = n_new > 0 and gen_ids[-1] == EOS_ID
    stopped_after_code = code_closed_step is not None
    truncated = (not ended_by_eos) and (not stopped_after_code)
    med_step = float(np.median(step_times)) * 1e3 if step_times else 0.0
    print(f"[gen] done n_new={n_new} stop={stop_reason} closed={closed} close_step={close_step} "
          f"code_closed_step={code_closed_step} ended_by_eos={ended_by_eos} "
          f"truncated={truncated} gen_s={gen_s:.1f} median_step_ms={med_step:.1f}", flush=True)
    print(f"[gen] tests {'PASS' if passed else 'FAIL'} {n_ok}/{n_tot} fail_reason={fail_reason!r}", flush=True)
    (WORK / f"step3-{args.mode}-{args.edit}-{args.task}.txt").write_text(gen_text, encoding="utf-8")
    np.savez(WORK / f"step3-{args.mode}-{args.edit}-{args.task}.npz",
             gen_ids=np.array(gen_ids, dtype=np.int32),
             top256_probs=np.stack(top_probs) if top_probs else np.zeros((0, 256), np.float32),
             top256_idx=np.stack(top_idx) if top_idx else np.zeros((0, 256), np.int32),
             p_rest=np.array(p_rest, dtype=np.float32),
             residual_sampled=np.stack(residuals) if residuals else np.zeros((0, 6, 1024), np.float16),
             sampled_layers=np.array(SAMPLED, dtype=np.int32),
             generated_text=np.array(gen_text), code=np.array(code), passed=np.bool_(passed))
    (WORK / f"step3-{args.mode}-{args.edit}-{args.task}-summary.json").write_text(json.dumps({
        "mode": args.mode, "edit": args.edit, "task": args.task, "prompt_len": P, "pass": passed,
        "tests_passed": f"{n_ok}/{n_tot}", "fail_reason": fail_reason,
        "seconds": round(gen_s, 1), "feed_s": round(feed_s, 1),
        "total_s": round(time.perf_counter() - t_start, 1),
        "new_tokens": n_new, "truncated": truncated, "stop_reason": stop_reason,
        "stopped_after_code": stopped_after_code, "ended_by_eos": ended_by_eos,
        "closed": closed, "close_step": close_step,
        "think_tokens": (close_step + 1) if close_step is not None else None,
        "code_closed_step": code_closed_step, "median_step_ms": round(med_step, 1),
        "feed_top1_agree": agree, "feed_logits_maxabs_max": float(val_max.max()),
        "last_token_id": gen_ids[-1] if gen_ids else None}, indent=2), encoding="utf-8")
    print(f"[step3-edited:{args.edit}] {'PASS' if passed else 'FAIL'} {n_ok}/{n_tot} {n_new}t "
          f"closed={closed} think={close_step} stop={stop_reason}", flush=True)
    print("STEP3_EDITED_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
