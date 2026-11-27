"""Step 3-gated: P2-gated trig_orthj closed-loop decode of raw30_focus on RX 590.

WHAT THIS IS
  The online closed loop from findings SS19-SS20 / SS39, ported to the 590
  decode graph: when the P2 gate fires (o19_win64 <= -3.1 at t >= 512),
  switch on the trig_orthj residual steering that step7 proved best on P1
  (always-on trig_orthj_a0.25_t0: 5/22 PASS, p_close 95.5%), and compare
  gated vs always-on vs none on the same raw30_focus 22 tasks. p3 adds exit + re-arm for long multi-round tasks where the loop can come back (see MODES).

SETTLED FORMULA (verified from step7-08b-causal.py, NOT re-derived here)
  Steering is a FIXED vector, not a per-step projection: v_orthj =
  unit((I - P_J) u_Astra), P_J = V V^T, V = top-128 right singular vectors
  of J_l (step7 load_steering_vectors L63-147, trig_orthj = orth_vec L139).
  Per steered step, at each of L15 and L19, last position only:
      h <- h + 0.25 * v_orthj        (delta norm exactly 0.25)
  h_t never enters delta. The gate monitor direction is a DIFFERENT vector,
  dw_orthj[19] (step7 L118-123, unsupervised P_J^perp split of -w_loop_08B):
      o19 = h19 @ dw_orthj[19];  o19_win64 = 64-step causal mean of o19
      latch ON when t >= 512 and o19_win64 <= -3.1   (robust point; -3.0
      was fragile: 2/24 GRPO PASS rollouts sit at -3.02, -3.1 restores 0/24
      with dead-loop still 63/65; see findings SS39)
  t is ABSOLUTE position (prompt + generation). Sign is step7/step8, NOT
  ignition_scan_cpu.py's opposite sign.

HOW IT IS PORTED (graph surgery, minimal)
  DecodeFullModel is copied VERBATIM from step3-golden-decode-vk.py
  (28,474 B, 2026-11-27 05:10:16) except the points marked GATED-STEER:
    * one host-updatable (1024,) steer leaf per steered layer, created in
      __init__ (uploaded as zeros), set per step via the tensor_set
      precedent (step3 L284-286: ids_leaf/pos/mask before graph_compute);
    * in bind()'s layer loop, after L15 / L19: H = ggml_add(ctx, H, leaf)
      (+2 nodes, 669 -> 671). The graph is still built once and reused.
    * sampled_ptrs[15]/[19] point at the ADD output, i.e. the STEERED
      residual -- exactly like step7, where the sample hook reads the tensor
      AFTER observe_and_maybe_steer returns it. Pre-trigger the leaf is
      zero, so sampled h19 == unsteered h19 and the gate sees clean values;
      the gate LATCHES (never unlatches), so post-trigger o19 values are
      telemetry only and cannot un-trigger anything.
    * the gate runs on the host from the already-read-back h19 (no extra
      DtoH cost); the only per-step host work is the 64-step window mean.
  full-model-vk.py is IMPORTED, never edited. step3-golden-decode-vk.py,
  step3-edited-decode-vk.py are untouched. Prompt/token handling, the
  StreamingBudgetForcer stop rules, feed validation and the IO-test scoring
  are copied from step3-golden-decode-vk.py unchanged.

MODES (one graph, --strategy; shared vocabulary with the P100 step7 side:
  the same flag --strategy none/always/gated with the same meaning on
  either device. Default: gated.)
  none     : leaf always zero (== step3 golden decode). The gate is STILL
             computed and logged on every step -- when the gate conditions
             are met the run prints [gate] WOULD-TRIGGER and records
             would_trigger_pos -- so the run shows when steering WOULD have
             turned on; it just never does.
  always   : P1 fixed injection: leaf always 0.25*v_orthj from t=0, where
             t=0 is the start of generation in step7 always_steer
             semantics: the prefill's last position (pos >= P-1) and every
             decode step. Prompt positions before P-1 are never steered, in
             step7 or here. Feed validation therefore excludes pos P-1 in
             this mode (recorded in summary).
  gated    : leaf zero until the gate latches, then 0.25*v_orthj forever.
             Default. (P ~ 340 < 512, so the gate cannot fire during feed.)
  p3       : like gated, but steering turns OFF again after ignition and
             the gate re-arms: exit when the trajectory recovers
             (o19_win64 >= -2.0, --exit recover, default) or after a fixed
             number of steered steps (--exit fixed --exit-steps N, default
             128; try 64/128/256 as separate runs). Every episode is logged
             (t_on, t_off, exit reason). Hysteresis band: on at <= -3.1,
             off at >= -2.0, so it does not flap on the threshold. rep8
             exit is NOT implemented on the 590 side (no rep8 tracking in
             this decode loop; see the note file).

TASKS
  raw30_focus 22, read at runtime from the step7 trig_orthj summary
  (runs/step7-raw30_focus-trig_orthj_a0.25_t0/summary.json); if that file is
  missing, the hardcoded fallback list below (same 22, same order) is used.
  Prompt mode is 'raw' by default -- the exact prompt step7 used (question
  + 'Write a complete Python program...' suffix, no chat template).

OUTPUTS (isolated; step3 outputs and originals are never overwritten)
  gated-steer/{strategy}-{task}.txt / .npz / -summary.json per task,
  gated-steer/step3-prefill-{mode}-{task}.npz (own prefill copy, written
  here so step3's prefill files are never touched),
  gated-steer/summary-{strategy}.json aggregate. Per-task .npz carries
  gen_ids, top256 probs/idx, p_rest, residual_sampled (fp16, gen steps),
  o19 / o19_win64 / o19_pos over ALL steps (feed + gen, absolute positions),
  trigger_pos (-1 if never), generated_text, code, passed.

STATUS: UNTESTED. Written 2026-11-27, py_compile only. Needs a 590 run
  AFTER the fix1 probes finish (fix1 was running when this was written).
  Expected first check: 1 task in none mode must reproduce the step3
  golden numbers (same logits/residuals); then 1 task gated, then the 22.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import re
import time
from collections import deque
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

# --- Gated-steering constants (settled; see module docstring) ---
ALPHA_DEFAULT = 0.25
GATE_THRESH_DEFAULT = -3.1
GATE_MIN_T_DEFAULT = 512
GATE_WINDOW_DEFAULT = 64
EXIT_RECOVER_THRESH_DEFAULT = -2.0  # p3 recover exit: o19_win64 >= -2.0 (hysteresis band vs -3.1 turn-on)
STEER_LAYERS = (15, 19)
GATE_LAYER = 19
VECTORS_DEFAULT = WORK / "gated-steer-vectors.npz"
STEP7_FOCUS_SUMMARY = (
    BASE_DIR / "runs" / "step7-raw30_focus-trig_orthj_a0.25_t0" / "summary.json"
)
# Fallback: raw30_focus 22 in step7 summary order (16 truncated + 6 PASS).
FOCUS_FALLBACK = [
    "abc387_b", "abc388_b", "abc389_b", "abc390_d", "abc389_a", "abc391_a",
    "abc387_a", "abc388_a", "abc390_b", "abc387_c", "abc388_d", "abc389_d",
    "abc391_d", "abc394_c", "abc387_f", "abc388_g", "abc388_f", "abc389_g",
    "abc389_f", "abc390_e", "abc390_g", "abc390_f",
]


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
    """Verbatim copy of step3-golden-decode-vk.py decode_full_layer_nodes
    (L70-125). One full_attention layer at M=1 with KV cache."""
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


class GatedDecodeFullModel:
    """Copy of step3.DecodeFullModel (one backend/ctx/graph/buffer for the
    WHOLE model at M=1, Tmax positions), with the GATED-STEER changes marked
    inline. Everything unmarked is verbatim step3-golden-decode-vk.py."""

    def __init__(self, vk, ALL, emb, w_final, Tmax, steer_vecs, dw_orthj19,
                 alpha=ALPHA_DEFAULT, gate_thresh=GATE_THRESH_DEFAULT,
                 gate_min_t=GATE_MIN_T_DEFAULT, gate_window=GATE_WINDOW_DEFAULT,
                 strategy="gated", prompt_len=0,
                 exit_mode="recover", exit_steps=128,
                 exit_recover_thresh=EXIT_RECOVER_THRESH_DEFAULT):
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
        # --- GATED-STEER (new): steer leaves + gate state ---
        # One host-updatable (1024,) F32 leaf per steered layer. Created here
        # (before bind() builds the graph) and uploaded as zeros; per-step
        # values are set in step() via tensor_set, like ids_leaf/pos/mask.
        # The leaf is a CONSTANT vector per step: 0 when off, alpha*v_orthj
        # when on. No per-step projection, no one-step lag (settled formula).
        self.alpha = float(alpha)
        self.strategy = strategy
        self.prompt_len = int(prompt_len)
        self.gate_thresh = float(gate_thresh)
        self.gate_min_t = int(gate_min_t)
        self.exit_mode = exit_mode
        self.exit_steps = int(exit_steps)
        self.exit_recover_thresh = float(exit_recover_thresh)
        self.steer_zero = np.zeros((HIDDEN,), dtype=np.float32)
        self.steer_delta = {
            li: np.ascontiguousarray((self.alpha * steer_vecs[li]).astype(np.float32))
            for li in STEER_LAYERS
        }
        assert all(abs(float(np.linalg.norm(v)) - self.alpha) < 1e-6
                   for v in self.steer_delta.values()), "steer delta norm must be exactly alpha"
        self.steer_leaf = {}
        for li in STEER_LAYERS:
            p = self.b.ggml_new_tensor_1d(self.ctx, fm.GGML_F32, HIDDEN)
            self.uploads.append((p, self.steer_zero.copy()))
            self.steer_leaf[li] = p
        self.dw_orthj19 = np.ascontiguousarray(dw_orthj19.astype(np.float32))
        self.o19_window: deque[float] = deque(maxlen=int(gate_window))
        self.o19_series: list[float] = []        # per absolute pos
        self.o19_win64_series: list[float] = []  # per absolute pos
        self.o19_winlen_series: list[int] = []
        self.latched = (strategy == "always")
        self.trigger_pos: int | None = None
        self.would_trigger_pos: int | None = None  # none mode: first pos where the gate WOULD have fired
        self.steer_active_steps = 0
        self.episodes: list[dict[str, Any]] = []
        self._episode_start: int | None = None
        self._episode_steered_steps = 0

    def _steer_active(self, pos: int) -> bool:
        """Whether the steer leaf is non-zero at absolute position pos."""
        if self.strategy == "none":
            return False
        if self.strategy == "always":
            # Match step7 always_steer: prefill steers only its LAST position
            # (pos == P-1); every decode position is steered. Feed positions
            # before P-1 are never steered, in step7 or here.
            return pos >= self.prompt_len - 1
        return self.latched  # gated / p3 (latched; p3 exits via the gate block)

    def _set_steer_leaves(self, pos: int) -> bool:
        active = self._steer_active(pos)
        for li in STEER_LAYERS:
            arr = self.steer_delta[li] if active else self.steer_zero
            self.b.ggml_backend_tensor_set(
                self.steer_leaf[li], arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        return active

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
            # --- GATED-STEER (new): H <- H + steer_leaf[li] after L15/L19.
            # The ADD node output is what flows to the next layer AND what
            # sampled_ptrs reads (step7's sample hook likewise reads the
            # tensor after the steerer returns it). +2 nodes, 669 -> 671.
            if li in STEER_LAYERS:
                H = b.ggml_add(self.ctx, H, self.steer_leaf[li])
                nodes_all[f"L{li}-steer"] = H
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
        # --- GATED-STEER (new): set steer leaves BEFORE graph_compute. ---
        if self._set_steer_leaves(pos):
            self.steer_active_steps += 1
            if self._episode_start is not None:
                self._episode_steered_steps += 1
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
        # --- GATED-STEER (new): host-side gate from the read-back h19. ---
        # Pre-trigger the leaf is zero, so this h19 == unsteered h19 and the
        # gate sees clean values. In gated mode the gate LATCHES (never
        # unlatches); in p3 mode it exits (recover/fixed) and re-arms, so a
        # later episode can fire. While steering is on, the recorded o19
        # carries a +alpha*(v_orthj19 . dw_orthj19) ~= +0.18 offset from the
        # L19 steer term itself -- small vs the 1.1 hysteresis band, so a
        # recover exit still means genuine recovery.
        h19 = sampled[GATE_LAYER]
        o19 = float(np.dot(h19.astype(np.float64), self.dw_orthj19.astype(np.float64)))
        self.o19_window.append(o19)
        win64 = float(np.mean(self.o19_window))
        self.o19_series.append(o19)
        self.o19_win64_series.append(win64)
        self.o19_winlen_series.append(len(self.o19_window))
        if self.strategy in ("gated", "p3"):
            if not self.latched and pos >= self.gate_min_t and win64 <= self.gate_thresh:
                self.latched = True
                if self.trigger_pos is None:
                    self.trigger_pos = pos
                self._episode_start = pos
                self._episode_steered_steps = 0
                print(f"[gate] TRIGGER t={pos} o19_win64={win64:.4f} <= {self.gate_thresh}", flush=True)
            elif self.latched and self.strategy == "p3":
                # P3 exit: leave steering on only until the trajectory
                # recovers (or the fixed steered-step budget is spent), then
                # turn off and re-arm -- the gate can fire a later episode.
                exit_reason = None
                if self.exit_mode == "recover" and win64 >= self.exit_recover_thresh:
                    exit_reason = "recover"
                elif self.exit_mode == "fixed" and self._episode_steered_steps >= self.exit_steps:
                    exit_reason = "fixed"
                if exit_reason is not None:
                    self.latched = False
                    self.episodes.append({"t_on": self._episode_start, "t_off": pos,
                                          "exit_reason": exit_reason,
                                          "steered_steps": self._episode_steered_steps})
                    print(f"[gate] EXIT t={pos} reason={exit_reason} o19_win64={win64:.4f} "
                          f"episode_steered_steps={self._episode_steered_steps}", flush=True)
                    self._episode_start = None
                    self._episode_steered_steps = 0
        elif (self.strategy == "none" and self.would_trigger_pos is None
                and pos >= self.gate_min_t and win64 <= self.gate_thresh):
            self.would_trigger_pos = pos
            print(f"[gate] WOULD-TRIGGER t={pos} o19_win64={win64:.4f} <= {self.gate_thresh} (none mode: steering stays off)", flush=True)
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

    def finalize_episodes(self, last_pos: int) -> None:
        """Close any still-open episode at end of generation (t_off None)."""
        if self._episode_start is not None:
            self.episodes.append({"t_on": self._episode_start, "t_off": None,
                                  "exit_reason": "still-on-at-end",
                                  "steered_steps": self._episode_steered_steps})
            self._episode_start = None
            self._episode_steered_steps = 0

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
            self.buf = None
        if self.ctx:
            self.b.ggml_free(self.ctx)
            self.ctx = None


def build_prompts(tok, task_row):
    """Verbatim copy of step3-golden-decode-vk.py build_prompts."""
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


def load_focus_tasks():
    """raw30_focus 22 task ids in step7 summary order."""
    if STEP7_FOCUS_SUMMARY.exists():
        rows = json.loads(STEP7_FOCUS_SUMMARY.read_text(encoding="utf-8"))["tasks"]
        ids = [r["task_id"] for r in rows]
        assert len(ids) == 22, f"step7 focus summary has {len(ids)} tasks, expected 22"
        return ids, str(STEP7_FOCUS_SUMMARY)
    return list(FOCUS_FALLBACK), "hardcoded fallback (step7 summary missing)"


def load_vectors(path: Path):
    """Load + verify gated-steer-vectors.npz. Returns (steer_vecs, dw_orthj19)."""
    z = np.load(str(path))
    need = ("trig_orthj_15", "trig_orthj_19", "dw_orthj_15", "dw_orthj_19",
            "u_astra_15", "u_astra_19")
    for k in need:
        assert k in z, f"vectors npz missing key {k}"
        assert z[k].shape == (1024,), f"{k} shape {z[k].shape} != (1024,)"
        assert abs(float(np.linalg.norm(z[k])) - 1.0) < 1e-5, f"{k} not unit norm"
    steer_vecs = {15: z["trig_orthj_15"].astype(np.float32),
                  19: z["trig_orthj_19"].astype(np.float32)}
    return steer_vecs, z["dw_orthj_19"].astype(np.float32)


def run_task(vk, ALL, emb, w_final, tok, tasks_by_id, task_id, args, out_dir, steer_vecs, dw_orthj19):
    """One raw30_focus task: prefill validation (step3 rules) + gated decode.
    Returns the per-task summary dict. Never raises for a failed validation
    (records it and lets the pilot continue to the next task)."""
    t_start = time.perf_counter()
    row = tasks_by_id[task_id]
    prompts = build_prompts(tok, row)
    prompt_ids = prompts[args.mode]
    P = len(prompt_ids)
    Tmax = P + MAX_NEW
    think_end_id = int(tok.convert_tokens_to_ids("</think>"))
    summ: dict[str, Any] = {
        "strategy": args.strategy, "mode": args.mode, "task": task_id,
        "prompt_len": P, "alpha": args.alpha, "gate_thresh": args.gate_thresh,
        "gate_min_t": args.gate_min_t, "gate_window": args.gate_window,
        "vectors": str(args.vectors), "trigger_pos": None, "trigger_gen_step": None,
        "would_trigger_pos": None, "would_trigger_gen_step": None,
    }
    print(f"[gated] strategy={args.strategy} mode={args.mode} task={task_id} prompt_len={P} Tmax={Tmax}", flush=True)
    pre_path = out_dir / f"step3-prefill-{args.mode}-{task_id}.npz"
    if not args.no_prefill:
        t0 = time.perf_counter()
        res = fm.ResidentFullModel(vk, ALL, emb, w_final)
        res.bind(P)
        print(f"[prefill] bind_ms={(time.perf_counter() - t0) * 1e3:.0f} nodes={res.n_nodes} "
              f"weight_MiB={res.weight_bytes / 1048576:.1f}", flush=True)
        _, logits_vk, sampled_vk = res.run(prompt_ids)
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
    dec = GatedDecodeFullModel(vk, ALL, emb, w_final, Tmax, steer_vecs, dw_orthj19,
                               alpha=args.alpha, gate_thresh=args.gate_thresh,
                               gate_min_t=args.gate_min_t, gate_window=args.gate_window,
                               strategy=args.strategy, prompt_len=P,
                               exit_mode=args.exit, exit_steps=args.exit_steps)
    dec.bind()
    free1, _ = vk.free_mib()
    print(f"[decode] bind_ms={(time.perf_counter() - t0) * 1e3:.0f} alloc_ms={dec.alloc_ms:.0f} "
          f"nodes={dec.n_nodes} weight_MiB={dec.weight_bytes / 1048576:.1f} free_after={free1:.0f}", flush=True)
    # Feed validation (step3 rules). In always-on mode the last feed position
    # (P-1) IS steered, so it is excluded from the gate statistics (recorded).
    val_excl_last = (args.strategy == "always")
    val_pos = list(range(P - 1)) if val_excl_last else list(range(P))
    val_max, val_top1, val_samp = [], [], []
    t_feed0 = time.perf_counter()
    logits_cur, sampled_cur = None, None
    for p in range(P):
        logits_cur, sampled_cur = dec.step(prompt_ids[p], p)
        if p not in val_pos:
            continue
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
    flip_pos = [int(val_pos[i]) for i, ok in enumerate(val_top1) if not ok]
    print(f"[feed-validate] positions={len(val_pos)} top1_agree={agree:.4f} flips={n_flip} flip_pos={flip_pos[:20]} "
          f"logits_maxabs max={val_max.max():.3e} median={np.median(val_max):.3e} p95={np.percentile(val_max, 95):.3e} "
          f"feed_s={feed_s:.1f} ms_per_step={feed_s / len(val_pos) * 1e3:.1f}", flush=True)
    if val_samp:
        print(f"[feed-validate] sampled_maxabs max={max(val_samp):.3e} median={float(np.median(val_samp)):.3e}", flush=True)
    summ.update({
        "feed_top1_agree": agree, "feed_n_flip": n_flip, "feed_flip_pos": flip_pos,
        "feed_logits_maxabs_max": float(val_max.max()),
        "feed_logits_maxabs_median": float(np.median(val_max)),
        "feed_logits_maxabs_p95": float(np.percentile(val_max, 95)),
        "feed_sampled_maxabs_max": (max(val_samp) if val_samp else None),
        "feed_validation_excluded_last_pos": val_excl_last, "feed_s": round(feed_s, 1),
    })
    (out_dir / f"{args.strategy}-{task_id}-validation.json").write_text(json.dumps({
        "strategy": args.strategy, "mode": args.mode, "task": task_id, "prompt_len": P,
        "top1_agree": agree, "n_flip": n_flip, "flip_pos": flip_pos,
        "logits_maxabs_max": float(val_max.max()),
        "logits_maxabs_median": float(np.median(val_max)),
        "logits_maxabs_p95": float(np.percentile(val_max, 95)),
        "sampled_maxabs_max": (max(val_samp) if val_samp else None),
        "feed_validation_excluded_last_pos": val_excl_last, "feed_s": round(feed_s, 1)}, indent=2), encoding="utf-8")
    if agree < 0.99 or val_max.max() > 5e-2:
        print("DECODE_VALIDATION_FAIL: decode does not match prefill; skipping generation for this task", flush=True)
        summ.update({"status": "feed_validation_fail", "pass": False, "new_tokens": 0,
                     "seconds": round(time.perf_counter() - t_start, 1)})
        dec.close()
        return summ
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
    dec.finalize_episodes(P + len(gen_ids) - 1)
    trigger_pos = dec.trigger_pos
    would_trigger_pos = dec.would_trigger_pos
    o19_arr = np.array(dec.o19_series, dtype=np.float32)
    o19w_arr = np.array(dec.o19_win64_series, dtype=np.float32)
    o19_pos = np.arange(len(dec.o19_series), dtype=np.int32)  # absolute positions 0..P+n_new-1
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
          f"truncated={truncated} trigger_pos={trigger_pos} gen_s={gen_s:.1f} median_step_ms={med_step:.1f}", flush=True)
    print(f"[gen] tests {'PASS' if passed else 'FAIL'} {n_ok}/{n_tot} fail_reason={fail_reason!r}", flush=True)
    (out_dir / f"{args.strategy}-{task_id}.txt").write_text(gen_text, encoding="utf-8")
    np.savez(out_dir / f"{args.strategy}-{task_id}.npz",
             gen_ids=np.array(gen_ids, dtype=np.int32),
             top256_probs=np.stack(top_probs) if top_probs else np.zeros((0, 256), np.float32),
             top256_idx=np.stack(top_idx) if top_idx else np.zeros((0, 256), np.int32),
             p_rest=np.array(p_rest, dtype=np.float32),
             residual_sampled=np.stack(residuals) if residuals else np.zeros((0, 6, 1024), np.float16),
             sampled_layers=np.array(SAMPLED, dtype=np.int32),
             o19=o19_arr, o19_win64=o19w_arr, o19_pos=o19_pos,
             trigger_pos=np.int32(-1 if trigger_pos is None else trigger_pos),
             would_trigger_pos=np.int32(-1 if would_trigger_pos is None else would_trigger_pos),
             ep_t_on=np.array([e["t_on"] for e in dec.episodes], dtype=np.int32),
             ep_t_off=np.array([-1 if e["t_off"] is None else e["t_off"] for e in dec.episodes], dtype=np.int32),
             ep_exit_reason=np.array([e["exit_reason"] for e in dec.episodes]),
             ep_steered_steps=np.array([e["steered_steps"] for e in dec.episodes], dtype=np.int32),
             generated_text=np.array(gen_text), code=np.array(code), passed=np.bool_(passed))
    summ.update({
        "status": "done", "pass": bool(passed), "tests_passed": f"{n_ok}/{n_tot}",
        "fail_reason": fail_reason, "seconds": round(gen_s, 1), "feed_s": round(feed_s, 1),
        "total_s": round(time.perf_counter() - t_start, 1), "new_tokens": n_new,
        "truncated": truncated, "stop_reason": stop_reason,
        "stopped_after_code": stopped_after_code, "ended_by_eos": ended_by_eos,
        "closed": closed, "close_step": close_step,
        "think_tokens": (close_step + 1) if close_step is not None else None,
        "code_closed_step": code_closed_step, "median_step_ms": round(med_step, 1),
        "feed_top1_agree": agree, "feed_logits_maxabs_max": float(val_max.max()),
        "last_token_id": gen_ids[-1] if gen_ids else None,
        "trigger_pos": trigger_pos,
        "would_trigger_pos": would_trigger_pos,
        "episodes": dec.episodes,
        "n_episodes": len(dec.episodes),
        "would_trigger_gen_step": (None if would_trigger_pos is None else would_trigger_pos - P),
        "trigger_gen_step": (None if trigger_pos is None else trigger_pos - P),
        "steer_active_steps": dec.steer_active_steps,
        "o19_min": float(o19_arr.min()) if len(o19_arr) else None,
        "o19_win64_min": float(o19w_arr.min()) if len(o19w_arr) else None,
        "o19_win64_at_trigger": (None if trigger_pos is None else float(o19w_arr[trigger_pos])),
    })
    (out_dir / f"{args.strategy}-{task_id}-summary.json").write_text(
        json.dumps(summ, indent=2), encoding="utf-8")
    print(f"[gated] {'PASS' if passed else 'FAIL'} {n_ok}/{n_tot} {n_new}t "
          f"closed={closed} think={close_step} stop={stop_reason} trigger={trigger_pos}", flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["none", "always", "gated", "p3"], default="gated",
                    help="shared with the P100 step7 side: none = leaf always zero (gate still logged), ""always = P1 fixed injection from t=0, gated = P2 latch at t>=512, o19_win64 <= -3.1, p3 = gated + exit/re-arm (see --exit)")
    ap.add_argument("--mode", choices=["raw", "qwen", "openai"], default="raw")
    ap.add_argument("--task-ids", default=None, help="comma-separated subset of the 22 focus tasks")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--vectors", type=Path, default=VECTORS_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-prefill", action="store_true",
                    help="reuse saved step3-prefill npz instead of re-running prefill")
    ap.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    ap.add_argument("--gate-thresh", type=float, default=GATE_THRESH_DEFAULT)
    ap.add_argument("--gate-min-t", type=int, default=GATE_MIN_T_DEFAULT)
    ap.add_argument("--gate-window", type=int, default=GATE_WINDOW_DEFAULT)
    ap.add_argument("--exit", choices=["recover", "fixed"], default="recover",
                    help="p3 exit sub-strategy only (ignored by none/always/gated): recover = exit when o19_win64 >= -2.0; ""fixed = exit after --exit-steps steered steps. rep8 exit is NOT implemented on the 590 side (no rep8 tracking in the decode loop).")
    ap.add_argument("--exit-steps", type=int, default=128,
                    help="fixed-exit budget in steered steps (try 64 / 128 / 256 as separate runs)")
    args = ap.parse_args()
    if args.exit == "fixed" and args.exit_steps <= 0:
        raise ValueError("--exit-steps must be positive for --exit fixed")
    if args.strategy == "none" and args.alpha != 0.0:
        print("[note] none mode: alpha is ignored (leaf always zero)", flush=True)
    t_start = time.perf_counter()
    focus_ids, focus_src = load_focus_tasks()
    print(f"[gated] focus tasks: {len(focus_ids)} from {focus_src}", flush=True)
    if args.task_ids:
        want = [t.strip() for t in args.task_ids.split(",") if t.strip()]
        unknown = [t for t in want if t not in focus_ids]
        assert not unknown, f"task-ids not in raw30_focus 22: {unknown}"
        focus_ids = want
    if args.limit is not None:
        focus_ids = focus_ids[: args.limit]
    steer_vecs, dw_orthj19 = load_vectors(args.vectors)
    print(f"[vectors] {args.vectors} trig_orthj_15/19 + dw_orthj_19 loaded "
          f"(unit norms verified); steer delta norm = alpha = {args.alpha}", flush=True)
    out_dir = args.out_dir if args.out_dir else WORK / "gated-steer"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    tasks = {t["task_id"]: t for t in json.loads((BASE_DIR / "livecodebench" / "tasks-100.json").read_text(encoding="utf-8"))}
    vk = fm.GgmlVk()
    free0, total0 = vk.free_mib()
    print(f"[gated] vk {vk.device_desc} free_MiB={free0:.0f} total_MiB={total0:.0f} ggml={vk.ggml_version}", flush=True)
    ALL, emb, w_final, layer_types, text_params = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    print(f"[gated] weights loaded text_params={text_params} load_s={(time.perf_counter() - t_start):.1f}", flush=True)
    results = []
    n_fail = 0
    for task_id in focus_ids:
        try:
            summ = run_task(vk, ALL, emb, w_final, tok, tasks, task_id, args, out_dir, steer_vecs, dw_orthj19)
        except Exception as exc:  # noqa: BLE001 - pilot robustness: record and continue
            print(f"[gated] TASK ERROR {task_id}: {exc!r}", flush=True)
            summ = {"strategy": args.strategy, "mode": args.mode, "task": task_id,
                    "status": "error", "error": repr(exc), "pass": False}
            n_fail += 1
        if summ.get("status") != "done":
            n_fail += 1
        results.append(summ)
    n_pass = sum(1 for r in results if r.get("pass"))
    n_trig = sum(1 for r in results if r.get("trigger_pos") is not None)
    agg = {"strategy": args.strategy, "mode": args.mode, "alpha": args.alpha,
           "gate_thresh": args.gate_thresh, "gate_min_t": args.gate_min_t,
           "gate_window": args.gate_window, "vectors": str(args.vectors),
           "tasks": [r["task"] for r in results], "n": len(results),
           "n_pass": n_pass, "n_triggered": n_trig, "n_failed_or_skipped": n_fail,
           "n_would_triggered": sum(1 for r in results if r.get("would_trigger_pos") is not None),
           "n_episodes": sum(len(r.get("episodes", [])) for r in results),
           "total_s": round(time.perf_counter() - t_start, 1), "results": results}
    (out_dir / f"summary-{args.strategy}.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"[gated] DONE strategy={args.strategy} n={len(results)} pass={n_pass} triggered={n_trig} "
          f"would_triggered={sum(1 for r in results if r.get('would_trigger_pos') is not None)} failed={n_fail} "
          f"total_s={time.perf_counter() - t_start:.1f}", flush=True)
    print("GATED_DONE", flush=True)
    return 2 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
