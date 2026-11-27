# layer-forward-vk.py -- M9: Qwen3.5-0.8B layer 3 (full_attention) forward on RX 590 Vulkan
# One resident graph per seq length: input RMSNorm -> QKV (joint q_proj split
# per-head into Q + gate, QK-norm before RoPE) -> RoPE -> decomposed attention
# -> sigmoid(gate) * attn_out -> o_proj -> residual -> RMSNorm -> MLP -> residual.
# Weights (real layer-3 BF16 safetensors, converted to F32 on host) are HtoD-uploaded
# ONCE in bind(); each call only swaps the input tensor.
#
# Wiring authority (PROGRESS.md §9, verified 2026-11-26, do NOT re-derive):
#   (1) transformers modeling_qwen3_5.py Qwen3_5Attention.forward (:781-814) +
#       Qwen3_5DecoderLayer.forward (:869-909) + Qwen3_5RMSNorm (:835-849):
#       q_proj (1024->4096) .view(M, 8, 512) chunked per-head dim=-1 into Q (first
#       256 of each 512-block) and gate (last 256); q_norm/k_norm are per-head
#       256-dim RMSNorm BEFORE RoPE; attn_out * sigmoid(gate) BEFORE o_proj;
#       RMSNorm weight is ZERO-CENTERED: y = rms(x) * (1 + w); pre-norm residuals.
#   (2) llama.cpp llama.cpp/src/models/qwen35.cpp build_layer_attn: same order
#       ("joint QG projection, QG split, Q norm, KV projection, K norm, RoPE,
#       attention"); Q/gate split is ggml_view_3d with stride 512 per head and
#       gate offset 256 -- i.e. per-head, NOT first-half/second-half of 4096.
#       gate_sigmoid = ggml_sigmoid(gate) after build_attn. build_norm applies
#       the stored weight as-is, so a GGUF conversion must bake the +1; our graph
#       applies (1 + w) explicitly from the HF weight (same math, transformers
#       is the authority here).
#   (3) M7/M8 verified call chain (mlp-resident-vk.py, attention-rope-vk.py):
#       ggml_mul_mat(A,B) = A @ B.T; alloc_ctx_tensors needs no_alloc=true;
#       RoPE = ggml_rope_ext(NEOX=2, n_dims=64, theta 1e7); GQA grouped broadcast;
#       causal mask = host 0/-inf tensor; V = cont(transpose(V)) before mul_mat.
#
# New nodes in M9 vs M8 (probed in subprocesses first, LAYER_PROBE=qnorm3d /
# sigmoid): ggml_sigmoid (gate) and ggml_mul of a 3d tensor by a 1d norm weight
# (QK-norm: rms_norm over ne0=256, weight (256,) broadcast over heads/tokens).
# If the 1d broadcast fails, the fallback is an expanded 3d weight leaf.
#
# Reference: torch CPU, same F32 weights (BF16->F32 on host), transformers math
# verbatim. No P100 model run, no CUDA: torch CPU only. History .npz files are
# whole-model layer-3 residuals (input depends on layers 0-2), so they CANNOT
# be the reference for a standalone layer-3 run -- torch CPU is the reference.
# A BF16 torch ref is also computed as a diagnostic (context only, not gating):
# it measures how far the F32 path sits from the true BF16 model.
#
# Inputs -- two tiers, both spelled out:
#   A: random N(0, 0.1) (M6/M7/M8 scale), seq 8/32/128, seed 777 stream.
#   B: real-token embedding input: AutoTokenizer (CPU, HF, local dir) tokenizes
#      a fixed paragraph; embed_tokens.weight[ids] (BF16->F32) is the layer
#      input. This is a realistic-magnitude input, NOT the true layer-3 input
#      (that would be the output of layers 0-2); it tests the layer on
#      embedding-scale activations. Tier B runs at seq 8 and 32 (prefixes).
import config  # local paths (see config.py)
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

BIN_DIR = str(config.GGML_BIN_DIR)
MODEL_DIR = str(config.MODEL_DIR)
LAYER = 3
PREFIX = "model.language_model.layers.3."
GGML_F32 = 0   # ggml.h:390
GGML_I32 = 26  # ggml.h:416
GGML_ROPE_TYPE_NEOX = 2  # ggml.h:251

HIDDEN = 1024
HEADS = 8
KV_HEADS = 2
HEAD_DIM = 256
ROT_DIM = 64
ROPE_THETA = 1e7
ROPE_N_CTX_ORIG = 262144
SCALE = 1.0 / 16.0
EPS = 1e-6
TOL = 2e-3  # same absolute tol as M7/M8 (F32 vs F32 torch CPU)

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
            ("ggml_swiglu_split", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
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


# ---------------- torch reference (transformers math, verbatim) ----------------

def _rope_cos_sin(M):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, ROT_DIM, 2, dtype=torch.float64) / ROT_DIM))
    pos = torch.arange(M, dtype=torch.float64)
    freqs = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return (torch.cat([cos, cos], dim=-1).to(torch.float32),
            torch.cat([sin, sin], dim=-1).to(torch.float32))


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rmsnorm_torch(x, w_eff):
    # Qwen3_5RMSNorm: _norm in float, weight is (1 + w) zero-centered.
    # w_eff is already (1 + w) in float32; result cast back to x.dtype.
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)
    return (y * w_eff.float()).to(x.dtype)


def _rope_torch(q_t, M):
    cos, sin = _rope_cos_sin(M)
    # transformers casts cos/sin to the hidden dtype (else a BF16 q would
    # promote to F32 here and break the later BF16 matmul dtypes).
    cos = cos.to(q_t.dtype).unsqueeze(1)
    sin = sin.to(q_t.dtype).unsqueeze(1)
    q_rot, q_pass = q_t[..., :ROT_DIM], q_t[..., ROT_DIM:]
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1)


def ref_layer(x_t, W):
    """Full Qwen3.5 full-attention decoder layer, transformers :781-814/:869-909.
    x_t: (M, 1024); W: dict of torch tensors (dtype = x_t.dtype)."""
    M = x_t.shape[0]
    w_in, w_post, w_qn, w_kn = W["w_in"], W["w_post"], W["w_qn"], W["w_kn"]
    h = _rmsnorm_torch(x_t, w_in)                                   # input_layernorm
    qfull = h @ W["Wq"].T                                           # (M, 4096)
    qg = qfull.view(M, HEADS, HEAD_DIM * 2)
    q = qg[..., :HEAD_DIM]                                          # per-head chunk
    gate = qg[..., HEAD_DIM:]
    q = _rope_torch(_rmsnorm_torch(q, w_qn), M)                     # q_norm, then RoPE
    k = _rope_torch(_rmsnorm_torch(
        (h @ W["Wk"].T).view(M, KV_HEADS, HEAD_DIM), w_kn), M)      # k_norm, RoPE
    v = (h @ W["Wv"].T).view(M, KV_HEADS, HEAD_DIM)
    q = q.transpose(0, 1)                                           # (8, M, 256)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)
    k_rep = k.repeat_interleave(HEADS // KV_HEADS, dim=0)
    v_rep = v.repeat_interleave(HEADS // KV_HEADS, dim=0)
    attn = torch.matmul(q, k_rep.transpose(1, 2)) * SCALE           # (8, M, M)
    causal = torch.triu(torch.ones(M, M, dtype=torch.bool), diagonal=1)
    attn = attn.masked_fill(causal, float("-inf"))
    attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(attn, v_rep)                                 # (8, M, 256)
    out = out.transpose(0, 1).reshape(M, HEADS * HEAD_DIM)
    out = out * torch.sigmoid(gate.reshape(M, HEADS * HEAD_DIM))    # gate BEFORE o_proj
    out = out @ W["Wo"].T
    r1 = x_t + out                                                  # residual 1
    h2 = _rmsnorm_torch(r1, w_post)                                 # post_attention_layernorm
    mlp = (F.silu(h2 @ W["Wg"].T) * (h2 @ W["Wu"].T)) @ W["Wd"].T
    return r1 + mlp                                                # residual 2


# ---------------- weight loading (real layer-3 safetensors) ----------------

def load_layer_weights():
    path = os.path.join(MODEL_DIR, "model.safetensors-00001-of-00001.safetensors")
    with open(os.path.join(MODEL_DIR, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    assert tc["layer_types"][LAYER] == "full_attention", \
        f"layer {LAYER} is {tc['layer_types'][LAYER]}, not full_attention -- STOP"
    assert tc["attn_output_gate"] is True
    names = ["input_layernorm.weight", "post_attention_layernorm.weight",
             "self_attn.q_proj.weight", "self_attn.k_proj.weight",
             "self_attn.v_proj.weight", "self_attn.o_proj.weight",
             "self_attn.q_norm.weight", "self_attn.k_norm.weight",
             "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
    raw = {}
    with safe_open(path, framework="pt") as h:
        for n in names:
            raw[n] = h.get_tensor(PREFIX + n)
    # Expected shapes (torch Linear weight layout: (out_features, in_features)).
    expected = {
        "input_layernorm.weight": (1024,),
        "post_attention_layernorm.weight": (1024,),
        "self_attn.q_proj.weight": (4096, 1024),
        "self_attn.k_proj.weight": (512, 1024),
        "self_attn.v_proj.weight": (512, 1024),
        "self_attn.o_proj.weight": (1024, 2048),
        "self_attn.q_norm.weight": (256,),
        "self_attn.k_norm.weight": (256,),
        "mlp.gate_proj.weight": (3584, 1024),
        "mlp.up_proj.weight": (3584, 1024),
        "mlp.down_proj.weight": (1024, 3584),
    }
    print("[layer3-weights] file: model.safetensors-00001-of-00001.safetensors "
          f"({os.path.getsize(path)} bytes, F:)")
    for n in names:
        t = raw[n]
        ok = tuple(t.shape) == expected[n]
        print(f"[layer3-weights] {PREFIX + n} shape={tuple(t.shape)} "
              f"dtype={t.dtype} expected={expected[n]} match={ok}")
        assert ok, f"shape mismatch on {n}: {tuple(t.shape)} != {expected[n]}"
    # q_proj per-head split (transformers :781-782 chunk, llama.cpp view_3d):
    # rows h*512..h*512+255 -> Q, rows h*512+256..h*512+511 -> gate.
    Wq_full = raw["self_attn.q_proj.weight"].float().numpy()
    idx_q, idx_g = [], []
    for hh in range(HEADS):
        idx_q += list(range(hh * 512, hh * 512 + 256))
        idx_g += list(range(hh * 512 + 256, hh * 512 + 512))
    # Projection weights are stored here TRANSPOSED to (in, out) -- the M6/M7/M8
    # convention: mm_leaf / resident leaves take W as (K=in, N=out), build a
    # ggml leaf ne=[K, N] and upload data W.T (M6-verified: ggml_mul_mat(A,B)
    # then equals torch X @ W). Torch safetensors weights are (out, in), so a
    # plain (out, in) array passed to mm_leaf swaps ne0/ne1: the resident
    # graph then constructs but reads scrambled weights, and the rebuild path
    # aborts in ggml_can_mul_mat (t0->ne[0] != t1->ne[0]). That is exactly the
    # first-run failure (resident seq 8 diff ~ ref scale; rebuild assert at
    # ggml.c:3282). Wq_full stays (out, in) for the torch reference.
    W = {
        "Wq_Q": np.ascontiguousarray(Wq_full[idx_q].T),   # (1024, 2048) Q rows
        "Wq_G": np.ascontiguousarray(Wq_full[idx_g].T),   # (1024, 2048) gate rows
        "Wq_full": Wq_full,              # (4096, 1024) for the torch ref
        "Wk": np.ascontiguousarray(raw["self_attn.k_proj.weight"].float().numpy().T),
        "Wv": np.ascontiguousarray(raw["self_attn.v_proj.weight"].float().numpy().T),
        "Wo": np.ascontiguousarray(raw["self_attn.o_proj.weight"].float().numpy().T),
        "Wg": np.ascontiguousarray(raw["mlp.gate_proj.weight"].float().numpy().T),
        "Wu": np.ascontiguousarray(raw["mlp.up_proj.weight"].float().numpy().T),
        "Wd": np.ascontiguousarray(raw["mlp.down_proj.weight"].float().numpy().T),
        # RMSNorm effective weights: (1 + w), zero-centered (transformers :848).
        "w_in": 1.0 + raw["input_layernorm.weight"].float().numpy(),
        "w_post": 1.0 + raw["post_attention_layernorm.weight"].float().numpy(),
        "w_qn": 1.0 + raw["self_attn.q_norm.weight"].float().numpy(),
        "w_kn": 1.0 + raw["self_attn.k_norm.weight"].float().numpy(),
        "raw_bf16": raw,                 # kept for the BF16 diagnostic ref
    }
    nbytes = sum(int(a.nbytes) for a in
                 [W["Wq_Q"], W["Wq_G"], W["Wk"], W["Wv"], W["Wo"],
                  W["Wg"], W["Wu"], W["Wd"], W["w_in"], W["w_post"],
                  W["w_qn"], W["w_kn"]])
    # Q rows + G rows = the full 4096-row q_proj, counted once (no duplicate).
    print(f"[layer3-weights] F32 resident weight bytes={nbytes} "
          f"({nbytes / 1048576:.1f} MiB)")
    return W, cfg


def torch_weights(W):
    """Torch F32 dict for ref_layer (same F32 values as the Vulkan graph).
    W stores projections transposed to (in, out); transpose back to the torch
    (out, in) layout the reference matmuls expect."""
    return {
        "Wq": torch.from_numpy(W["Wq_full"]),
        "Wk": torch.from_numpy(np.ascontiguousarray(W["Wk"].T)),
        "Wv": torch.from_numpy(np.ascontiguousarray(W["Wv"].T)),
        "Wo": torch.from_numpy(np.ascontiguousarray(W["Wo"].T)),
        "Wg": torch.from_numpy(np.ascontiguousarray(W["Wg"].T)),
        "Wu": torch.from_numpy(np.ascontiguousarray(W["Wu"].T)),
        "Wd": torch.from_numpy(np.ascontiguousarray(W["Wd"].T)),
        "w_in": torch.from_numpy(W["w_in"]),
        "w_post": torch.from_numpy(W["w_post"]),
        "w_qn": torch.from_numpy(W["w_qn"]),
        "w_kn": torch.from_numpy(W["w_kn"]),
    }


def torch_weights_bf16(W):
    """Torch BF16 dict: the true model dtype (diagnostic only, not gating)."""
    raw = W["raw_bf16"]
    return {
        "Wq": raw["self_attn.q_proj.weight"],
        "Wk": raw["self_attn.k_proj.weight"],
        "Wv": raw["self_attn.v_proj.weight"],
        "Wo": raw["self_attn.o_proj.weight"],
        "Wg": raw["mlp.gate_proj.weight"],
        "Wu": raw["mlp.up_proj.weight"],
        "Wd": raw["mlp.down_proj.weight"],
        # (1 + w) computed in float32, then cast to BF16 like transformers
        # does (output = norm_f32 * (1+w_f32), then .type_as(x)).
        "w_in": torch.from_numpy(W["w_in"]).to(torch.bfloat16),
        "w_post": torch.from_numpy(W["w_post"]).to(torch.bfloat16),
        "w_qn": torch.from_numpy(W["w_qn"]).to(torch.bfloat16),
        "w_kn": torch.from_numpy(W["w_kn"]).to(torch.bfloat16),
    }


# ---------------- ggml graph ----------------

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


def rope_node(vk, ctx, x3, pos_ptr):
    return vk.base.ggml_rope_ext(ctx, x3, pos_ptr, None, ROT_DIM,
                                 GGML_ROPE_TYPE_NEOX, ROPE_N_CTX_ORIG,
                                 float(ROPE_THETA), 1.0, 0.0, 1.0, 32.0, 1.0)


def causal_mask_np(M):
    q = np.arange(M)[:, None]
    k = np.arange(M)[None, :]
    return np.where(k > q, -np.inf, 0.0).astype(np.float32)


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


def mm_leaf(g, W):
    """Weight leaf: ggml ne=[K, N], data W.T (M6 layout). W is (K, N)."""
    K, N = W.shape
    return g.t2d(GGML_F32, K, N, np.ascontiguousarray(W.T.astype(np.float32)))


def layer_fwd_rebuild(vk, X, W, qnorm_1d=True):
    """Full layer 3, graph rebuilt per call (correctness + rebuild baseline)."""
    M = X.shape[0]
    with Graph(vk) as g:
        Aq = mm_leaf(g, W["Wq_Q"])
        Ag = mm_leaf(g, W["Wq_G"])
        Ak = mm_leaf(g, W["Wk"])
        Av = mm_leaf(g, W["Wv"])
        Ao = mm_leaf(g, W["Wo"])
        Amlpg = mm_leaf(g, W["Wg"])
        Amlpu = mm_leaf(g, W["Wu"])
        Amlpd = mm_leaf(g, W["Wd"])
        Wn_in = g.t1d(GGML_F32, HIDDEN, W["w_in"])
        Wn_post = g.t1d(GGML_F32, HIDDEN, W["w_post"])
        if qnorm_1d:
            Wn_q = g.t1d(GGML_F32, HEAD_DIM, W["w_qn"])
            Wn_k = g.t1d(GGML_F32, HEAD_DIM, W["w_kn"])
        else:
            Wn_q = g.t3d(GGML_F32, HEAD_DIM, HEADS, M,
                         np.tile(W["w_qn"][:, None, None], (1, HEADS, M)))
            Wn_k = g.t3d(GGML_F32, HEAD_DIM, KV_HEADS, M,
                         np.tile(W["w_kn"][:, None, None], (1, KV_HEADS, M)))
        B = g.t2d(GGML_F32, HIDDEN, M, np.ascontiguousarray(X))
        pos = g.t2d(GGML_I32, M, 1, np.arange(M, dtype=np.int32))
        mask = g.t2d(GGML_F32, M, M, causal_mask_np(M))
        Y, nodes = layer_graph_nodes(vk, g.ctx, B, Aq, Ag, Ak, Av, Ao,
                                     Amlpg, Amlpu, Amlpd, Wn_in, Wn_post,
                                     Wn_q, Wn_k, pos, mask, M)
        for name, node in nodes.items():
            if not vk.supports(node):
                raise RuntimeError(f"supports_op({name}) == false on Vulkan")
        return g.run(Y, (M, HIDDEN), np.float32)


# ---------------- resident layer (M7/M8 pattern) ----------------

class ResidentLayer:
    """One backend/ctx/graph/buffer per seq length. All layer-3 weights,
    pos and the causal mask are uploaded once in bind(); per call only the
    input X is swapped."""

    def __init__(self, vk, W, qnorm_1d=True):
        self.vk = vk
        self.b = vk.base
        self.qnorm_1d = qnorm_1d
        self.ctx = self.b.ggml_init(GgmlInitParams(16 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.graph = None
        self.M = None
        self._bind_leaves = []  # (ptr, array) uploaded in bind() (M-dependent)
        self.Aq = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, HEADS * HEAD_DIM)
        self.Ag = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, HEADS * HEAD_DIM)
        self.Ak = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, KV_HEADS * HEAD_DIM)
        self.Av = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, KV_HEADS * HEAD_DIM)
        self.Ao = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HEADS * HEAD_DIM, HIDDEN)
        self.Amlpg = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, 3584)
        self.Amlpu = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, 3584)
        self.Amlpd = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, 3584, HIDDEN)
        self.Wn_in = self.b.ggml_new_tensor_1d(self.ctx, GGML_F32, HIDDEN)
        self.Wn_post = self.b.ggml_new_tensor_1d(self.ctx, GGML_F32, HIDDEN)
        self.Wn_q = self.b.ggml_new_tensor_1d(self.ctx, GGML_F32, HEAD_DIM)
        self.Wn_k = self.b.ggml_new_tensor_1d(self.ctx, GGML_F32, HEAD_DIM)
        self._wq_q_t = np.ascontiguousarray(W["Wq_Q"].T.astype(np.float32))
        self._wq_g_t = np.ascontiguousarray(W["Wq_G"].T.astype(np.float32))
        self._wk_t = np.ascontiguousarray(W["Wk"].T.astype(np.float32))
        self._wv_t = np.ascontiguousarray(W["Wv"].T.astype(np.float32))
        self._wo_t = np.ascontiguousarray(W["Wo"].T.astype(np.float32))
        self._wg_t = np.ascontiguousarray(W["Wg"].T.astype(np.float32))
        self._wu_t = np.ascontiguousarray(W["Wu"].T.astype(np.float32))
        self._wd_t = np.ascontiguousarray(W["Wd"].T.astype(np.float32))
        self._w_in = np.ascontiguousarray(W["w_in"].astype(np.float32))
        self._w_post = np.ascontiguousarray(W["w_post"].astype(np.float32))
        self._w_qn = np.ascontiguousarray(W["w_qn"].astype(np.float32))
        self._w_kn = np.ascontiguousarray(W["w_kn"].astype(np.float32))
        self.weight_bytes = (self._wq_q_t.nbytes + self._wq_g_t.nbytes
                             + self._wk_t.nbytes + self._wv_t.nbytes
                             + self._wo_t.nbytes + self._wg_t.nbytes
                             + self._wu_t.nbytes + self._wd_t.nbytes
                             + self._w_in.nbytes + self._w_post.nbytes
                             + self._w_qn.nbytes + self._w_kn.nbytes)

    def bind(self, M):
        b = self.b
        if self.graph is not None:
            raise RuntimeError("bind() called twice on one ResidentLayer; "
                               "make one instance per seq length")
        self.M = M
        self.B = b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, M)
        self.pos = b.ggml_new_tensor_1d(self.ctx, GGML_I32, M)
        self._pos = np.arange(M, dtype=np.int32)
        self.mask = b.ggml_new_tensor_2d(self.ctx, GGML_F32, M, M)
        self._mask = causal_mask_np(M)
        if self.qnorm_1d:
            wn_q, wn_k = self.Wn_q, self.Wn_k
        else:
            # Fallback: expanded 3d norm-weight leaves (M-dependent).
            wn_q = b.ggml_new_tensor_3d(self.ctx, GGML_F32, HEAD_DIM, HEADS, M)
            wn_k = b.ggml_new_tensor_3d(self.ctx, GGML_F32, HEAD_DIM, KV_HEADS, M)
            self._bind_leaves.append(
                (wn_q, np.ascontiguousarray(
                    np.tile(self._w_qn[:, None, None], (1, HEADS, M)))))
            self._bind_leaves.append(
                (wn_k, np.ascontiguousarray(
                    np.tile(self._w_kn[:, None, None], (1, KV_HEADS, M)))))
        Y, nodes = layer_graph_nodes(self.vk, self.ctx, self.B, self.Aq,
                                     self.Ag, self.Ak, self.Av, self.Ao,
                                     self.Amlpg, self.Amlpu, self.Amlpd,
                                     self.Wn_in, self.Wn_post, wn_q, wn_k,
                                     self.pos, self.mask, M)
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
        for ptr, arr in ((self.Aq, self._wq_q_t), (self.Ag, self._wq_g_t),
                         (self.Ak, self._wk_t), (self.Av, self._wv_t),
                         (self.Ao, self._wo_t), (self.Amlpg, self._wg_t),
                         (self.Amlpu, self._wu_t), (self.Amlpd, self._wd_t),
                         (self.Wn_in, self._w_in), (self.Wn_post, self._w_post),
                         (self.Wn_q, self._w_qn), (self.Wn_k, self._w_kn)):
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        for ptr, arr in self._bind_leaves:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        b.ggml_backend_tensor_set(self.pos, self._pos.ctypes.data_as(ctypes.c_void_p),
                                  0, self._pos.nbytes)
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


def run_probe_subprocess(vk, probe_name):
    env = dict(os.environ)
    env["LAYER_PROBE"] = probe_name
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__)],
                           env=env, capture_output=True, text=True, timeout=300)
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])
        print(f"[probe-subprocess {probe_name}] returncode={r.returncode} tail: {tail}")
        return r.returncode == 0 and "pass=True" in r.stdout
    except Exception as e:
        print(f"[probe-subprocess {probe_name}] harness error: {type(e).__name__}: {e}")
        return False


# ---------------- probes (subprocess-isolated new nodes) ----------------

def probe_qnorm3d(vk):
    # 3d rms_norm + 1d weight broadcast: (M, heads, 256) -> rms over 256 * w.
    rng = np.random.default_rng(777)
    M, H = 8, 2
    X = rng.standard_normal((M, H, HEAD_DIM)).astype(np.float32) * 0.1
    w = (1.0 + rng.standard_normal(HEAD_DIM).astype(np.float32) * 0.05)
    ref = _rmsnorm_torch(torch.from_numpy(X), torch.from_numpy(w)).numpy()
    with Graph(vk) as g:
        leaf = g.t2d(GGML_F32, H * HEAD_DIM, M,
                     np.ascontiguousarray(X.reshape(M, H * HEAD_DIM)))
        x3 = g.b.ggml_reshape_3d(g.ctx, leaf, HEAD_DIM, H, M)
        Rn = g.b.ggml_rms_norm(g.ctx, x3, ctypes.c_float(EPS))
        Wt = g.t1d(GGML_F32, HEAD_DIM, w)
        Y = g.b.ggml_mul(g.ctx, Rn, Wt)
        if not vk.supports(Y):
            print("[probe-qnorm3d-1d] supports_op(mul-3d-x-1d)==false pass=False")
            return 1
        out = g.run(Y, (M, H * HEAD_DIM), np.float32).reshape(M, H, HEAD_DIM)
    ok = check("probe-qnorm3d-1d", out, ref, 1e-5, True, None,
               "rms_norm(3d) * w(1d) broadcast")
    return 0 if ok else 1


def probe_sigmoid(vk):
    rng = np.random.default_rng(777)
    M = 8
    X = rng.standard_normal((M, HEADS * HEAD_DIM)).astype(np.float32) * 0.5
    ref = torch.sigmoid(torch.from_numpy(X)).numpy()
    with Graph(vk) as g:
        leaf = g.t2d(GGML_F32, HEADS * HEAD_DIM, M, np.ascontiguousarray(X))
        Y = g.b.ggml_sigmoid(g.ctx, leaf)
        if not vk.supports(Y):
            print("[probe-sigmoid] supports_op(sigmoid)==false pass=False")
            return 1
        out = g.run(Y, (M, HEADS * HEAD_DIM), np.float32)
    ok = check("probe-sigmoid", out, ref, 1e-6, True, None, "ggml_sigmoid F32")
    return 0 if ok else 1


# ---------------- tier B: real-token embedding input ----------------

EMBED_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "A geometric sequence is a sequence of numbers where each term after the first "
    "is found by multiplying the previous term by a fixed number called the ratio."
)


def embedding_inputs(W):
    """Tokenize EMBED_TEXT on CPU (HF, local dir only), return (ids, X_emb).
    X_emb is (n_tok, 1024) F32 from embed_tokens.weight[ids]."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tok(EMBED_TEXT, add_special_tokens=False)["input_ids"]
    print(f"[tierB] text tokens={len(ids)} ids[:8]={ids[:8]}")
    path = os.path.join(MODEL_DIR, "model.safetensors-00001-of-00001.safetensors")
    with safe_open(path, framework="pt") as h:
        emb = h.get_tensor("model.language_model.embed_tokens.weight")
    print(f"[tierB] embed_tokens.weight shape={tuple(emb.shape)} dtype={emb.dtype}")
    X = emb[torch.tensor(ids)].float().numpy()
    print(f"[tierB] embedding input: shape={X.shape} absmax={np.abs(X).max():.3e} "
          f"rms={float(np.sqrt((X.astype(np.float64) ** 2).mean())):.3e}")
    return ids, X


# ---------------- main ----------------

def main():
    vk = GgmlVk()
    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}")
    print(f"ggml_version={vk.ggml_version}")
    free0, total0 = vk.free_mib()
    print(f"vk_device_count={vk.device_count} vk_device_0={vk.device_desc} "
          f"backend_is_vk={vk.is_vk} free_MiB={free0:.0f} total_MiB={total0:.0f}")
    print("M9: Qwen3.5-0.8B layer 3 (full_attention) resident forward, real weights; "
          "torch CPU ref (F32, transformers math); tol 2e-3")

    probe = os.environ.get("LAYER_PROBE")
    if probe == "qnorm3d":
        return probe_qnorm3d(vk)
    if probe == "sigmoid":
        return probe_sigmoid(vk)
    if probe:
        print(f"[probe] unknown LAYER_PROBE={probe}")
        return 2

    W, cfg = load_layer_weights()
    Wt = torch_weights(W)
    rng = np.random.default_rng(777)
    all_ok = True

    # ---- 0. New-node probes, subprocess-isolated (gate the resident build) ----
    qnorm_1d = run_probe_subprocess(vk, "qnorm3d")
    print(f"[qnorm-variant] use_1d_weight={qnorm_1d} "
          f"(False = expanded 3d weight fallback)")
    all_ok &= qnorm_1d or True  # fallback exists; the probe only selects variant
    sig_ok = run_probe_subprocess(vk, "sigmoid")
    print(f"[sigmoid-probe] pass={sig_ok}")
    all_ok &= sig_ok

    # ---- 1. Tier A: random input, resident layer, seq 8/32/128 ----
    residents = {}
    for M in (8, 32, 128):
        X0 = rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1
        ref = ref_layer(torch.from_numpy(X0), Wt).numpy()
        free_before, _ = vk.free_mib()
        res = ResidentLayer(vk, W, qnorm_1d=qnorm_1d)
        res.bind(M)
        free_after, _ = vk.free_mib()
        out0 = res.run(X0)
        all_ok &= check(f"layer3-resident-f32-{M}x1024", out0, ref, TOL, True,
                        None, f"resident weights={res.weight_bytes / 1048576:.1f}MiB "
                        f"free_delta={free_before - free_after:.1f}MiB")
        # Input-swap check: X1, then X0 again must be bit-identical.
        X1 = rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1
        ref1 = ref_layer(torch.from_numpy(X1), Wt).numpy()
        out1 = res.run(X1)
        all_ok &= check(f"layer3-resident-f32-{M}x1024-input2", out1, ref1, TOL,
                        True, None, "swapped input, same graph")
        out0b = res.run(X0)
        swap_diff = float(np.abs(out0b.astype(np.float64)
                                 - out0.astype(np.float64)).max())
        ok_swap = swap_diff == 0.0
        print(f"[layer3-resident-swap-{M}x1024] rerun_X0_max_abs_diff_vs_first="
              f"{swap_diff:.3e} pass={ok_swap} (must be exactly 0.0)")
        all_ok &= ok_swap

        # ---- 2. Timing: resident median + stage split, same instance ----
        med, ts = timed(lambda: res.run(
            rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1),
            n_warm=3, n_timed=10)
        print(f"[layer3-resident-timing-{M}x1024] resident_median_ms={med:.2f} "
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
        print(f"[layer3-resident-stages-{M}x1024] set_HtoD_ms={s_med[0]:.2f} "
              f"compute_ms={s_med[1]:.2f} get_DtoH_ms={s_med[2]:.2f} "
              f"sum_ms={sum(s_med):.2f} transfer_share="
              f"{(s_med[0] + s_med[2]) / sum(s_med) * 100:.0f}% "
              f"(medians, warmup=3 timed=10)")
        residents[M] = res

        # ---- 3. Rebuild baseline for the same shapes/weights (M6/M8 method) ----
        def rebuild_once():
            return layer_fwd_rebuild(vk, X0, W, qnorm_1d=qnorm_1d)
        med_re, ts_re = timed(rebuild_once, n_warm=2, n_timed=5)
        print(f"[layer3-rebuild-timing-{M}x1024] rebuild_median_ms={med_re:.2f} "
              f"min_ms={min(ts_re):.2f} max_ms={max(ts_re):.2f} "
              f"speedup_vs_resident={med_re / med:.2f}x "
              f"(warmup=2 timed=5; resident median {med:.2f} ms from above)")

    # ---- 4. Tier B: real-token embedding input (seq 8 and 32 prefixes) ----
    ids, X_emb = embedding_inputs(W)
    assert len(ids) >= 32, f"embed text only tokenized to {len(ids)} tokens, need >=32"
    for M in (8, 32):
        Xb = X_emb[:M]
        ref_b = ref_layer(torch.from_numpy(Xb), Wt).numpy()
        out_b = residents[M].run(Xb)
        all_ok &= check(f"layer3-resident-embed-{M}x1024", out_b, ref_b, TOL,
                        True, None, "real-token embedding input (prefix)")
    # BF16 diagnostic (context only, does NOT gate ALL_PASS): how far is the
    # F32 Vulkan path from the true BF16 model on the same embedding input?
    Wb = torch_weights_bf16(W)
    Xb32 = torch.from_numpy(X_emb[:32]).to(torch.bfloat16)
    ref_f32_32 = ref_layer(torch.from_numpy(X_emb[:32]), Wt).numpy()
    ref_bf16_32 = ref_layer(Xb32, Wb).float().numpy()
    d_bf16 = float(np.abs(ref_bf16_32.astype(np.float64)
                         - ref_f32_32.astype(np.float64)).max())
    out_b32 = residents[32].run(X_emb[:32])
    d_vk_bf16 = float(np.abs(out_b32.astype(np.float64)
                            - ref_bf16_32.astype(np.float64)).max())
    print(f"[bf16-diagnostic-32x1024] ref_bf16_vs_ref_f32_max_abs={d_bf16:.3e} "
          f"vk_vs_ref_bf16_max_abs={d_vk_bf16:.3e} (context only, not gating)")

    for res in residents.values():
        res.close()

    print(f"ALL_PASS={bool(all_ok)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
