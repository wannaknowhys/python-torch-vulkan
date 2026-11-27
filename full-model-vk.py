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

BIN_DIR = r"O:\llama.cpp\build\bin"
MODEL_DIR = r"F:\Dev\llm-info-geometry\models\Qwen3.5-0.8B"
VENV_PY = r"F:\Dev\llm-info-geometry\.venv\Scripts\python.exe"
SAFETENSORS = "model.safetensors-00001-of-00001.safetensors"
GGML_F32 = 0   # ggml.h:390
GGML_I32 = 26  # ggml.h:416
GGML_ROPE_TYPE_NEOX = 2  # ggml.h:251

HIDDEN = 1024
VOCAB = 248320
N_LAYERS = 24
HEADS = 8
KV_HEADS = 2
HEAD_DIM = 256
ROT_DIM = 64
ROPE_THETA = 1e7
ROPE_N_CTX_ORIG = 262144
SCALE = 1.0 / 16.0
EPS = 1e-6
S = 128            # GDN head_k_dim = head_v_dim
H_HEADS = 16       # GDN num_k_heads = num_v_heads
QKV_DIM = 6144
V_DIM = 2048
D_CONV = 4
SAMPLED = [3, 7, 11, 15, 19, 23]
TOL_MODEL = 1e-2   # whole-model tol, see header (single-layer tol stays 2e-3)
TOL_SINGLE = 2e-3
LAYER_TYPES = None  # filled from config.json in main()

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


# ---------------- torch reference helpers (verbatim M9) ----------------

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



# ---------------- torch reference helpers (verbatim M13) ----------------

def _l2norm_torch(x):
    return x.float() * torch.rsqrt(
        x.float().pow(2).sum(-1, keepdim=True) + EPS)


def _gdn_recurrent_torch(q, k, v, g, beta):
    # q,k,v: (T,16,128) already L2-normalized; g,beta: (T,16).
    # transformers torch_recurrent_gated_delta_rule verbatim math (F32).
    # State S[h] is [k,v]; q is scaled 1/sqrt(128) inside the rule.
    T = q.shape[0]
    St = torch.zeros((H_HEADS, S, S), dtype=torch.float32)
    q = q * (1.0 / (S ** 0.5))
    out = torch.zeros_like(v)
    for t in range(T):
        St = St * torch.exp(g[t])[:, None, None]
        kv_mem = (St * k[t][:, :, None]).sum(dim=1)          # (16,128)
        delta = (v[t] - kv_mem) * beta[t][:, None]
        St = St + k[t][:, :, None] * delta[:, None, :]
        out[t] = (St * q[t][:, :, None]).sum(dim=1)
    return out


def ref_layer0(x_t, W):
    """Full Qwen3.5 linear_attention decoder layer 0, transformers :547-656."""
    M = x_t.shape[0]
    h = _rmsnorm_torch(x_t, W["w_in"])
    qkv = h @ W["Wqkv"].T                                    # (M,6144)
    z = h @ W["Wz"].T                                        # (M,2048)
    a = h @ W["Wa"].T                                        # (M,16)
    b = h @ W["Wb"].T                                        # (M,16)
    # causal conv1d: left pad 3 zeros, grouped conv, SiLU (probe P2 formulation,
    # verified vs ggml_ssm_conv to 7.5e-09 on random tensors).
    xin = torch.zeros((1, QKV_DIM, M + D_CONV - 1), dtype=torch.float32)
    xin[0, :, D_CONV - 1:] = qkv.T
    conv = F.silu(F.conv1d(xin, W["Wconv"], groups=QKV_DIM))[0].T  # (M,6144)
    q, k, v = torch.split(conv, [V_DIM, V_DIM, V_DIM], dim=-1)
    q = q.reshape(M, H_HEADS, S)
    k = k.reshape(M, H_HEADS, S)
    v = v.reshape(M, H_HEADS, S)
    g = -torch.exp(W["A_log"].float()) * F.softplus(
        a.float() + W["dt_bias"].float())                     # (M,16)
    beta = torch.sigmoid(b.float())
    q = _l2norm_torch(q)
    k = _l2norm_torch(k)
    core = _gdn_recurrent_torch(q, k, v, g, beta)            # (M,16,128)
    # RMSNormGated: raw norm weight (NO +1), * SiLU(z), all in F32.
    core_n = core.float() * torch.rsqrt(
        core.float().pow(2).mean(-1, keepdim=True) + EPS)
    gated = core_n * W["w_gdn"].float() * F.silu(z.reshape(M, H_HEADS, S).float())
    out = gated.reshape(M, V_DIM) @ W["Wout"].T
    r1 = x_t + out
    h2 = _rmsnorm_torch(r1, W["w_post"])
    mlp = (F.silu(h2 @ W["Wg"].T) * (h2 @ W["Wu"].T)) @ W["Wd"].T
    return r1 + mlp


# ---------------- full-layer graph nodes (verbatim M9) ----------------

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


# ---------------- torch weight converters (verbatim M9/M13, renamed) ----------------

def torch_weights_full(W):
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
def torch_weights_gdn(W):
    return {
        "Wqkv": torch.from_numpy(np.ascontiguousarray(W["Wqkv"].T)),
        "Wz": torch.from_numpy(np.ascontiguousarray(W["Wz"].T)),
        "Wa": torch.from_numpy(np.ascontiguousarray(W["Wa"].T)),
        "Wb": torch.from_numpy(np.ascontiguousarray(W["Wb"].T)),
        "Wconv": torch.from_numpy(W["Wconv"][:, None, :]),
        "Wout": torch.from_numpy(np.ascontiguousarray(W["Wout"].T)),
        "Wg": torch.from_numpy(np.ascontiguousarray(W["Wg"].T)),
        "Wu": torch.from_numpy(np.ascontiguousarray(W["Wu"].T)),
        "Wd": torch.from_numpy(np.ascontiguousarray(W["Wd"].T)),
        "w_in": torch.from_numpy(W["w_in"]),
        "w_post": torch.from_numpy(W["w_post"]),
        "w_gdn": torch.from_numpy(W["w_gdn"]),
        "A_log": torch.from_numpy(W["A_log"]),
        "dt_bias": torch.from_numpy(W["dt_bias"]),
    }



# ---------------- whole-model weight loading ----------------

FULL_NAMES = ["input_layernorm.weight", "post_attention_layernorm.weight",
              "self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight",
              "self_attn.q_norm.weight", "self_attn.k_norm.weight",
              "mlp.gate_proj.weight", "mlp.up_proj.weight",
              "mlp.down_proj.weight"]
FULL_EXPECTED = {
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
GDN_NAMES = ["input_layernorm.weight", "post_attention_layernorm.weight",
             "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
             "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
             "linear_attn.conv1d.weight", "linear_attn.A_log",
             "linear_attn.dt_bias", "linear_attn.norm.weight",
             "linear_attn.out_proj.weight",
             "mlp.gate_proj.weight", "mlp.up_proj.weight",
             "mlp.down_proj.weight"]
GDN_EXPECTED = {
    "input_layernorm.weight": (1024,),
    "post_attention_layernorm.weight": (1024,),
    "linear_attn.in_proj_qkv.weight": (6144, 1024),
    "linear_attn.in_proj_z.weight": (2048, 1024),
    "linear_attn.in_proj_a.weight": (16, 1024),
    "linear_attn.in_proj_b.weight": (16, 1024),
    "linear_attn.conv1d.weight": (6144, 1, 4),
    "linear_attn.A_log": (16,),
    "linear_attn.dt_bias": (16,),
    "linear_attn.norm.weight": (128,),
    "linear_attn.out_proj.weight": (1024, 2048),
    "mlp.gate_proj.weight": (3584, 1024),
    "mlp.up_proj.weight": (3584, 1024),
    "mlp.down_proj.weight": (1024, 3584),
}


def load_all_weights():
    """Load the TEXT model (24 layers + embed + final norm), BF16->F32 on host.
    Projection weights are stored TRANSPOSED to (in, out) -- the M6/M9
    convention: ggml leaves take ne=[K, N] with data W.T. Vision-tower tensors
    in the same safetensors file are NOT loaded (not part of the text model).
    Returns (ALL, emb, w_final, layer_types, text_params)."""
    path = os.path.join(MODEL_DIR, SAFETENSORS)
    with open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    layer_types = tc["layer_types"]
    assert len(layer_types) == N_LAYERS, f"layer_types len {len(layer_types)}"
    assert [i for i, t in enumerate(layer_types) if t == "full_attention"] == \
        [3, 7, 11, 15, 19, 23], f"full layers are not 3/7/11/15/19/23: {layer_types}"
    assert tc["tie_word_embeddings"] is True
    print(f"[weights] file: {SAFETENSORS} ({os.path.getsize(path)} bytes, F:)")
    print(f"[weights] tie_word_embeddings=True, no separate lm_head weight "
          f"(embed leaf is shared by get_rows and lm_head)")
    ALL = []
    text_params = 0
    with safe_open(path, framework="pt") as h:
        keys = set(h.keys())
        assert not any("lm_head" in k for k in keys), "unexpected lm_head weight"
        assert "model.language_model.embed_tokens.weight" in keys
        assert "model.language_model.norm.weight" in keys
        emb = np.ascontiguousarray(
            h.get_tensor("model.language_model.embed_tokens.weight").float().numpy())
        assert emb.shape == (VOCAB, HIDDEN), f"embed shape {emb.shape}"
        w_final = 1.0 + h.get_tensor(
            "model.language_model.norm.weight").float().numpy()
        text_params += VOCAB * HIDDEN + HIDDEN
        print(f"[weights] embed_tokens {tuple(emb.shape)} "
              f"final_norm (1+w) {tuple(w_final.shape)}")
        for li in range(N_LAYERS):
            pfx = f"model.language_model.layers.{li}."
            typ = layer_types[li]
            names = FULL_NAMES if typ == "full_attention" else GDN_NAMES
            expected = FULL_EXPECTED if typ == "full_attention" else GDN_EXPECTED
            raw = {}
            for n in names:
                t = h.get_tensor(pfx + n)
                assert tuple(t.shape) == expected[n], \
                    f"layer {li} {n}: {tuple(t.shape)} != {expected[n]}"
                raw[n] = t
            if typ == "full_attention":
                Wq_full = raw["self_attn.q_proj.weight"].float().numpy()
                idx_q, idx_g = [], []
                for hh in range(HEADS):
                    idx_q += list(range(hh * 512, hh * 512 + 256))
                    idx_g += list(range(hh * 512 + 256, hh * 512 + 512))
                W = {
                    "Wq_Q": np.ascontiguousarray(Wq_full[idx_q].T),
                    "Wq_G": np.ascontiguousarray(Wq_full[idx_g].T),
                    "Wq_full": Wq_full,
                    "Wk": np.ascontiguousarray(
                        raw["self_attn.k_proj.weight"].float().numpy().T),
                    "Wv": np.ascontiguousarray(
                        raw["self_attn.v_proj.weight"].float().numpy().T),
                    "Wo": np.ascontiguousarray(
                        raw["self_attn.o_proj.weight"].float().numpy().T),
                    "Wg": np.ascontiguousarray(
                        raw["mlp.gate_proj.weight"].float().numpy().T),
                    "Wu": np.ascontiguousarray(
                        raw["mlp.up_proj.weight"].float().numpy().T),
                    "Wd": np.ascontiguousarray(
                        raw["mlp.down_proj.weight"].float().numpy().T),
                    "w_in": 1.0 + raw["input_layernorm.weight"].float().numpy(),
                    "w_post": 1.0 + raw["post_attention_layernorm.weight"].float().numpy(),
                    "w_qn": 1.0 + raw["self_attn.q_norm.weight"].float().numpy(),
                    "w_kn": 1.0 + raw["self_attn.k_norm.weight"].float().numpy(),
                }
                nparams = 18352640
            else:
                W = {
                    "Wqkv": np.ascontiguousarray(
                        raw["linear_attn.in_proj_qkv.weight"].float().numpy().T),
                    "Wz": np.ascontiguousarray(
                        raw["linear_attn.in_proj_z.weight"].float().numpy().T),
                    "Wa": np.ascontiguousarray(
                        raw["linear_attn.in_proj_a.weight"].float().numpy().T),
                    "Wb": np.ascontiguousarray(
                        raw["linear_attn.in_proj_b.weight"].float().numpy().T),
                    "Wconv": np.ascontiguousarray(
                        raw["linear_attn.conv1d.weight"].float().numpy().squeeze(1)),
                    "Wout": np.ascontiguousarray(
                        raw["linear_attn.out_proj.weight"].float().numpy().T),
                    "Wg": np.ascontiguousarray(
                        raw["mlp.gate_proj.weight"].float().numpy().T),
                    "Wu": np.ascontiguousarray(
                        raw["mlp.up_proj.weight"].float().numpy().T),
                    "Wd": np.ascontiguousarray(
                        raw["mlp.down_proj.weight"].float().numpy().T),
                    "w_in": 1.0 + raw["input_layernorm.weight"].float().numpy(),
                    "w_post": 1.0 + raw["post_attention_layernorm.weight"].float().numpy(),
                    "w_gdn": raw["linear_attn.norm.weight"].float().numpy(),
                    "A_log": raw["linear_attn.A_log"].float().numpy(),
                    "dt_bias": raw["linear_attn.dt_bias"].float().numpy(),
                    "ssm_a": -np.exp(raw["linear_attn.A_log"].float().numpy()),
                }
                nparams = 21555360
            text_params += nparams
            ALL.append(W)
            if li in (0, 1, 3, 23):
                print(f"[weights] layer {li} {typ} params={nparams} "
                      f"(A_log/dtype spot-check skipped here; M13 verified)")
            del raw
    f32_bytes = text_params * 4
    print(f"[weights] TEXT model params={text_params} "
          f"F32 bytes={f32_bytes} ({f32_bytes / 1073741824:.3f} GiB)")
    assert text_params == 752393024, f"text params {text_params} != 752393024"
    return ALL, emb, w_final, layer_types, text_params


def ref_full_model(ids, TL, emb_f, w_final_t):
    """Whole-model torch CPU reference: embed -> 24 chained layer refs
    (M9 ref_layer / M13 ref_layer0, verbatim) -> final norm -> lm_head.
    Returns (final_hidden, logits, sampled_hidden_dict)."""
    H = emb_f[torch.tensor(ids, dtype=torch.long)]
    sampled = {}
    for li, Wt in enumerate(TL):
        if LAYER_TYPES[li] == "full_attention":
            H = ref_layer(H, Wt)
        else:
            H = ref_layer0(H, Wt)
        if li in SAMPLED:
            sampled[li] = H.detach().clone()
    Hf = _rmsnorm_torch(H, w_final_t)
    logits = Hf @ emb_f.T
    return H, logits, sampled


def maxabs(out, ref):
    return float(np.abs(out.astype(np.float64) - ref.astype(np.float64)).max())


# ---------------- resident whole model (one ctx / graph / buffer) ----------------

class ResidentFullModel:
    """One backend/ctx/graph/buffer for the WHOLE model at one fixed T.
    Embed leaf is shared by get_rows and lm_head (tied weights, one copy).
    pos/mask leaves are shared by all 6 full layers; conv_states/state0 zero
    leaves are shared by all 18 GDN layers. Per-call only the token ids are
    swapped (tensor_set on the ids leaf)."""

    def __init__(self, vk, ALL, emb, w_final):
        self.vk = vk
        self.b = vk.base
        self.ctx = self.b.ggml_init(GgmlInitParams(256 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.graph = None
        self.M = None
        self.uploads = []  # (ptr, array), M-independent, uploaded in bind()

        def leaf2d(ne0, ne1, arr_in_out):
            # Weight leaf ne=[K, N], data W.T (M6/M9 convention).
            p = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, ne0, ne1)
            self.uploads.append(
                (p, np.ascontiguousarray(arr_in_out.T.astype(np.float32))))
            return p

        def leaf1d(n, arr):
            p = self.b.ggml_new_tensor_1d(self.ctx, GGML_F32, n)
            self.uploads.append(
                (p, np.ascontiguousarray(arr.astype(np.float32))))
            return p

        self.emb_leaf = self.b.ggml_new_tensor_2d(
            self.ctx, GGML_F32, HIDDEN, VOCAB)
        self._emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.uploads.append((self.emb_leaf, self._emb))
        self.wf_leaf = leaf1d(HIDDEN, w_final)
        self.conv_states = self.b.ggml_new_tensor_3d(
            self.ctx, GGML_F32, D_CONV - 1, QKV_DIM, 1)
        self._conv_states = np.zeros((QKV_DIM, D_CONV - 1), dtype=np.float32)
        self.uploads.append((self.conv_states, self._conv_states))
        self.state0 = self.b.ggml_new_tensor_4d(
            self.ctx, GGML_F32, S, S, H_HEADS, 1)
        self._state0 = np.zeros((H_HEADS, S, S), dtype=np.float32)
        self.uploads.append((self.state0, self._state0))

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
                p = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, D_CONV, QKV_DIM)
                self.uploads.append(
                    (p, np.ascontiguousarray(W["Wconv"].astype(np.float32))))
                L["Aconv"] = p
            self.layers.append(L)
        self.weight_bytes = sum(int(a.nbytes) for _, a in self.uploads)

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
        r = subprocess.run([sys.executable, os.path.abspath(__file__)],
                           env=env, capture_output=True, text=True, timeout=900)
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
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "golden_prompt_ids.json"), encoding="utf-8") as f:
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
        H_ref, logits_ref, sampled_ref = ref_full_model(ids, TL, emb_f, w_final_t)
        ref_ms = (time.perf_counter() - t0) * 1e3
        print(f"[ref-T{T}] torch CPU full-model ref_ms={ref_ms:.0f} "
              f"ref_last_top1={int(logits_ref[-1].argmax())} tag={tag}")
        free_before, _ = vk.free_mib()
        t_bind0 = time.perf_counter()
        res = ResidentFullModel(vk, ALL, emb, w_final)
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
            out_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "full-model-prefill-336.npz")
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

    print(f"ALL_PASS={bool(all_ok)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
