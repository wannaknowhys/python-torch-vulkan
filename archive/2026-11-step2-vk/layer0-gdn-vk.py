# layer0-gdn-vk.py -- Step 1: Qwen3.5-0.8B layer 0 (linear_attention / Gated DeltaNet)
# forward on RX 590 Vulkan, fused (a) route: ggml_ssm_conv + ggml_gated_delta_net.
# Real layer-0 weights (BF16 safetensors -> F32 on host), one resident graph per seq.
#
# Wiring authority (do NOT re-derive, verified 2026-11-26):
#   (1) transformers modeling_qwen3_5.py Qwen3_5GatedDeltaNet.forward (:547-656) +
#       torch_recurrent_gated_delta_rule (:429-493) + Qwen3_5RMSNormGated (:204-220):
#       h=RMSNorm(x)*(1+w_in); qkv=h@Wqkv.T split [Q2048|K2048|V2048]; z=h@Wz.T;
#       a=h@Wa.T; b=h@Wb.T; causal conv1d (left pad 3, kernel 4, SiLU) on qkv only;
#       g=-exp(A_log)*softplus(a+dt_bias); beta=sigmoid(b); q,k L2-norm (eps 1e-6),
#       q scaled 1/sqrt(128) INSIDE the recurrent rule (fused GDN does it internally,
#       so the caller must NOT pre-scale q for the ggml path); core=GDN(q,k,v,g,beta,S0=0);
#       gated=RMSNorm(core, w=norm.weight RAW, no +1) * SiLU(z); out=gated@Wout.T;
#       residual, then post norm + MLP exactly as in full layers.
#   (2) llama.cpp O:\llama.cpp\src\models\qwen35.cpp build_layer_attn_linear (:339-471)
#       + delta-net-base.cpp build_conv_state (:449) + build_delta_net_fused (:373):
#       qkv reshape_3d [6144,T,1] -> transpose -> concat(conv_states [3,6144,1], ., dim 0)
#       -> ggml_ssm_conv -> silu; view_4d q/k/v with nb1=row_size(128)=512,
#       nb2=row_size(6144)=24576, offsets 0 / 8192 / 16384 bytes; l2_norm on views;
#       gate/beta reshape_4d to [1,16,T,1]; state [128,128,16,1] zero; GDN K=1;
#       output = view_4d(result, 128,16,T,1, nb1=512, nb2=8192, offset 0);
#       z reshape_4d [128,16,T,1]; gated norm; reshape to [2048,T] -> out_proj.
#   (3) M12 probe (_la_gdn_probe.py): GDN/SSM_CONV/L2_NORM supports_op=True, numeric
#       vs torch recurrent ref 1e-08 level; state ne0=v/ne1=k (transposed vs torch);
#       GDN output layout: first S_v*H*T elements are the output, then K state snapshots.
#   (4) M9 constraints reused: ggml_mul_mat(A,B)=A@B.T, weight leaves ne=[K,N] data W.T;
#       alloc_ctx_tensors needs no_alloc=true; RMSNorm F32; no FLASH_ATTN anywhere.
#
# New nodes vs M9 (probed first, in a subprocess, via LAYER0_PROBE=rebuild8):
#   ggml_concat, ggml_view_4d, ggml_reshape_4d, ggml_ssm_conv, ggml_gated_delta_net,
#   ggml_l2_norm, ggml_softplus, ggml_cont_2d. If the rebuild probe aborts, the
#   subprocess dies and main() reports the probe failure instead of crashing.
#
# Reference: torch CPU, same F32 weights, transformers math verbatim. No P100 run.
# Inputs: A random N(0,0.1) seq 8/32/128 seed 777; B real-token embedding prefixes 8/32.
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
LAYER = 0
PREFIX = "model.language_model.layers.0."
GGML_F32 = 0
HIDDEN = 1024
S = 128            # head_k_dim = head_v_dim
H_HEADS = 16       # num_k_heads = num_v_heads
QKV_DIM = 6144
V_DIM = 2048
EPS = 1e-6
TOL = 2e-3
D_CONV = 4


class GgmlInitParams(ctypes.Structure):
    _fields_ = [("mem_size", ctypes.c_size_t),
                ("mem_buffer", ctypes.c_void_p),
                ("no_alloc", ctypes.c_bool)]


def _load(name):
    return ctypes.CDLL(os.path.join(BIN_DIR, name))


class GgmlVk:
    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("this script targets the Windows host (O: DLLs)")
        os.add_dll_directory(BIN_DIR)
        self.base = _load("ggml-base.dll")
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
            ("ggml_transpose", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_cont_2d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]),
            ("ggml_concat", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]),
            ("ggml_view_4d", ctypes.c_void_p,
             [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
              ctypes.c_int64, ctypes.c_int64, ctypes.c_size_t, ctypes.c_size_t,
              ctypes.c_size_t, ctypes.c_size_t]),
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
            fn = getattr(b, fname)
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
            ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t)]
        v.ggml_backend_is_vk.restype = ctypes.c_bool
        v.ggml_backend_is_vk.argtypes = [ctypes.c_void_p]
        self.ggml_version = b.ggml_version().decode()
        self.device_count = v.ggml_backend_vk_get_device_count()
        desc = ctypes.create_string_buffer(256)
        v.ggml_backend_vk_get_device_description(0, desc, 256)
        self.device_desc = desc.value.decode(errors="replace")
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        v.ggml_backend_vk_get_device_memory(
            0, ctypes.byref(free_b), ctypes.byref(total_b))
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


# ---------------- torch reference (transformers math, verbatim, F32) ----------------

def _rmsnorm_torch(x, w_eff):
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)
    return (y * w_eff.float()).to(x.dtype)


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


# ---------------- weight loading (real layer-0 safetensors) ----------------

def load_layer_weights():
    path = os.path.join(MODEL_DIR, "model.safetensors-00001-of-00001.safetensors")
    with open(os.path.join(MODEL_DIR, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    assert tc["layer_types"][LAYER] == "linear_attention", \
        f"layer {LAYER} is {tc['layer_types'][LAYER]}, not linear_attention -- STOP"
    assert tc["linear_num_key_heads"] == 16 and tc["linear_num_value_heads"] == 16
    assert tc["linear_key_head_dim"] == 128 and tc["linear_value_head_dim"] == 128
    assert tc["linear_conv_kernel_dim"] == 4
    names = ["input_layernorm.weight", "post_attention_layernorm.weight",
             "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
             "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
             "linear_attn.conv1d.weight", "linear_attn.A_log",
             "linear_attn.dt_bias", "linear_attn.norm.weight",
             "linear_attn.out_proj.weight",
             "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
    raw = {}
    with safe_open(path, framework="pt") as h:
        for n in names:
            raw[n] = h.get_tensor(PREFIX + n)
    expected = {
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
    print(f"[layer0-weights] file: model.safetensors-00001-of-00001.safetensors "
          f"({os.path.getsize(path)} bytes, F:)")
    for n in names:
        t = raw[n]
        ok = tuple(t.shape) == expected[n]
        print(f"[layer0-weights] {PREFIX + n} shape={tuple(t.shape)} "
              f"dtype={t.dtype} expected={expected[n]} match={ok}")
        assert ok, f"shape mismatch on {n}: {tuple(t.shape)} != {expected[n]}"
    # Projection weights stored TRANSPOSED to (in, out) -- M6/M9 convention:
    # mm leaves take W as (K=in, N=out), ggml leaf ne=[K, N], data W.T.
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
        # (6144,4) taps, kept as-is for the ggml kernel leaf ne=[4,6144].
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
        "w_gdn": raw["linear_attn.norm.weight"].float().numpy(),  # RAW, no +1
        "A_log": raw["linear_attn.A_log"].float().numpy(),
        "dt_bias": raw["linear_attn.dt_bias"].float().numpy(),
        "ssm_a": -np.exp(raw["linear_attn.A_log"].float().numpy()),
        "raw_bf16": raw,
    }
    nbytes = sum(int(a.nbytes) for a in
                 [W["Wqkv"], W["Wz"], W["Wa"], W["Wb"], W["Wconv"], W["Wout"],
                  W["Wg"], W["Wu"], W["Wd"], W["w_in"], W["w_post"],
                  W["w_gdn"], W["A_log"], W["dt_bias"]])
    print(f"[layer0-weights] F32 resident weight bytes={nbytes} "
          f"({nbytes / 1048576:.1f} MiB)")
    print(f"[layer0-weights] A_log={W['A_log']} ssm_a(-exp)={W['ssm_a']} "
          f"dt_bias={W['dt_bias']}")
    return W, cfg


def torch_weights(W):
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


# ---------------- ggml graph ----------------

class Graph:
    """One ggml ctx + one graph, built per call (rebuild baseline / probes)."""

    def __init__(self, vk, mem_size=32 * 1024 * 1024):
        self.vk = vk
        self.b = vk.base
        self.ctx = self.b.ggml_init(GgmlInitParams(mem_size, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.leaves = []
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

    def t4d(self, typ, ne0, ne1, ne2, ne3, data=None):
        p = self.b.ggml_new_tensor_4d(self.ctx, typ, ne0, ne1, ne2, ne3)
        if not p:
            raise RuntimeError("ggml_new_tensor_4d returned NULL")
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


def layer0_fwd_rebuild(vk, X, W):
    """Full layer 0, graph rebuilt per call (probe + rebuild baseline)."""
    M = X.shape[0]
    with Graph(vk) as g:
        Aqkv = mm_leaf(g, W["Wqkv"])
        Az = mm_leaf(g, W["Wz"])
        Aa = mm_leaf(g, W["Wa"])
        Ab = mm_leaf(g, W["Wb"])
        Aconv = g.t2d(GGML_F32, D_CONV, QKV_DIM,
                      np.ascontiguousarray(W["Wconv"].astype(np.float32)))
        Aout = mm_leaf(g, W["Wout"])
        Amlpg = mm_leaf(g, W["Wg"])
        Amlpu = mm_leaf(g, W["Wu"])
        Amlpd = mm_leaf(g, W["Wd"])
        Wn_in = g.t1d(GGML_F32, HIDDEN, W["w_in"])
        Wn_post = g.t1d(GGML_F32, HIDDEN, W["w_post"])
        Wn_gdn = g.t1d(GGML_F32, S, W["w_gdn"])
        dt_t = g.t2d(GGML_F32, H_HEADS, M, _tiled_16xM(W["dt_bias"], M))
        ssm_a_t = g.t2d(GGML_F32, H_HEADS, M, _tiled_16xM(W["ssm_a"], M))
        conv_states = g.t3d(GGML_F32, D_CONV - 1, QKV_DIM, 1,
                            np.zeros((QKV_DIM, D_CONV - 1), dtype=np.float32))
        state0 = g.t4d(GGML_F32, S, S, H_HEADS, 1,
                       np.zeros((H_HEADS, S, S), dtype=np.float32))
        B = g.t2d(GGML_F32, HIDDEN, M, np.ascontiguousarray(X))
        Y, nodes = layer0_graph_nodes(
            vk, g.ctx, B, Aqkv, Az, Aa, Ab, Aconv, Aout, Amlpg, Amlpu, Amlpd,
            Wn_in, Wn_post, Wn_gdn, dt_t, ssm_a_t, conv_states, state0, M)
        for name, node in nodes.items():
            if not vk.supports(node):
                raise RuntimeError(f"supports_op({name}) == false on Vulkan")
        return g.run(Y, (M, HIDDEN), np.float32)


# ---------------- resident layer (M7/M8/M9 pattern) ----------------

class ResidentLayer0:
    """One backend/ctx/graph/buffer per seq length. All layer-0 weights,
    conv-state zeros, recurrent state zeros, and the tiled gate leaves are
    uploaded once in bind(); per call only the input X is swapped."""

    def __init__(self, vk, W):
        self.vk = vk
        self.b = vk.base
        self.ctx = self.b.ggml_init(GgmlInitParams(32 * 1024 * 1024, None, True))
        if not self.ctx:
            raise RuntimeError("ggml_init returned NULL")
        self.buf = None
        self.graph = None
        self.M = None
        self._bind_leaves = []
        self.Aqkv = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, QKV_DIM)
        self.Az = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, V_DIM)
        self.Aa = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, H_HEADS)
        self.Ab = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, H_HEADS)
        self.Aconv = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, D_CONV, QKV_DIM)
        self.Aout = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, V_DIM, HIDDEN)
        self.Amlpg = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, 3584)
        self.Amlpu = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, 3584)
        self.Amlpd = self.b.ggml_new_tensor_2d(self.ctx, GGML_F32, 3584, HIDDEN)
        self.Wn_in = self.b.ggml_new_tensor_1d(self.ctx, GGML_F32, HIDDEN)
        self.Wn_post = self.b.ggml_new_tensor_1d(self.ctx, GGML_F32, HIDDEN)
        self.Wn_gdn = self.b.ggml_new_tensor_1d(self.ctx, GGML_F32, S)
        self._wqkv_t = np.ascontiguousarray(W["Wqkv"].T.astype(np.float32))
        self._wz_t = np.ascontiguousarray(W["Wz"].T.astype(np.float32))
        self._wa_t = np.ascontiguousarray(W["Wa"].T.astype(np.float32))
        self._wb_t = np.ascontiguousarray(W["Wb"].T.astype(np.float32))
        self._wconv = np.ascontiguousarray(W["Wconv"].astype(np.float32))
        self._wout_t = np.ascontiguousarray(W["Wout"].T.astype(np.float32))
        self._wg_t = np.ascontiguousarray(W["Wg"].T.astype(np.float32))
        self._wu_t = np.ascontiguousarray(W["Wu"].T.astype(np.float32))
        self._wd_t = np.ascontiguousarray(W["Wd"].T.astype(np.float32))
        self._w_in = np.ascontiguousarray(W["w_in"].astype(np.float32))
        self._w_post = np.ascontiguousarray(W["w_post"].astype(np.float32))
        self._w_gdn = np.ascontiguousarray(W["w_gdn"].astype(np.float32))
        self._dt = W["dt_bias"].astype(np.float32)
        self._ssm_a = W["ssm_a"].astype(np.float32)
        self.weight_bytes = (self._wqkv_t.nbytes + self._wz_t.nbytes
                             + self._wa_t.nbytes + self._wb_t.nbytes
                             + self._wconv.nbytes + self._wout_t.nbytes
                             + self._wg_t.nbytes + self._wu_t.nbytes
                             + self._wd_t.nbytes + self._w_in.nbytes
                             + self._w_post.nbytes + self._w_gdn.nbytes)

    def bind(self, M):
        b = self.b
        if self.graph is not None:
            raise RuntimeError("bind() called twice on one ResidentLayer0; "
                               "make one instance per seq length")
        self.M = M
        self.B = b.ggml_new_tensor_2d(self.ctx, GGML_F32, HIDDEN, M)
        dt_t = b.ggml_new_tensor_2d(self.ctx, GGML_F32, H_HEADS, M)
        ssm_a_t = b.ggml_new_tensor_2d(self.ctx, GGML_F32, H_HEADS, M)
        conv_states = b.ggml_new_tensor_3d(self.ctx, GGML_F32, D_CONV - 1,
                                           QKV_DIM, 1)
        state0 = b.ggml_new_tensor_4d(self.ctx, GGML_F32, S, S, H_HEADS, 1)
        self._bind_leaves = [
            (dt_t, _tiled_16xM(self._dt, M)),
            (ssm_a_t, _tiled_16xM(self._ssm_a, M)),
            (conv_states, np.zeros((QKV_DIM, D_CONV - 1), dtype=np.float32)),
            (state0, np.zeros((H_HEADS, S, S), dtype=np.float32)),
        ]
        Y, nodes = layer0_graph_nodes(
            self.vk, self.ctx, self.B, self.Aqkv, self.Az, self.Aa, self.Ab,
            self.Aconv, self.Aout, self.Amlpg, self.Amlpu, self.Amlpd,
            self.Wn_in, self.Wn_post, self.Wn_gdn, dt_t, ssm_a_t,
            conv_states, state0, M)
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
        for ptr, arr in ((self.Aqkv, self._wqkv_t), (self.Az, self._wz_t),
                         (self.Aa, self._wa_t), (self.Ab, self._wb_t),
                         (self.Aconv, self._wconv), (self.Aout, self._wout_t),
                         (self.Amlpg, self._wg_t), (self.Amlpu, self._wu_t),
                         (self.Amlpd, self._wd_t), (self.Wn_in, self._w_in),
                         (self.Wn_post, self._w_post),
                         (self.Wn_gdn, self._w_gdn)):
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
        for ptr, arr in self._bind_leaves:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                      0, arr.nbytes)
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


def run_probe_subprocess(probe_name):
    env = dict(os.environ)
    env["LAYER0_PROBE"] = probe_name
    try:
        r = subprocess.run([VENV_PY, os.path.abspath(__file__)],
                           env=env, capture_output=True, text=True, timeout=600)
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:])
        print(f"[probe-subprocess {probe_name}] returncode={r.returncode} tail: {tail}")
        return r.returncode == 0 and "pass=True" in r.stdout
    except Exception as e:
        print(f"[probe-subprocess {probe_name}] harness error: {type(e).__name__}: {e}")
        return False


# ---------------- tier B: real-token embedding input ----------------

EMBED_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "A geometric sequence is a sequence of numbers where each term after the first "
    "is found by multiplying the previous term by a fixed number called the ratio."
)


def embedding_inputs():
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


# ---------------- probe (subprocess-isolated) ----------------

def probe_rebuild8(vk):
    W, _cfg = load_layer_weights()
    Wt = torch_weights(W)
    rng = np.random.default_rng(777)
    X = rng.standard_normal((8, HIDDEN)).astype(np.float32) * 0.1
    ref = ref_layer0(torch.from_numpy(X), Wt).numpy()
    out = layer0_fwd_rebuild(vk, X, W)
    ok = check("probe-rebuild8", out, ref, TOL, True, None,
               "full layer0 rebuild, T=8, random")
    return 0 if ok else 1


# ---------------- main ----------------

def main():
    vk = GgmlVk()
    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}")
    print(f"ggml_version={vk.ggml_version}")
    free0, total0 = vk.free_mib()
    print(f"vk_device_count={vk.device_count} vk_device_0={vk.device_desc} "
          f"backend_is_vk={vk.is_vk} free_MiB={free0:.0f} total_MiB={total0:.0f}")
    print("Step 1: Qwen3.5-0.8B layer 0 (linear_attention / GDN) resident forward, "
          "real weights; torch CPU ref (F32, transformers math); tol 2e-3")

    probe = os.environ.get("LAYER0_PROBE")
    if probe == "rebuild8":
        return probe_rebuild8(vk)
    if probe:
        print(f"[probe] unknown LAYER0_PROBE={probe}")
        return 2

    # New nodes first, isolated: full-layer rebuild at T=8 in a subprocess.
    # If concat/view/GDN abort there, this process survives and reports it.
    probe_ok = run_probe_subprocess("rebuild8")
    print(f"[probe-gate] rebuild8 subprocess pass={probe_ok}")
    if not probe_ok:
        print("[probe-gate] STOP: rebuild probe failed -- see subprocess tail above")
        return 2

    W, cfg = load_layer_weights()
    Wt = torch_weights(W)
    rng = np.random.default_rng(777)
    all_ok = True

    # Tier A: random input, resident, seq 8/32/128.
    for M in (8, 32, 128):
        X0 = rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1
        X1 = rng.standard_normal((M, HIDDEN)).astype(np.float32) * 0.1
        ref0 = ref_layer0(torch.from_numpy(X0), Wt).numpy()
        ref1 = ref_layer0(torch.from_numpy(X1), Wt).numpy()
        free_before, _ = vk.free_mib()
        t_bind0 = time.perf_counter()
        res = ResidentLayer0(vk, W)
        res.bind(M)
        t_bind = (time.perf_counter() - t_bind0) * 1e3
        free_after, _ = vk.free_mib()
        print(f"[resident M={M}] bind_ms={t_bind:.1f} "
              f"weight_MiB={res.weight_bytes / 1048576:.1f} "
              f"free_before={free_before:.0f} free_after={free_after:.0f} "
              f"free_delta={free_before - free_after:.1f} MiB "
              f"nodes={len(res.nodes)}")
        out0 = res.run(X0)
        ok0 = check(f"layer0-resident-M{M}", out0, ref0, TOL, True, None,
                    "first input")
        out1 = res.run(X1)
        ok1 = check(f"layer0-resident-M{M}-swap", out1, ref1, TOL, True, None,
                    "swapped input, same graph")
        out0b = res.run(X0)
        swap_diff = float(np.abs(out0b - out0).max())
        print(f"[layer0-resident-M{M}-swapback] diff_vs_first={swap_diff:.3e} "
              f"pass={swap_diff == 0.0}")
        all_ok = all_ok and ok0 and ok1 and swap_diff == 0.0
        med, ts = timed(lambda: res.run(X1))
        print(f"[layer0-resident-M{M}-timing] median_ms={med:.2f} "
              f"min={min(ts):.2f} max={max(ts):.2f} (warmup 3 + timed 10)")
        _, stages = res.run_stages(X1)
        print(f"[layer0-resident-M{M}-stages] set_ms={stages[0]:.2f} "
              f"compute_ms={stages[1]:.2f} get_ms={stages[2]:.2f}")
        # Rebuild baseline (same process, fresh graph) for the speedup ratio.
        t0 = time.perf_counter()
        for _ in range(2):
            layer0_fwd_rebuild(vk, X1, W)
        ts_rb = []
        for _ in range(5):
            t0 = time.perf_counter()
            layer0_fwd_rebuild(vk, X1, W)
            ts_rb.append((time.perf_counter() - t0) * 1e3)
        print(f"[layer0-resident-M{M}-rebuild-baseline] median_ms="
              f"{statistics.median(ts_rb):.2f} min={min(ts_rb):.2f} "
              f"max={max(ts_rb):.2f} (warmup 2 + timed 5)")
        res.close()

    # Tier B: real-token embedding input, prefixes 8 and 32.
    _ids, Xemb = embedding_inputs()
    for M in (8, 32):
        X = Xemb[:M]
        ref = ref_layer0(torch.from_numpy(X), Wt).numpy()
        res = ResidentLayer0(vk, W)
        res.bind(M)
        out = res.run(X)
        ok = check(f"layer0-tierB-M{M}", out, ref, TOL, True, None,
                   "real-token embedding input")
        all_ok = all_ok and ok
        res.close()

    print(f"ALL_PASS={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
