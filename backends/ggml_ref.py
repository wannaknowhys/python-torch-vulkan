"""Torch CPU reference implementation (verbatim M9/M13 layer refs).

ref_full_model takes layer_types explicitly (Step 7): it used to read
the ggml_model module global LAYER_TYPES, which this module cannot
import (circular). Only caller is ggml_model.main().

Split from backends/ggml_model.py in Step 7 (see p7-apply/SPLIT-DESIGN.md).
"""

import torch
import torch.nn.functional as F

from .ggml_constants import (
    D_CONV,
    EPS,
    H_HEADS,
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    QKV_DIM,
    ROPE_THETA,
    ROT_DIM,
    S,
    SAMPLED,
    SCALE,
    V_DIM,
)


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


def ref_full_model(ids, TL, emb_f, w_final_t, layer_types):
    """Whole-model torch CPU reference: embed -> 24 chained layer refs
    (M9 ref_layer / M13 ref_layer0, verbatim) -> final norm -> lm_head.
    Returns (final_hidden, logits, sampled_hidden_dict)."""
    H = emb_f[torch.tensor(ids, dtype=torch.long)]
    sampled = {}
    for li, Wt in enumerate(TL):
        if layer_types[li] == "full_attention":
            H = ref_layer(H, Wt)
        else:
            H = ref_layer0(H, Wt)
        if li in SAMPLED:
            sampled[li] = H.detach().clone()
    Hf = _rmsnorm_torch(H, w_final_t)
    logits = Hf @ emb_f.T
    return H, logits, sampled
