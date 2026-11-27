# probe_s2s.py -- (c) method probe: fetch EVERY intermediate tensor of ONE
# layer (full L3 + GDN L0) from a single Vulkan graph, in-process next to
# torch CPU intermediates. Validates the shoulder-to-shoulder method:
#  * one graph, all intermediate nodes wrapped in ggml_cont (views and
#    permutes are non-contiguous, so a flat tensor_get on them would be
#    wrong; the cont copy materialises the logical values contiguously),
#    ggml_build_forward_expand called once per sink;
#  * Y from the multi-sink graph must be bit-identical to the plain
#    single-sink rebuild (cont nodes are pure copies, they cannot change
#    upstream values);
#  * every intermediate vs the torch intermediate computed from the SAME
#    input (real activations: embed prefix for L0, torch chain H after
#    L2 for L3), T=8 golden-prompt prefix.
# New script: run in a subprocess first; aborts stay out of the main flow.
# Run: F:\Dev\llm-info-geometry\.venv\Scripts\python.exe probe_s2s.py
import ctypes
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
FM_PATH = os.path.join(HERE, "full-model-vk.py")
spec = importlib.util.spec_from_file_location("fm", FM_PATH)
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)


# ---------------- torch intermediates (mirror fm.ref_layer / ref_layer0) ----
def ref_full_inter(x_t, W):
    M = x_t.shape[0]
    w_in, w_post, w_qn, w_kn = W["w_in"], W["w_post"], W["w_qn"], W["w_kn"]
    h = fm._rmsnorm_torch(x_t, w_in)
    qfull = h @ W["Wq"].T
    qg = qfull.view(M, fm.HEADS, fm.HEAD_DIM * 2)
    q = qg[..., :fm.HEAD_DIM]
    gate = qg[..., fm.HEAD_DIM:]
    qn = fm._rmsnorm_torch(q, w_qn)
    qr = fm._rope_torch(qn, M)
    k_in = (h @ W["Wk"].T).view(M, fm.KV_HEADS, fm.HEAD_DIM)
    kn = fm._rmsnorm_torch(k_in, w_kn)
    kr = fm._rope_torch(kn, M)
    v = (h @ W["Wv"].T).view(M, fm.KV_HEADS, fm.HEAD_DIM)
    q_t = qr.transpose(0, 1)
    k_t = kr.transpose(0, 1)
    v_t = v.transpose(0, 1)
    k_rep = k_t.repeat_interleave(fm.HEADS // fm.KV_HEADS, dim=0)
    v_rep = v_t.repeat_interleave(fm.HEADS // fm.KV_HEADS, dim=0)
    # NOTE: ggml S = mul_mat(Kp, Qp) is the RAW dot product -- the 1/16
    # scale lives inside soft_max_ext, NOT in S. Torch scales eagerly, so
    # the like-for-like "scores" comparison is RAW vs RAW; comparing the
    # ggml S against the scaled torch S differs by 15x (max err 274.7 at
    # T=8, exactly 15 * ref_absmax 18.3) and is a comparison bug, not a
    # graph bug (softmax, which applies the scale, matches to 4.9e-04).
    S_raw = torch.matmul(q_t, k_rep.transpose(1, 2))
    S = S_raw * fm.SCALE
    causal = torch.triu(torch.ones(M, M, dtype=torch.bool), diagonal=1)
    attn = S.masked_fill(causal, float("-inf"))
    P = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(P, v_rep)
    out2 = out.transpose(0, 1).reshape(M, fm.HEADS * fm.HEAD_DIM)
    gs = torch.sigmoid(gate.reshape(M, fm.HEADS * fm.HEAD_DIM))
    og = out2 * gs
    ao = og @ W["Wo"].T
    r1 = x_t + ao
    h2 = fm._rmsnorm_torch(r1, w_post)
    gm = h2 @ W["Wg"].T
    um = h2 @ W["Wu"].T
    hm = F.silu(gm) * um
    ym = hm @ W["Wd"].T
    Y = r1 + ym
    nodes = {
        "norm_in": h.numpy(), "q_proj": q.numpy().reshape(M, 2048),
        "gate_proj": gate.numpy().reshape(M, 2048),
        "k_proj": (h @ W["Wk"].T).numpy(),
        "v_proj": (h @ W["Wv"].T).numpy(),
        "q_norm": qn.numpy(), "k_norm": kn.numpy(),
        "rope_q": qr.numpy(), "rope_k": kr.numpy(),
        "scores": S_raw.numpy(), "softmax": P.numpy(),
        "v_cont": v_t.permute(0, 2, 1).numpy(), "pv": out.numpy(),
        "attn_out": out2.numpy(), "gate_sigmoid": gs.numpy(),
        "gated": og.numpy(), "o_proj": ao.numpy(), "resid1": r1.numpy(),
        "norm_post": h2.numpy(), "mlp_gate": gm.numpy(),
        "mlp_up": um.numpy(), "mlp_h": hm.numpy(), "mlp_out": ym.numpy(),
        "out": Y.numpy(),
    }
    return Y.numpy(), nodes


def ref_gdn_inter(x_t, W):
    M = x_t.shape[0]
    h = fm._rmsnorm_torch(x_t, W["w_in"])
    qkv = h @ W["Wqkv"].T
    z = h @ W["Wz"].T
    a = h @ W["Wa"].T
    b = h @ W["Wb"].T
    xin = torch.zeros((1, fm.QKV_DIM, M + fm.D_CONV - 1), dtype=torch.float32)
    xin[0, :, fm.D_CONV - 1:] = qkv.T
    conv_pre = F.conv1d(xin, W["Wconv"], groups=fm.QKV_DIM)[0].T
    conv_s = F.silu(conv_pre)
    q, k, v = torch.split(conv_s, [fm.V_DIM, fm.V_DIM, fm.V_DIM], dim=-1)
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
    gated = core_n * W["w_gdn"].float() * F.silu(
        z.reshape(M, fm.H_HEADS, fm.S).float())
    final2 = gated.reshape(M, fm.V_DIM)
    ao = final2 @ W["Wout"].T
    r1 = x_t + ao
    h2 = fm._rmsnorm_torch(r1, W["w_post"])
    gm = h2 @ W["Wg"].T
    um = h2 @ W["Wu"].T
    hm = F.silu(gm) * um
    ym = hm @ W["Wd"].T
    Y = r1 + ym
    nodes = {
        "norm_in": h.numpy(), "qkv": qkv.numpy(), "z": z.numpy(),
        "a": a.numpy(), "b": b.numpy(), "conv_in": xin[0].numpy(),
        "conv": conv_pre.numpy(), "conv_silu": conv_s.numpy(),
        "q_view": q.numpy(), "k_view": k.numpy(), "v_view": v.numpy(),
        "q_l2": ql.numpy(), "k_l2": kl.numpy(), "gate": g.numpy(),
        "beta": beta.numpy(), "gdn": core.numpy().reshape(M, 2048),
        "core": core.numpy(), "core_norm": core_n.numpy(),
        "gated": gated.numpy(), "final2": final2.numpy(),
        "attn_out": ao.numpy(), "resid1": r1.numpy(),
        "norm_post": h2.numpy(), "mlp_gate": gm.numpy(),
        "mlp_up": um.numpy(), "mlp_h": hm.numpy(), "mlp_out": ym.numpy(),
        "out": Y.numpy(),
    }
    return Y.numpy(), nodes


def _t4d(g, typ, ne0, ne1, ne2, ne3, data=None):
    """fm.Graph has no t4d (only layer0-gdn-vk.py's Graph does); build the
    4d leaf directly so probe_s2s.py works with fm.Graph."""
    p = g.b.ggml_new_tensor_4d(g.ctx, typ, ne0, ne1, ne2, ne3)
    if not p:
        raise RuntimeError("ggml_new_tensor_4d returned NULL")
    if data is not None:
        g.leaves.append((p, np.ascontiguousarray(data)))
    return p


# ---------------- VK: one layer, all intermediates via cont sinks -----------
# numpy fetch shapes, keyed by (layer_type, node). ggml ne=[n0,n1,...] reads
# back as numpy (..., n1, n0); trailing unit dims dropped.
def _sh(M):
    H, D = fm.HIDDEN, fm.HEAD_DIM
    full = {
        "norm_in": (M, 1024), "q_proj": (M, 2048), "gate_proj": (M, 2048),
        "k_proj": (M, 512), "v_proj": (M, 512),
        "q_norm": (M, 8, 256), "k_norm": (M, 2, 256),
        "rope_q": (M, 8, 256), "rope_k": (M, 2, 256),
        "scores": (8, M, M), "softmax": (8, M, M), "v_cont": (2, 256, M),
        "pv": (8, M, 256), "attn_out": (M, 2048),
        "gate_sigmoid": (M, 2048), "gated": (M, 2048),
        "o_proj": (M, 1024), "resid1": (M, 1024), "norm_post": (M, 1024),
        "mlp_gate": (M, 3584), "mlp_up": (M, 3584), "mlp_h": (M, 3584),
        "mlp_out": (M, 1024), "out": (M, 1024),
    }
    gdn = {
        "norm_in": (M, 1024), "qkv": (M, 6144), "z": (M, 2048),
        "a": (M, 16), "b": (M, 16), "conv_in": (6144, M + 3),
        "conv": (M, 6144), "conv_silu": (M, 6144),
        "q_view": (M, 16, 128), "k_view": (M, 16, 128),
        "v_view": (M, 16, 128), "q_l2": (M, 16, 128), "k_l2": (M, 16, 128),
        "gate": (M, 16), "beta": (M, 16), "gdn": (M + 128, 2048),
        "core": (M, 16, 128), "core_norm": (M, 16, 128),
        "gated": (M, 16, 128), "final2": (M, 2048),
        "attn_out": (M, 1024), "resid1": (M, 1024),
        "norm_post": (M, 1024), "mlp_gate": (M, 3584), "mlp_up": (M, 3584),
        "mlp_h": (M, 3584), "mlp_out": (M, 1024), "out": (M, 1024),
    }
    return full, gdn


def vk_layer_all(vk, W, X, typ):
    """Build ONE graph for one layer, every intermediate wrapped in
    ggml_cont as an extra sink; compute once; fetch all. Returns dict of
    numpy arrays (same keys as the torch intermediate dicts, except 'gdn'
    is the full (M+128, 2048) node -- caller compares [:M])."""
    M = X.shape[0]
    b = vk.base
    full_sh, gdn_sh = _sh(M)
    shapes = full_sh if typ == "full_attention" else gdn_sh
    with fm.Graph(vk) as g:
        if typ == "full_attention":
            Aq = fm.mm_leaf(g, W["Wq_Q"])
            Ag = fm.mm_leaf(g, W["Wq_G"])
            Ak = fm.mm_leaf(g, W["Wk"])
            Av = fm.mm_leaf(g, W["Wv"])
            Ao = fm.mm_leaf(g, W["Wo"])
            Amlpg = fm.mm_leaf(g, W["Wg"])
            Amlpu = fm.mm_leaf(g, W["Wu"])
            Amlpd = fm.mm_leaf(g, W["Wd"])
            Wn_in = g.t1d(fm.GGML_F32, fm.HIDDEN, W["w_in"])
            Wn_post = g.t1d(fm.GGML_F32, fm.HIDDEN, W["w_post"])
            Wn_q = g.t1d(fm.GGML_F32, fm.HEAD_DIM, W["w_qn"])
            Wn_k = g.t1d(fm.GGML_F32, fm.HEAD_DIM, W["w_kn"])
            B = g.t2d(fm.GGML_F32, fm.HIDDEN, M,
                      np.ascontiguousarray(X))
            pos = g.t2d(fm.GGML_I32, M, 1, np.arange(M, dtype=np.int32))
            mask = g.t2d(fm.GGML_F32, M, M, fm.causal_mask_np(M))
            Y, nodes = fm.layer_graph_nodes(
                vk, g.ctx, B, Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
                Wn_in, Wn_post, Wn_q, Wn_k, pos, mask, M)
        else:
            Aqkv = fm.mm_leaf(g, W["Wqkv"])
            Az = fm.mm_leaf(g, W["Wz"])
            Aa = fm.mm_leaf(g, W["Wa"])
            Ab = fm.mm_leaf(g, W["Wb"])
            Aconv = g.t2d(fm.GGML_F32, fm.D_CONV, fm.QKV_DIM,
                          np.ascontiguousarray(W["Wconv"].astype(np.float32)))
            Aout = fm.mm_leaf(g, W["Wout"])
            Amlpg = fm.mm_leaf(g, W["Wg"])
            Amlpu = fm.mm_leaf(g, W["Wu"])
            Amlpd = fm.mm_leaf(g, W["Wd"])
            Wn_in = g.t1d(fm.GGML_F32, fm.HIDDEN, W["w_in"])
            Wn_post = g.t1d(fm.GGML_F32, fm.HIDDEN, W["w_post"])
            Wn_gdn = g.t1d(fm.GGML_F32, fm.S, W["w_gdn"])
            dt_t = g.t2d(fm.GGML_F32, fm.H_HEADS, M,
                         fm._tiled_16xM(W["dt_bias"], M))
            ssm_a_t = g.t2d(fm.GGML_F32, fm.H_HEADS, M,
                            fm._tiled_16xM(W["ssm_a"], M))
            conv_states = g.t3d(fm.GGML_F32, fm.D_CONV - 1, fm.QKV_DIM, 1,
                                np.zeros((fm.QKV_DIM, fm.D_CONV - 1),
                                         dtype=np.float32))
            state0 = _t4d(g, fm.GGML_F32, fm.S, fm.S, fm.H_HEADS, 1,
                        np.zeros((fm.H_HEADS, fm.S, fm.S),
                                 dtype=np.float32))
            B = g.t2d(fm.GGML_F32, fm.HIDDEN, M,
                      np.ascontiguousarray(X))
            Y, nodes = fm.layer0_graph_nodes(
                vk, g.ctx, B, Aqkv, Az, Aa, Ab, Aconv, Aout, Amlpg, Amlpu,
                Amlpd, Wn_in, Wn_post, Wn_gdn, dt_t, ssm_a_t, conv_states,
                state0, M)
        assert set(nodes) == set(shapes), (
            f"node/shape key mismatch: {set(nodes) ^ set(shapes)}")
        conts = {}
        for name, node in nodes.items():
            c = b.ggml_cont(g.ctx, node)
            if not vk.supports(c):
                raise RuntimeError(f"supports_op(cont[{name}]) == false")
            conts[name] = c
        graph = b.ggml_new_graph(g.ctx)
        for node in conts.values():
            b.ggml_build_forward_expand(graph, node)
        g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
        if not g.buf:
            raise RuntimeError("alloc_ctx_tensors returned NULL")
        for ptr, arr in g.leaves:
            b.ggml_backend_tensor_set(
                ptr, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        status = b.ggml_backend_graph_compute(vk.backend, graph)
        if status != 0:
            raise RuntimeError(f"graph_compute status {status}")
        out = {}
        for name, c in conts.items():
            arr = np.empty(shapes[name], dtype=np.float32)
            b.ggml_backend_tensor_get(
                c, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
            out[name] = arr
        return out


def vk_layer_plain(vk, W, X, typ):
    """Plain single-sink rebuild (M9/M13 pattern) for the Y cross-check."""
    M = X.shape[0]
    with fm.Graph(vk) as g:
        if typ == "full_attention":
            Aq = fm.mm_leaf(g, W["Wq_Q"])
            Ag = fm.mm_leaf(g, W["Wq_G"])
            Ak = fm.mm_leaf(g, W["Wk"])
            Av = fm.mm_leaf(g, W["Wv"])
            Ao = fm.mm_leaf(g, W["Wo"])
            Amlpg = fm.mm_leaf(g, W["Wg"])
            Amlpu = fm.mm_leaf(g, W["Wu"])
            Amlpd = fm.mm_leaf(g, W["Wd"])
            Wn_in = g.t1d(fm.GGML_F32, fm.HIDDEN, W["w_in"])
            Wn_post = g.t1d(fm.GGML_F32, fm.HIDDEN, W["w_post"])
            Wn_q = g.t1d(fm.GGML_F32, fm.HEAD_DIM, W["w_qn"])
            Wn_k = g.t1d(fm.GGML_F32, fm.HEAD_DIM, W["w_kn"])
            B = g.t2d(fm.GGML_F32, fm.HIDDEN, M,
                      np.ascontiguousarray(X))
            pos = g.t2d(fm.GGML_I32, M, 1, np.arange(M, dtype=np.int32))
            mask = g.t2d(fm.GGML_F32, M, M, fm.causal_mask_np(M))
            Y, _ = fm.layer_graph_nodes(
                vk, g.ctx, B, Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
                Wn_in, Wn_post, Wn_q, Wn_k, pos, mask, M)
        else:
            Aqkv = fm.mm_leaf(g, W["Wqkv"])
            Az = fm.mm_leaf(g, W["Wz"])
            Aa = fm.mm_leaf(g, W["Wa"])
            Ab = fm.mm_leaf(g, W["Wb"])
            Aconv = g.t2d(fm.GGML_F32, fm.D_CONV, fm.QKV_DIM,
                          np.ascontiguousarray(W["Wconv"].astype(np.float32)))
            Aout = fm.mm_leaf(g, W["Wout"])
            Amlpg = fm.mm_leaf(g, W["Wg"])
            Amlpu = fm.mm_leaf(g, W["Wu"])
            Amlpd = fm.mm_leaf(g, W["Wd"])
            Wn_in = g.t1d(fm.GGML_F32, fm.HIDDEN, W["w_in"])
            Wn_post = g.t1d(fm.GGML_F32, fm.HIDDEN, W["w_post"])
            Wn_gdn = g.t1d(fm.GGML_F32, fm.S, W["w_gdn"])
            dt_t = g.t2d(fm.GGML_F32, fm.H_HEADS, M,
                         fm._tiled_16xM(W["dt_bias"], M))
            ssm_a_t = g.t2d(fm.GGML_F32, fm.H_HEADS, M,
                            fm._tiled_16xM(W["ssm_a"], M))
            conv_states = g.t3d(fm.GGML_F32, fm.D_CONV - 1, fm.QKV_DIM, 1,
                                np.zeros((fm.QKV_DIM, fm.D_CONV - 1),
                                         dtype=np.float32))
            state0 = _t4d(g, fm.GGML_F32, fm.S, fm.S, fm.H_HEADS, 1,
                        np.zeros((fm.H_HEADS, fm.S, fm.S),
                                 dtype=np.float32))
            B = g.t2d(fm.GGML_F32, fm.HIDDEN, M,
                      np.ascontiguousarray(X))
            Y, _ = fm.layer0_graph_nodes(
                vk, g.ctx, B, Aqkv, Az, Aa, Ab, Aconv, Aout, Amlpg, Amlpu,
                Amlpd, Wn_in, Wn_post, Wn_gdn, dt_t, ssm_a_t, conv_states,
                state0, M)
        return g.run(Y, (M, fm.HIDDEN), np.float32)


def cmp_table(tag, vk_nodes, ref_nodes, keys):
    print(f"[probe-{tag}] per-tensor VK-vs-torch (same input):", flush=True)
    worst = ("", 0.0)
    for k in keys:
        vk = vk_nodes[k]
        ref = ref_nodes[k]
        if k == "gdn":
            vk = vk[:ref.shape[0]]
        d = np.abs(vk.astype(np.float64) - ref.astype(np.float64))
        ma = float(d.max())
        rms = float(np.sqrt((d ** 2).mean()))
        ra = float(np.abs(ref.astype(np.float64)).max())
        print(f"[probe-{tag}]   {k:14s} shape={tuple(ref.shape)} "
              f"max_abs={ma:.3e} rms={rms:.3e} ref_absmax={ra:.3e}",
              flush=True)
        if ma > worst[1]:
            worst = (k, ma)
    print(f"[probe-{tag}] worst tensor: {worst[0]} max_abs={worst[1]:.3e}",
          flush=True)
    return worst


def main():
    t00 = time.perf_counter()
    with open(os.path.join(HERE, "golden_prompt_ids.json"),
              encoding="utf-8") as f:
        golden = json.load(f)
    ids = [int(x) for x in golden["input_ids"][:8]]
    M = len(ids)
    vk = fm.GgmlVk()
    print(f"[probe] torch {torch.__version__} ggml={vk.ggml_version} "
          f"device={vk.device_desc} free_MiB={vk.free_mib()[0]:.0f}",
          flush=True)
    ALL, emb, w_final, layer_types, _ = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    TL = [fm.torch_weights_full(W) if t == "full_attention"
          else fm.torch_weights_gdn(W)
          for W, t in zip(ALL, layer_types)]
    emb_f = torch.from_numpy(emb)
    # torch chain to L3 input (real activations)
    H = emb_f[torch.tensor(ids, dtype=torch.long)]
    H0_in = H.numpy().astype(np.float32)
    H = fm.ref_layer0(H, TL[0])
    H = fm.ref_layer0(H, TL[1])
    H = fm.ref_layer0(H, TL[2])
    H2_out = H.numpy().astype(np.float32)

    # ---- L0 (GDN) ----
    Y0_t, nodes0_t = ref_gdn_inter(
        torch.from_numpy(H0_in), TL[0])
    t0 = time.perf_counter()
    nodes0_v = vk_layer_all(vk, ALL[0], H0_in, "linear_attention")
    print(f"[probe-L0] vk multi-sink ms={(time.perf_counter() - t0) * 1e3:.0f}",
          flush=True)
    Y0_plain = vk_layer_plain(vk, ALL[0], H0_in, "linear_attention")
    d_plain = float(np.abs(nodes0_v["out"].astype(np.float64)
                           - Y0_plain.astype(np.float64)).max())
    print(f"[probe-L0] multi-sink Y vs plain-rebuild Y max_abs={d_plain:.3e} "
          f"(expect 0.0)", flush=True)
    d_torch = float(np.abs(nodes0_v["out"].astype(np.float64)
                           - Y0_t.astype(np.float64)).max())
    print(f"[probe-L0] multi-sink Y vs torch Y max_abs={d_torch:.3e}",
          flush=True)
    cmp_table("L0", nodes0_v, nodes0_t, list(nodes0_t))

    # ---- L3 (full) ----
    Y3_t, nodes3_t = ref_full_inter(
        torch.from_numpy(H2_out), TL[3])
    t0 = time.perf_counter()
    nodes3_v = vk_layer_all(vk, ALL[3], H2_out, "full_attention")
    print(f"[probe-L3] vk multi-sink ms={(time.perf_counter() - t0) * 1e3:.0f}",
          flush=True)
    Y3_plain = vk_layer_plain(vk, ALL[3], H2_out, "full_attention")
    d_plain = float(np.abs(nodes3_v["out"].astype(np.float64)
                           - Y3_plain.astype(np.float64)).max())
    print(f"[probe-L3] multi-sink Y vs plain-rebuild Y max_abs={d_plain:.3e} "
          f"(expect 0.0)", flush=True)
    d_torch = float(np.abs(nodes3_v["out"].astype(np.float64)
                           - Y3_t.astype(np.float64)).max())
    print(f"[probe-L3] multi-sink Y vs torch Y max_abs={d_torch:.3e}",
          flush=True)
    cmp_table("L3", nodes3_v, nodes3_t, list(nodes3_t))
    print(f"[probe] total_ms={(time.perf_counter() - t00) * 1e3:.0f}")
    print("PROBE_S2S_DONE")


if __name__ == "__main__":
    raise SystemExit(main())
