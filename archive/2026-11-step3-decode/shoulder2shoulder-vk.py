# shoulder2shoulder-vk.py -- (c) layerwise localisation, shoulder-to-shoulder.
# One Python process runs torch CPU F32 reference AND the ggml Vulkan DLL
# (ctypes, RX 590) side by side on the SAME weights and SAME input, and
# compares in memory (no npz round-trip; npz is only a backup of the
# tables + worst-layer tensors).
#
# Phase 0 (prerequisite, separate script weight-check.py): BF16->F32 load
#   audit. This script REFUSES to run the layerwise comparison unless
#   weight-check-output.txt ends with WEIGHT_CHECK_DONE.
# Phase 1: whole-graph shoulder run (ResidentFullModel, T=336 golden
#   prompt) + torch ref in-process; cross-check vs diag-336-full-logits.npz
#   and cuda-prefill.npz (sampled layers).
# Phase 2: per-layer, T=336, all 24 layers:
#   (a) isolated: VK layer fed with the torch H[l-1]; torch layer fed the
#       same input -> per-layer ADDED error, uncontaminated by upstream.
#   (b) cumulative (VK chain): VK layer fed with the previous VK layer's
#       output; torch intermediates recomputed from that same VK input.
#   Every intermediate tensor compared in memory (cont-wrapped sinks,
#   probe_s2s.vk_layer_all); summary stats per (layer, tensor).
# Phase 3: single-op probes on the worst layer(s) with real values.
# Phase 4: save shoulder2shoulder.npz + print the summary tables.
# No model repair, no Step 3, no tolerance relaxation.
# Run: F:\Dev\llm-info-geometry\.venv\Scripts\python.exe shoulder2shoulder-vk.py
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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ps = _load("probe_s2s", os.path.join(HERE, "probe_s2s.py"))
fm = ps.fm  # MUST reuse probe_s2s's fm module object: ctypes argtypes
# (GgmlInitParams) are bound per-module; a second importlib load of
# full-model-vk.py creates a distinct GgmlInitParams class and ggml_init
# rejects it with "expected GgmlInitParams instance instead of
# GgmlInitParams" (hit on the first Phase-2 call, 2026-11-27).


def stats(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return (float(np.abs(d).max()), float(np.sqrt((d ** 2).mean())),
            float(np.abs(b.astype(np.float64)).max()))


def one_graph(vk, make):
    """Generic single-op probe: make(g, b) creates leaves+nodes and returns
    {name: (ptr, numpy_shape)}. Build, alloc, compute once, fetch all."""
    b = vk.base
    with fm.Graph(vk) as g:
        sinks = make(g, b)
        for name, (node, _sh) in sinks.items():
            if not vk.supports(node):
                raise RuntimeError(f"supports_op({name}) == false")
        graph = b.ggml_new_graph(g.ctx)
        for node, _sh in sinks.values():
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
        for name, (node, sh) in sinks.items():
            arr = np.empty(sh, dtype=np.float32)
            b.ggml_backend_tensor_get(
                node, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
            out[name] = arr
        return out


def main():
    t00 = time.perf_counter()
    # ---- Phase 0 gate ----
    wc_path = os.path.join(HERE, "weight-check-output.txt")
    wc_ok = os.path.exists(wc_path) and "WEIGHT_CHECK_DONE" in open(
        wc_path, encoding="utf-8", errors="replace").read()
    print(f"[s2s] phase-0 gate: weight-check WEIGHT_CHECK_DONE present: {wc_ok}",
          flush=True)
    assert wc_ok, ("weight-check did not pass -- layerwise comparison is "
                    "meaningless if the weights disagree; see "
                    "weight-check-output.txt")

    with open(os.path.join(HERE, "golden_prompt_ids.json"),
              encoding="utf-8") as f:
        golden = json.load(f)
    ids = [int(x) for x in golden["input_ids"]]
    assert len(ids) == 336
    M = 336

    vk = fm.GgmlVk()
    print(f"[s2s] torch {torch.__version__} ggml={vk.ggml_version} "
          f"device={vk.device_desc} free_MiB={vk.free_mib()[0]:.0f}",
          flush=True)
    ALL, emb, w_final, layer_types, _ = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    TL = [fm.torch_weights_full(W) if t == "full_attention"
          else fm.torch_weights_gdn(W)
          for W, t in zip(ALL, layer_types)]
    emb_f = torch.from_numpy(emb)
    w_final_t = torch.from_numpy(w_final)

    # ---- torch chain (per-layer inputs/outputs), T=336 ----
    t0 = time.perf_counter()
    H = emb_f[torch.tensor(ids, dtype=torch.long)]
    H_in_t = []   # torch input to layer l, numpy (M, 1024)
    H_out_t = []  # torch output of layer l, numpy (M, 1024)
    for li, Wt in enumerate(TL):
        H_in_t.append(H.numpy().astype(np.float32))
        if layer_types[li] == "full_attention":
            H = fm.ref_layer(H, Wt)
        else:
            H = fm.ref_layer0(H, Wt)
        H_out_t.append(H.numpy().astype(np.float32))
    H_ref = H_out_t[-1]
    Hf_ref = fm._rmsnorm_torch(torch.from_numpy(H_ref), w_final_t)
    logits_ref = (Hf_ref @ emb_f.T).numpy()
    print(f"[s2s] torch chain ms={(time.perf_counter() - t0) * 1e3:.0f} "
          f"ref_last_top1={int(logits_ref[-1].argmax())}", flush=True)

    # ---- Phase 1: whole-graph shoulder run ----
    t0 = time.perf_counter()
    res = fm.ResidentFullModel(vk, ALL, emb, w_final)
    res.bind(M)
    print(f"[s2s] whole-graph bind ms={(time.perf_counter() - t0) * 1e3:.0f} "
          f"nodes={res.n_nodes} weight_MiB={res.weight_bytes / 1048576:.1f}",
          flush=True)
    H_vk, logits_vk, sampled_vk = res.run(ids)
    res.close()
    mh = stats(H_vk, H_ref)
    ml = stats(logits_vk, logits_ref)
    print(f"[s2s-P1] whole-graph T=336: hidden max_abs={mh[0]:.3e} rms={mh[1]:.3e} "
          f"| logits max_abs={ml[0]:.3e} rms={ml[1]:.3e} "
          f"top1_agree={float(np.mean(logits_vk.argmax(-1) == logits_ref.argmax(-1))):.4f}",
          flush=True)
    # cross-check vs the diag npz (same whole graph, earlier run) + cuda npz
    z = np.load(os.path.join(HERE, "diag-336-full-logits.npz"))
    print(f"[s2s-P1] vs diag npz: vk_hidden max_abs="
          f"{stats(H_vk, z['vk_hidden'])[0]:.3e} "
          f"vk_logits max_abs={stats(logits_vk, z['vk_logits'])[0]:.3e} "
          f"ref_hidden max_abs={stats(H_ref, z['ref_hidden'])[0]:.3e} "
          f"ref_logits max_abs={stats(logits_ref, z['ref_logits'])[0]:.3e} "
          f"(expect 0.0: same graph, same ref)", flush=True)
    zc = np.load(os.path.join(HERE, "cuda-prefill.npz"))
    cuda_s = zc["cuda_sampled_T336"]  # (6, 336, 1024), layers SAMPLED
    cpu_s = zc["cpu_sampled_T336"]
    for i, li in enumerate(fm.SAMPLED):
        print(f"[s2s-P1] sampled L{li}: vk-vs-cuda max_abs="
              f"{stats(sampled_vk[li], cuda_s[i])[0]:.3e} "
              f"torch-vs-cuda max_abs={stats(H_out_t[li], cpu_s[i])[0]:.3e} "
              f"(2nd: torch chain vs cuda npz cpu sampled, expect ~0)",
              flush=True)

    # ---- Phase 2: per-layer isolated + cumulative ----
    print("[s2s-P2] per-layer runs (isolated + cumulative chain), T=336 ...",
          flush=True)
    layers = list(range(24))
    iso_out, cum_out = {}, {}
    iso_tab, cum_tab = {}, {}   # li -> {tensor: (max_abs, rms, ref_absmax)}
    H_in_v = H_in_t[0]          # VK chain input to layer 0 (== embed)
    vk_out_chain = {}           # li -> vk cumulative out, numpy
    for li in layers:
        typ = layer_types[li]
        W = ALL[li]
        # (a) isolated: VK + torch, both fed with the torch input
        t_nodes_v = ps.vk_layer_all(vk, W, H_in_t[li], typ)
        if typ == "full_attention":
            _Y, t_nodes_t = ps.ref_full_inter(
                torch.from_numpy(H_in_t[li]), TL[li])
        else:
            _Y, t_nodes_t = ps.ref_gdn_inter(
                torch.from_numpy(H_in_t[li]), TL[li])
        tab = {}
        for k in t_nodes_t:
            vk_a = t_nodes_v[k]
            ref_a = t_nodes_t[k]
            if k == "gdn":
                vk_a = vk_a[:M]
            tab[k] = stats(vk_a, ref_a)
            if k == "scores":
                # raw scores: only k<=q positions reach the softmax; the
                # masked upper triangle cannot affect P, so report it too.
                q_idx = np.arange(M)[:, None]
                k_idx = np.arange(M)[None, :]
                valid = (k_idx <= q_idx)  # (q, k)
                d = (vk_a.astype(np.float64)
                     - ref_a.astype(np.float64))[:, valid]
                tab["scores_causal"] = (
                    float(np.abs(d).max()),
                    float(np.sqrt((d ** 2).mean())),
                    float(np.abs(ref_a.astype(np.float64)).max()))
        iso_tab[li] = tab
        iso_out[li] = tab["out"][:2]
        # (b) cumulative: VK fed with the VK-chain input; torch intermediates
        # recomputed from that same (slightly wrong) input.
        c_nodes_v = ps.vk_layer_all(vk, W, H_in_v, typ)
        if typ == "full_attention":
            _Y, c_nodes_t = ps.ref_full_inter(
                torch.from_numpy(H_in_v), TL[li])
        else:
            _Y, c_nodes_t = ps.ref_gdn_inter(
                torch.from_numpy(H_in_v), TL[li])
        ctab = {}
        for k in c_nodes_t:
            vk_a = c_nodes_v[k]
            ref_a = c_nodes_t[k]
            if k == "gdn":
                vk_a = vk_a[:M]
            ctab[k] = stats(vk_a, ref_a)
            if k == "scores":
                q_idx = np.arange(M)[:, None]
                k_idx = np.arange(M)[None, :]
                valid = (k_idx <= q_idx)  # (q, k)
                d = (vk_a.astype(np.float64)
                     - ref_a.astype(np.float64))[:, valid]
                ctab["scores_causal"] = (
                    float(np.abs(d).max()),
                    float(np.sqrt((d ** 2).mean())),
                    float(np.abs(ref_a.astype(np.float64)).max()))
        cum_tab[li] = ctab
        cum_out[li] = stats(c_nodes_v["out"], H_out_t[li])[:2]
        H_in_v = c_nodes_v["out"]  # next layer's VK-chain input
        vk_out_chain[li] = c_nodes_v["out"]
        in_err = cum_out[li - 1][0] if li > 0 else 0.0  # == input error here
        print(f"[s2s-P2] L{li:2d} {typ[:4]}: iso_out max={iso_out[li][0]:.3e} "
              f"rms={iso_out[li][1]:.3e} | cum_out max={cum_out[li][0]:.3e} "
              f"rms={cum_out[li][1]:.3e} | in_err(max)={in_err:.3e}",
              flush=True)
    # cumulative curve vs the Phase-1 whole-graph sampled layers (validation
    # of the chained-graph proxy): chained cumulative out at L3..L23 vs the
    # whole-graph sampled outputs from Phase 1 (same process, same input).
    for li in fm.SAMPLED:
        print(f"[s2s-P2] chain-vs-wholegraph sampled L{li}: max_abs="
              f"{stats(vk_out_chain[li], sampled_vk[li])[0]:.3e} "
              f"(expect ~0: chained single-layer graphs reproduce the "
              f"whole graph)", flush=True)

    # ---- Phase 2 summary: first jump / fastest growth ----
    print("[s2s-P2] isolated per-layer OUT error (max_abs) by layer:",
          flush=True)
    print("[s2s-P2]   " + " ".join(f"L{li}:{iso_out[li][0]:.1e}"
                                   for li in layers), flush=True)
    print("[s2s-P2] cumulative per-layer OUT error (max_abs) by layer:",
          flush=True)
    print("[s2s-P2]   " + " ".join(f"L{li}:{cum_out[li][0]:.1e}"
                                   for li in layers), flush=True)
    # biggest single-layer jump in the cumulative curve
    jumps = {li: cum_out[li][0] - (cum_out[li - 1][0] if li > 0 else 0.0)
             for li in layers}
    jl = max(jumps, key=jumps.get)
    print(f"[s2s-P2] biggest cumulative jump: L{jl} "
          f"(+{jumps[jl]:.3e}, {layer_types[jl]}); isolated worst: "
          f"L{max(iso_out, key=lambda l: iso_out[l][0])} "
          f"({max(v[0] for v in iso_out.values()):.3e})", flush=True)
    # per-layer amplification: cum_out / iso_out (how much of the input
    # error survives + how much the layer adds)
    for li in layers:
        amp = (cum_out[li][0] / iso_out[li][0]) if iso_out[li][0] > 0 else 0.0
        print(f"[s2s-P2] L{li:2d} {layer_types[li][:4]}: iso={iso_out[li][0]:.3e} "
              f"cum={cum_out[li][0]:.3e} cum/iso={amp:.2f}", flush=True)

    # worst 2 layers by isolated out error (for Phase 3 + tensor tables)
    worst = sorted(layers, key=lambda l: iso_out[l][0], reverse=True)[:2]
    print(f"[s2s-P2] worst isolated layers: {worst} "
          f"({[layer_types[l] for l in worst]})", flush=True)
    for li in worst:
        print(f"[s2s-P2] --- L{li} ({layer_types[li]}) isolated "
              f"per-tensor max_abs (input err vs output err) ---", flush=True)
        in_e = stats(H_in_t[li], H_in_t[li])[0]  # 0 by construction
        print(f"[s2s-P2] L{li} input error: 0.0 (torch input, by design)",
              flush=True)
        for k, (ma, rms, ra) in iso_tab[li].items():
            print(f"[s2s-P2] L{li} iso {k:14s} max_abs={ma:.3e} rms={rms:.3e} "
                  f"ref_absmax={ra:.3e}", flush=True)
        print(f"[s2s-P2] --- L{li} cumulative-context per-tensor ---",
              flush=True)
        for k, (ma, rms, ra) in cum_tab[li].items():
            print(f"[s2s-P2] L{li} cum {k:14s} max_abs={ma:.3e} rms={rms:.3e} "
                  f"ref_absmax={ra:.3e}", flush=True)

    # ---- Phase 3: single-op probes on the worst layer ----
    wl = worst[0]
    wtyp = layer_types[wl]
    W = ALL[wl]
    print(f"[s2s-P3] single-op probes on worst layer L{wl} ({wtyp}), "
          f"real values, isolated (torch) input ...", flush=True)
    _Y, tn = (ps.ref_full_inter(torch.from_numpy(H_in_t[wl]), TL[wl])
              if wtyp == "full_attention" else
              ps.ref_gdn_inter(torch.from_numpy(H_in_t[wl]), TL[wl]))
    probes = {}

    def mm_probe(name, A_leaf_fn, B_np, ref_np):
        def make(g, b):
            A = A_leaf_fn(g)
            B = g.t2d(fm.GGML_F32, B_np.shape[1], B_np.shape[0],
                      np.ascontiguousarray(B_np))
            return {name: (b.ggml_mul_mat(g.ctx, A, B),
                           (B_np.shape[0], A_leaf_fn.n_out))}
        out = one_graph(vk, make)
        probes[name] = stats(out[name], ref_np)
        print(f"[s2s-P3] {name}: max_abs={probes[name][0]:.3e} "
              f"rms={probes[name][1]:.3e} ref_absmax={probes[name][2]:.3e}",
              flush=True)

    # NOTE: mm_leaf expects W in (K, N); A_leaf_fn.n_out is set by caller.
    def leaf_for(Wmat):
        def f(g):
            return fm.mm_leaf(g, Wmat)
        f.n_out = Wmat.shape[1]
        return f

    if wtyp == "full_attention":
        mm_probe("mm_qproj", leaf_for(W["Wq_Q"]), tn["norm_in"],
                 tn["q_proj"])
        mm_probe("mm_gateproj", leaf_for(W["Wq_G"]), tn["norm_in"],
                 tn["gate_proj"])
        mm_probe("mm_kproj", leaf_for(W["Wk"]), tn["norm_in"],
                 tn["k_proj"])
        mm_probe("mm_oproj", leaf_for(W["Wo"]), tn["gated"],
                 tn["o_proj"])
        mm_probe("mm_mlp_gate", leaf_for(W["Wg"]), tn["norm_post"],
                 tn["mlp_gate"])
        mm_probe("mm_mlp_down", leaf_for(W["Wd"]), tn["mlp_h"],
                 tn["mlp_out"])
    else:
        mm_probe("mm_qkv", leaf_for(W["Wqkv"]), tn["norm_in"], tn["qkv"])
        mm_probe("mm_z", leaf_for(W["Wz"]), tn["norm_in"], tn["z"])
        mm_probe("mm_out", leaf_for(W["Wout"]), tn["final2"],
                 tn["attn_out"])
        mm_probe("mm_mlp_gate", leaf_for(W["Wg"]), tn["norm_post"],
                 tn["mlp_gate"])
        mm_probe("mm_mlp_down", leaf_for(W["Wd"]), tn["mlp_h"],
                 tn["mlp_out"])

    # rms_norm probe (real input + real weight): norm_in path and post path
    for pname, x_np, w_np, ref_np in (
            ("rmsnorm_in", H_in_t[wl], W["w_in"], tn["norm_in"]),
            ("rmsnorm_post", tn["resid1"], W["w_post"], tn["norm_post"])):
        def make(g, b, x_np=x_np, w_np=w_np):
            X = g.t2d(fm.GGML_F32, x_np.shape[1], x_np.shape[0],
                      np.ascontiguousarray(x_np))
            Wn = g.t1d(fm.GGML_F32, w_np.shape[0],
                       np.ascontiguousarray(w_np, dtype=np.float32))
            y = b.ggml_mul(g.ctx, b.ggml_rms_norm(
                g.ctx, X, ctypes.c_float(fm.EPS)), Wn)
            return {pname: (y, x_np.shape)}
        out = one_graph(vk, make)
        probes[pname] = stats(out[pname], ref_np)
        print(f"[s2s-P3] {pname}: max_abs={probes[pname][0]:.3e} "
              f"rms={probes[pname][1]:.3e} ref_absmax={probes[pname][2]:.3e}",
              flush=True)

    if wtyp == "full_attention":
        # S-matmul with real rope Q/K (K=256)
        def make_S(g, b):
            Qp = g.t3d(fm.GGML_F32, 256, M, 8,
                       np.ascontiguousarray(
                           tn["rope_q"].transpose(1, 0, 2)))
            Kp = g.t3d(fm.GGML_F32, 256, M, 2,
                       np.ascontiguousarray(
                           tn["rope_k"].transpose(1, 0, 2)))
            return {"S": (b.ggml_mul_mat(g.ctx, Kp, Qp), (8, M, M))}
        out = one_graph(vk, make_S)
        probes["mm_scores"] = stats(out["S"], tn["scores"])
        print(f"[s2s-P3] mm_scores (K=256, GQA bcast): max_abs="
              f"{probes['mm_scores'][0]:.3e} rms={probes['mm_scores'][1]:.3e} "
              f"ref_absmax={probes['mm_scores'][2]:.3e}", flush=True)
        # softmax with real S
        def make_P(g, b):
            S = g.t3d(fm.GGML_F32, M, M, 8,
                      np.ascontiguousarray(tn["scores"]))
            mask = g.t2d(fm.GGML_F32, M, M, fm.causal_mask_np(M))
            return {"P": (b.ggml_soft_max_ext(g.ctx, S, mask, fm.SCALE, 0.0),
                          (8, M, M))}
        out = one_graph(vk, make_P)
        probes["softmax"] = stats(out["P"], tn["softmax"])
        print(f"[s2s-P3] softmax (real S): max_abs={probes['softmax'][0]:.3e} "
              f"rms={probes['softmax'][1]:.3e} "
              f"ref_absmax={probes['softmax'][2]:.3e}", flush=True)
        # PV-matmul with real P/V (K=M=336)
        def make_PV(g, b):
            Vt = g.t3d(fm.GGML_F32, M, 256, 2,
                       np.ascontiguousarray(tn["v_cont"]))
            P = g.t3d(fm.GGML_F32, M, M, 8,
                      np.ascontiguousarray(tn["softmax"]))
            return {"PV": (b.ggml_mul_mat(g.ctx, Vt, P), (8, M, 256))}
        out = one_graph(vk, make_PV)
        probes["mm_pv"] = stats(out["PV"], tn["pv"])
        print(f"[s2s-P3] mm_pv (K=336): max_abs={probes['mm_pv'][0]:.3e} "
              f"rms={probes['mm_pv'][1]:.3e} "
              f"ref_absmax={probes['mm_pv'][2]:.3e}", flush=True)
    else:
        # ssm_conv + silu with real qkv
        def make_conv(g, b):
            QKV = g.t2d(fm.GGML_F32, 6144, M,
                        np.ascontiguousarray(tn["qkv"]))
            Aconv = g.t2d(fm.GGML_F32, fm.D_CONV, fm.QKV_DIM,
                          np.ascontiguousarray(W["Wconv"].astype(np.float32)))
            qkv3 = b.ggml_reshape_3d(g.ctx, QKV, fm.QKV_DIM, M, 1)
            qkvT = b.ggml_transpose(g.ctx, qkv3)
            cs = g.t3d(fm.GGML_F32, fm.D_CONV - 1, fm.QKV_DIM, 1,
                       np.zeros((fm.QKV_DIM, fm.D_CONV - 1),
                                dtype=np.float32))
            conv_in = b.ggml_concat(g.ctx, cs, qkvT, 0)
            conv = b.ggml_ssm_conv(g.ctx, conv_in, Aconv)
            conv_s = b.ggml_silu(g.ctx, conv)
            return {"conv": (conv, (M, 6144)),
                    "conv_silu": (conv_s, (M, 6144))}
        out = one_graph(vk, make_conv)
        for k in ("conv", "conv_silu"):
            probes[k] = stats(out[k], tn[k])
            print(f"[s2s-P3] {k}: max_abs={probes[k][0]:.3e} "
                  f"rms={probes[k][1]:.3e} ref_absmax={probes[k][2]:.3e}",
                  flush=True)
        # fused GDN with real q/k/v/g/beta
        def make_gdn(g, b):
            q = b.ggml_new_tensor_4d(g.ctx, fm.GGML_F32, 128, 16, M, 1)
            k = b.ggml_new_tensor_4d(g.ctx, fm.GGML_F32, 128, 16, M, 1)
            v = b.ggml_new_tensor_4d(g.ctx, fm.GGML_F32, 128, 16, M, 1)
            g4 = b.ggml_new_tensor_4d(g.ctx, fm.GGML_F32, 1, 16, M, 1)
            b4 = b.ggml_new_tensor_4d(g.ctx, fm.GGML_F32, 1, 16, M, 1)
            st = b.ggml_new_tensor_4d(g.ctx, fm.GGML_F32, 128, 128, 16, 1)
            g.leaves.append((q, np.ascontiguousarray(tn["q_l2"])))
            g.leaves.append((k, np.ascontiguousarray(tn["k_l2"])))
            g.leaves.append((v, np.ascontiguousarray(tn["v_view"])))
            g.leaves.append((g4, np.ascontiguousarray(tn["gate"])))
            g.leaves.append((b4, np.ascontiguousarray(tn["beta"])))
            g.leaves.append((st, np.zeros((16, 128, 128),
                                          dtype=np.float32)))
            gdn = b.ggml_gated_delta_net(g.ctx, q, k, v, g4, b4, st, 1)
            return {"gdn": (gdn, (M + 128, 2048))}
        out = one_graph(vk, make_gdn)
        probes["gdn_fused"] = stats(out["gdn"][:M], tn["gdn"])
        print(f"[s2s-P3] gdn_fused (real q/k/v/g/beta): max_abs="
              f"{probes['gdn_fused'][0]:.3e} rms={probes['gdn_fused'][1]:.3e} "
              f"ref_absmax={probes['gdn_fused'][2]:.3e}", flush=True)

    # K-scaling random matmul probe: does mul_mat error grow with K?
    rng = np.random.default_rng(7)
    print("[s2s-P3] K-scaling random matmul probe (M=336, N=1024):",
          flush=True)
    for K in (256, 1024, 2048, 3584):
        A = rng.standard_normal((1024, K)).astype(np.float32) * 0.05
        X = rng.standard_normal((M, K)).astype(np.float32) * 0.1

        def make(g, b, A=A, X=X):
            # mm_leaf takes W in (in, out); A is torch (out, in), so pass A.T.
            Al = fm.mm_leaf(g, np.ascontiguousarray(A.T))
            Bl = g.t2d(fm.GGML_F32, X.shape[1], X.shape[0],
                       np.ascontiguousarray(X))
            return {"Y": (b.ggml_mul_mat(g.ctx, Al, Bl), (M, 1024))}
        out = one_graph(vk, make)
        ref = (torch.from_numpy(X) @ torch.from_numpy(A).T).numpy()
        s = stats(out["Y"], ref)
        print(f"[s2s-P3] K={K}: max_abs={s[0]:.3e} rms={s[1]:.3e} "
              f"ref_absmax={s[2]:.3e}", flush=True)
        probes[f"mm_K{K}"] = s

    # ---- Phase 4: save tables + worst-layer tensors ----
    save = {
        "iso_out_max": np.array([iso_out[l][0] for l in layers]),
        "iso_out_rms": np.array([iso_out[l][1] for l in layers]),
        "cum_out_max": np.array([cum_out[l][0] for l in layers]),
        "cum_out_rms": np.array([cum_out[l][1] for l in layers]),
        "worst_layers": np.array(worst, dtype=np.int32),
        "whole_hidden_max": np.array([mh[0]]),
        "whole_logits_max": np.array([ml[0]]),
        "ids": np.array(ids, dtype=np.int32),
    }
    # per-tensor tables (rows = layers, cols = tensor names, union order)
    all_keys = []
    for li in layers:
        for k in iso_tab[li]:
            if k not in all_keys:
                all_keys.append(k)
    save["tensor_keys"] = np.array(all_keys)
    iso_m = np.zeros((24, len(all_keys)))
    cum_m = np.zeros((24, len(all_keys)))
    for li in layers:
        for j, k in enumerate(all_keys):
            if k in iso_tab[li]:
                iso_m[li, j] = iso_tab[li][k][0]
                cum_m[li, j] = cum_tab[li][k][0]
    save["iso_tensor_max"] = iso_m
    save["cum_tensor_max"] = cum_m
    # worst-layer full tensors (isolated input, vk + ref) for re-analysis
    for li in worst:
        typ = layer_types[li]
        vn = ps.vk_layer_all(vk, ALL[li], H_in_t[li], typ)
        _Y, tn2 = (ps.ref_full_inter(torch.from_numpy(H_in_t[li]), TL[li])
                   if typ == "full_attention" else
                   ps.ref_gdn_inter(torch.from_numpy(H_in_t[li]), TL[li]))
        for k in tn2:
            va = vn[k][:M] if k == "gdn" else vn[k]
            save[f"worst{li}_vk_{k}"] = va
            save[f"worst{li}_ref_{k}"] = tn2[k]
        save[f"worst{li}_in"] = H_in_t[li]
    out_path = os.path.join(HERE, "shoulder2shoulder.npz")
    np.savez(out_path, **save)
    print(f"[s2s-save] wrote {out_path} ({os.path.getsize(out_path)} bytes)",
          flush=True)
    print(f"[s2s] total_ms={(time.perf_counter() - t00) * 1e3:.0f}")
    print("SHOULDER_DONE")


if __name__ == "__main__":
    raise SystemExit(main())
