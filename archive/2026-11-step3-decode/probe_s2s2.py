# probe_s2s2.py -- follow-up: WHY is the in-graph S error (0.31 raw at
# T=336) ~700x the same mul_mat with contiguous leaf inputs (4.3e-04)?
# The only difference left is HOW S's inputs arrive: in the graph they are
# permute VIEWS (highly strided: heads every 256 elements) of the rope
# outputs; in the probe they were contiguous leaves. This script isolates
# that one variable at T=336 with real L23 values (isolated torch input):
#  A: Qn/Kn leaves -> rope_ext -> permute -> mul_mat (exact graph path)
#  A2: Qr/Kr contiguous leaves (torch rope values) -> permute -> mul_mat
#      (strided views, no rope kernel)
#  B: Qp/Kp contiguous leaves -> mul_mat (already known: ~4e-04; rerun here
#     for a same-inputs comparison)
#  C: rope alone: Qn leaf -> rope_ext (isolates the rope kernel at T=336)
#  D: A2 + explicit cont() copies of the permuted tensors before mul_mat
#     (if D is clean while A/A2 are dirty, materialising Qp/Kp is both the
#     diagnosis AND a candidate fix direction -- fix itself NOT applied)
# Also E: A at T=8 (is the effect T-dependent?).
# New script: subprocess first. Run with the same venv python.
import ctypes
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ps = _load("probe_s2s", os.path.join(HERE, "probe_s2s.py"))
fm = ps.fm


def stats(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return (float(np.abs(d).max()), float(np.sqrt((d ** 2).mean())),
            float(np.abs(b.astype(np.float64)).max()))


def run_graph(vk, make, fetch):
    """make(g, b) builds leaves+nodes, returns dict name->ptr; fetch is
    {name: numpy_shape}. Build from all returned ptrs, compute, fetch."""
    b = vk.base
    with fm.Graph(vk) as g:
        sinks = make(g, b)
        for name, node in sinks.items():
            if not vk.supports(node):
                raise RuntimeError(f"supports_op({name}) == false")
        graph = b.ggml_new_graph(g.ctx)
        for node in sinks.values():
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
        for name, sh in fetch.items():
            arr = np.empty(sh, dtype=np.float32)
            b.ggml_backend_tensor_get(
                sinks[name], arr.ctypes.data_as(ctypes.c_void_p),
                0, arr.nbytes)
            out[name] = arr
        return out


def main():
    t00 = time.perf_counter()
    with open(os.path.join(HERE, "golden_prompt_ids.json"),
              encoding="utf-8") as f:
        golden = json.load(f)
    ids = [int(x) for x in golden["input_ids"]]
    M = 336
    vk = fm.GgmlVk()
    print(f"[p2] torch {torch.__version__} ggml={vk.ggml_version} "
          f"free_MiB={vk.free_mib()[0]:.0f}", flush=True)
    ALL, emb, w_final, layer_types, _ = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    TL = [fm.torch_weights_full(W) if t == "full_attention"
          else fm.torch_weights_gdn(W)
          for W, t in zip(ALL, layer_types)]
    emb_f = torch.from_numpy(emb)
    # torch chain to L23 input (isolated = torch values throughout)
    H = emb_f[torch.tensor(ids, dtype=torch.long)]
    for li in range(23):
        Wt = TL[li]
        H = fm.ref_layer(H, Wt) if layer_types[li] == "full_attention" \
            else fm.ref_layer0(H, Wt)
    H_in = H.numpy().astype(np.float32)
    _Y, tn = ps.ref_full_inter(torch.from_numpy(H_in), TL[23])
    W23 = ALL[23]
    print(f"[p2] L23 torch intermediates ready; "
          f"S raw ref_absmax={np.abs(tn['scores']).max():.3e}", flush=True)

    def pos_leaf(g, M_):
        return g.t2d(fm.GGML_I32, M_, 1, np.arange(M_, dtype=np.int32))

    # ---- C: rope alone (leaf Qn -> rope_ext) ----
    def make_C(g, b):
        Qn = g.t3d(fm.GGML_F32, 256, 8, M,
                   np.ascontiguousarray(tn["q_norm"]))
        Qr = fm.rope_node(vk, g.ctx, Qn, pos_leaf(g, M))
        return {"rope_q": Qr}
    out = run_graph(vk, make_C, {"rope_q": (M, 8, 256)})
    s = stats(out["rope_q"], tn["rope_q"])
    print(f"[p2-C] rope alone: max_abs={s[0]:.3e} rms={s[1]:.3e} "
          f"ref_absmax={s[2]:.3e} (in-layer rope_q was 1.17e-04)",
          flush=True)

    # ---- B: contiguous Qp/Kp leaves -> S ----
    def make_B(g, b):
        Qp = g.t3d(fm.GGML_F32, 256, M, 8,
                   np.ascontiguousarray(tn["rope_q"].transpose(1, 0, 2)))
        Kp = g.t3d(fm.GGML_F32, 256, M, 2,
                   np.ascontiguousarray(tn["rope_k"].transpose(1, 0, 2)))
        return {"S": b.ggml_mul_mat(g.ctx, Kp, Qp)}
    out = run_graph(vk, make_B, {"S": (8, M, M)})
    s = stats(out["S"], tn["scores"])
    print(f"[p2-B] contiguous-leaf S: max_abs={s[0]:.3e} rms={s[1]:.3e} "
          f"ref_absmax={s[2]:.3e} (main-run probe: 4.27e-04)", flush=True)

    # ---- A2: contiguous Qr/Kr leaves -> permute views -> S ----
    def make_A2(g, b):
        Qr = g.t3d(fm.GGML_F32, 256, 8, M,
                   np.ascontiguousarray(tn["rope_q"]))
        Kr = g.t3d(fm.GGML_F32, 256, 2, M,
                   np.ascontiguousarray(tn["rope_k"]))
        Qp = b.ggml_permute(g.ctx, Qr, 0, 2, 1, 3)
        Kp = b.ggml_permute(g.ctx, Kr, 0, 2, 1, 3)
        return {"S": b.ggml_mul_mat(g.ctx, Kp, Qp)}
    out = run_graph(vk, make_A2, {"S": (8, M, M)})
    s = stats(out["S"], tn["scores"])
    print(f"[p2-A2] permute-view S (no rope kernel): max_abs={s[0]:.3e} "
          f"rms={s[1]:.3e} ref_absmax={s[2]:.3e} "
          f"(in-layer S was 3.07e-01)", flush=True)

    # ---- D: A2 + explicit cont() of the permuted tensors before S ----
    def make_D(g, b):
        Qr = g.t3d(fm.GGML_F32, 256, 8, M,
                   np.ascontiguousarray(tn["rope_q"]))
        Kr = g.t3d(fm.GGML_F32, 256, 2, M,
                   np.ascontiguousarray(tn["rope_k"]))
        Qp = b.ggml_cont(g.ctx, b.ggml_permute(g.ctx, Qr, 0, 2, 1, 3))
        Kp = b.ggml_cont(g.ctx, b.ggml_permute(g.ctx, Kr, 0, 2, 1, 3))
        return {"S": b.ggml_mul_mat(g.ctx, Kp, Qp)}
    out = run_graph(vk, make_D, {"S": (8, M, M)})
    s = stats(out["S"], tn["scores"])
    print(f"[p2-D] cont(permute) S: max_abs={s[0]:.3e} rms={s[1]:.3e} "
          f"ref_absmax={s[2]:.3e}", flush=True)

    # ---- A: exact graph path: Qn/Kn leaves -> rope -> permute -> S ----
    def make_A(g, b):
        Qn = g.t3d(fm.GGML_F32, 256, 8, M,
                   np.ascontiguousarray(tn["q_norm"]))
        Kn = g.t3d(fm.GGML_F32, 256, 2, M,
                   np.ascontiguousarray(tn["k_norm"]))
        pos = pos_leaf(g, M)
        Qr = fm.rope_node(vk, g.ctx, Qn, pos)
        Kr = fm.rope_node(vk, g.ctx, Kn, pos)
        Qp = b.ggml_permute(g.ctx, Qr, 0, 2, 1, 3)
        Kp = b.ggml_permute(g.ctx, Kr, 0, 2, 1, 3)
        S = b.ggml_mul_mat(g.ctx, Kp, Qp)
        return {"S": S, "rope_q": Qr}
    out = run_graph(vk, make_A, {"S": (8, M, M), "rope_q": (M, 8, 256)})
    s = stats(out["S"], tn["scores"])
    sr = stats(out["rope_q"], tn["rope_q"])
    print(f"[p2-A] exact-path S: max_abs={s[0]:.3e} rms={s[1]:.3e} "
          f"ref_absmax={s[2]:.3e} | rope_q in this graph: "
          f"max_abs={sr[0]:.3e} rms={sr[1]:.3e}", flush=True)

    # ---- E: A at T=8 (same construction, golden prefix) ----
    M8 = 8
    ids8 = ids[:8]
    H8 = emb_f[torch.tensor(ids8, dtype=torch.long)]
    for li in range(23):
        Wt = TL[li]
        H8 = fm.ref_layer(H8, Wt) if layer_types[li] == "full_attention" \
            else fm.ref_layer0(H8, Wt)
    _Y8, tn8 = ps.ref_full_inter(H8, TL[23])

    def make_E(g, b):
        Qn = g.t3d(fm.GGML_F32, 256, 8, M8,
                   np.ascontiguousarray(tn8["q_norm"]))
        Kn = g.t3d(fm.GGML_F32, 256, 2, M8,
                   np.ascontiguousarray(tn8["k_norm"]))
        pos = pos_leaf(g, M8)
        Qr = fm.rope_node(vk, g.ctx, Qn, pos)
        Kr = fm.rope_node(vk, g.ctx, Kn, pos)
        Qp = b.ggml_permute(g.ctx, Qr, 0, 2, 1, 3)
        Kp = b.ggml_permute(g.ctx, Kr, 0, 2, 1, 3)
        return {"S": b.ggml_mul_mat(g.ctx, Kp, Qp)}
    out = run_graph(vk, make_E, {"S": (8, M8, M8)})
    s = stats(out["S"], tn8["scores"])
    print(f"[p2-E] exact-path S at T=8: max_abs={s[0]:.3e} rms={s[1]:.3e} "
          f"ref_absmax={s[2]:.3e} (probe T=8 raw S was 2.20e-01)",
          flush=True)
    print(f"[p2] total_ms={(time.perf_counter() - t00) * 1e3:.0f}")
    print("PROBE_S2S2_DONE")


if __name__ == "__main__":
    raise SystemExit(main())
