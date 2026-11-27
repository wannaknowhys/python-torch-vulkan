# _m9_debug.py -- M9 debugging: stage-by-stage intermediates, rebuild vs resident.
# Run: python -u _m9_debug.py  (unbuffered so the crash point is visible)
# NOTE: one Graph is single-use (alloc_ctx_tensors cannot run twice on one
# ctx), so every stage builds a fresh Graph and runs only its own node.
import config  # local paths (see config.py)
import importlib.util
import numpy as np
import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location(
    "lf", str(config.WORK_DIR / "layer-forward-vk.py"))
lf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lf)

vk = lf.GgmlVk()
print(f"torch {torch.__version__} ggml {vk.ggml_version} free={vk.free_mib()[0]:.0f} MiB",
      flush=True)

W, cfg = lf.load_layer_weights()
Wt = lf.torch_weights(W)
for n in ("input_layernorm.weight", "self_attn.q_norm.weight"):
    t = W["raw_bf16"][n].float().numpy()
    print(f"[wstats] {n}: mean={t.mean():.4f} min={t.min():.4f} max={t.max():.4f}",
          flush=True)

rng = np.random.default_rng(777)
M = 8
X0 = rng.standard_normal((M, lf.HIDDEN)).astype(np.float32) * 0.1
xt = torch.from_numpy(X0)


def torch_stages(x_t, Wd):
    M = x_t.shape[0]
    h = lf._rmsnorm_torch(x_t, Wd["w_in"])
    qfull = h @ Wd["Wq"].T
    qg = qfull.view(M, lf.HEADS, lf.HEAD_DIM * 2)
    q = qg[..., :lf.HEAD_DIM]
    gate = qg[..., lf.HEAD_DIM:]
    qn = lf._rmsnorm_torch(q, Wd["w_qn"])
    qr = lf._rope_torch(qn, M)
    k = lf._rope_torch(lf._rmsnorm_torch(
        (h @ Wd["Wk"].T).view(M, lf.KV_HEADS, lf.HEAD_DIM), Wd["w_kn"]), M)
    v = (h @ Wd["Wv"].T).view(M, lf.KV_HEADS, lf.HEAD_DIM)
    qq, kk, vv = qr.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    kr = kk.repeat_interleave(4, dim=0)
    vr = vv.repeat_interleave(4, dim=0)
    attn = torch.matmul(qq, kr.transpose(1, 2)) * lf.SCALE
    causal = torch.triu(torch.ones(M, M, dtype=torch.bool), diagonal=1)
    attn = attn.masked_fill(causal, float("-inf"))
    attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(qq.dtype)
    o = torch.matmul(attn, vr).transpose(0, 1).reshape(M, 2048)
    gated = o * torch.sigmoid(gate.reshape(M, 2048))
    ao = gated @ Wd["Wo"].T
    r1 = x_t + ao
    h2 = lf._rmsnorm_torch(r1, Wd["w_post"])
    mlp = (F.silu(h2 @ Wd["Wg"].T) * (h2 @ Wd["Wu"].T)) @ Wd["Wd"].T
    return {"Hn": h.numpy(), "Q2": q.reshape(M, 2048).numpy(),
            "G2": gate.reshape(M, 2048).numpy(),
            "Qn": qn.reshape(M, 2048).numpy(),
            "Qr": qr.reshape(M, 2048).numpy(),
            "O2": o.numpy(), "Gs": torch.sigmoid(gate.reshape(M, 2048)).numpy(),
            "Og": gated.numpy(), "Ao": ao.numpy(), "R1": r1.numpy(),
            "H2": h2.numpy(), "Ym": mlp.numpy(),
            "Y": (r1 + mlp).numpy()}


ts = torch_stages(xt, Wt)
print("[torch-stages] ref Y absmax=%.4e rms=%.4e" % (
    np.abs(ts["Y"]).max(), np.sqrt((ts["Y"].astype(np.float64) ** 2).mean())),
    flush=True)


def cmp(name, out, ref, tol=2e-3):
    d = float(np.abs(out.astype(np.float64) - ref.astype(np.float64)).max())
    print(f"[stage {name}] max_abs={d:.3e} ref_absmax={float(np.abs(ref).max()):.3e} "
          f"out_absmax={float(np.abs(out).max()):.3e} pass={d < tol}", flush=True)
    return d < tol


def build_graph():
    g = lf.Graph(vk)
    Aq = lf.mm_leaf(g, W["Wq_Q"]); Ag = lf.mm_leaf(g, W["Wq_G"])
    Ak = lf.mm_leaf(g, W["Wk"]); Av = lf.mm_leaf(g, W["Wv"])
    Ao = lf.mm_leaf(g, W["Wo"])
    Amlpg = lf.mm_leaf(g, W["Wg"]); Amlpu = lf.mm_leaf(g, W["Wu"])
    Amlpd = lf.mm_leaf(g, W["Wd"])
    Wn_in = g.t1d(lf.GGML_F32, lf.HIDDEN, W["w_in"])
    Wn_post = g.t1d(lf.GGML_F32, lf.HIDDEN, W["w_post"])
    Wn_q = g.t1d(lf.GGML_F32, lf.HEAD_DIM, W["w_qn"])
    Wn_k = g.t1d(lf.GGML_F32, lf.HEAD_DIM, W["w_kn"])
    B = g.t2d(lf.GGML_F32, lf.HIDDEN, M, np.ascontiguousarray(X0))
    pos = g.t2d(lf.GGML_I32, M, 1, np.arange(M, dtype=np.int32))
    mask = g.t2d(lf.GGML_F32, M, M, lf.causal_mask_np(M))
    Y, nodes = lf.layer_graph_nodes(vk, g.ctx, B, Aq, Ag, Ak, Av, Ao,
                                    Amlpg, Amlpu, Amlpd, Wn_in, Wn_post,
                                    Wn_q, Wn_k, pos, mask, M)
    return g, nodes


order = [("norm_in", "Hn", (M, 1024)), ("q_proj", "Q2", (M, 2048)),
         ("gate_proj", "G2", (M, 2048)), ("q_norm", "Qn", (M, 2048)),
         ("rope_q", "Qr", (M, 2048)),
         ("attn_out", "O2", (M, 2048)), ("gate_sigmoid", "Gs", (M, 2048)),
         ("gated", "Og", (M, 2048)), ("o_proj", "Ao", (M, 1024)),
         ("resid1", "R1", (M, 1024)), ("norm_post", "H2", (M, 1024)),
         ("mlp_out", "Ym", (M, 1024)), ("out", "Y", (M, 1024))]
for node_name, stage_name, shape in order:
    print(f"[rebuild] fresh graph, running node {node_name} ...", flush=True)
    g, nodes = build_graph()
    try:
        out = g.run(nodes[node_name], shape, np.float32)
        cmp("rebuild-" + stage_name, out, ts[stage_name])
    finally:
        g.close()

# ---- resident, seq 8 ----
print("[resident] bind + run, seq 8", flush=True)
res = lf.ResidentLayer(vk, W, qnorm_1d=True)
res.bind(M)
out = res.run(X0)
cmp("resident-Y", out, ts["Y"])
print("[resident] run again same X0", flush=True)
out2 = res.run(X0)
print("[resident] rerun diff=%.3e" % float(np.abs(out2 - out).max()), flush=True)
res.close()
print("DEBUG_DONE", flush=True)
