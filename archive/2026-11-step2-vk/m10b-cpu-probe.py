"""CPU-backend control for the full-model dot phase: the SAME backward graph
as probe_full_b (dots from phase-A dcores), but allocated + computed on the
ggml CPU backend instead of Vulkan. If CPU weight grads are correct
(rel ~1e-4) while Vulkan's are ~1e-2, the error is a Vulkan-backend
large-graph effect (buffer reuse / scheduling); if CPU shows the same
~1e-2, it is a graph-construction issue."""
import sys, os, time
import numpy as np
HERE = r"F:\Dev\rx590-py-explore"
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "m10b", os.path.join(HERE, "m10b-backward-complete.py"))
m10b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m10b)
fm = m10b.fm
import ctypes

T = 8
t_start = time.perf_counter()
npz = np.load(os.path.join(HERE, "m10b-full-a-T8.npz"))
ids = npz["ids"]
vk = fm.GgmlVk()
B = m10b.bind_backward(vk)
b = vk.base
# CPU backend.
cpu_dll = ctypes.CDLL(os.path.join(r"O:\llama.cpp\build\bin", "ggml-cpu.dll"))
assert hasattr(cpu_dll, "ggml_backend_cpu_init"), "ggml_backend_cpu_init missing"
cpu_dll.ggml_backend_cpu_init.restype = ctypes.c_void_p
cpu_dll.ggml_backend_cpu_init.argtypes = []
cpu_backend = cpu_dll.ggml_backend_cpu_init()
assert cpu_backend, "cpu backend init returned NULL"
print(f"[cpu] backend={hex(cpu_backend)}", flush=True)
ALL, emb, w_final, layer_types, _ = fm.load_all_weights()
fm.LAYER_TYPES = layer_types
cotangents = {}
for li in range(fm.N_LAYERS):
    if fm.LAYER_TYPES[li] != "linear_attention":
        continue
    dql, dkl, dv, dg, dbeta = m10b.gdn_vjp_torch(
        npz[f"ql{li}"], npz[f"kl{li}"], npz[f"v{li}"],
        npz[f"gate{li}"], npz[f"beta{li}"], npz[f"dcore_vk{li}"])
    cotangents[li] = {"dql": dql, "dkl": dkl, "dv": dv, "dg": dg, "dbeta": dbeta}
print("[cpu] VJP done", flush=True)
core_values = {li: npz[f"core{li}"] for li in cotangents}
mdl = m10b.build_full_model(vk, T, ALL, emb, w_final, False, True,
                            core_values=core_values, cotangents=cotangents)
ctx = mdl["ctx"]
gf_b, gb, n_fb, n_bb = m10b.expand_backward(
    vk, B, ctx, mdl["loss_b"], mdl["params"], size=16384)
print(f"[cpu] bwd fwd_nodes={n_fb} bwd_nodes={n_bb}", flush=True)
buf = b.ggml_backend_alloc_ctx_tensors(ctx, cpu_backend)
assert buf, "alloc returned NULL"
for ptr, arr in mdl["leaves"]:
    b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                              0, arr.nbytes)
m10b.tensor_set_i32(b, mdl["ids_leaf"], ids)
gloss = b.ggml_graph_get_grad(gb, mdl["loss_b"])
m10b.tensor_set(b, gloss, np.ones((1,), dtype=np.float32))
t0 = time.perf_counter()
st = b.ggml_backend_graph_compute(cpu_backend, gb)
print(f"[cpu] backward compute status={st} ({time.perf_counter()-t0:.1f}s)", flush=True)
assert st == 0
H_b = m10b.tensor_get(b, mdl["H_out_b"], (T, fm.HIDDEN))
logits_b = m10b.tensor_get(b, mdl["logits_b"], (T, fm.VOCAB))
print(f"[cpu] bwd-graph fwd hidden={m10b.maxabs(H_b, npz['H_torch']):.3e} "
      f"logits={m10b.maxabs(logits_b, npz['logits_torch']):.3e}", flush=True)
rows, worst, worst_name = {}, 0.0, None
for name, ptr, tshape in mdl["param_meta"]:
    if name in ("conv_states", "state0", "embed") or name.endswith(".core"):
        continue
    gv = b.ggml_graph_get_grad(gb, ptr)
    if not gv:
        rows[name] = {"err": None, "torch_rms": float("nan")}; continue
    garr = m10b.tensor_get(b, gv, tshape)
    if name.endswith(".dt_tiled"):
        li = int(name.split(".")[0][1:])
        tref = npz[f"tg_L{li}.dt_bias"]
        e = m10b.maxabs(garr.sum(axis=0), tref)
        rows[name] = {"err": e, "torch_rms": m10b.rms(tref)}
    elif name.endswith(".ssm_tiled"):
        li = int(name.split(".")[0][1:])
        ssm_a = ALL[li]["ssm_a"]
        tref = npz[f"tg_L{li}.A_log"]
        e = m10b.maxabs(garr.sum(axis=0) * ssm_a, tref)
        rows[name] = {"err": e, "torch_rms": m10b.rms(tref)}
    else:
        tref = npz[f"tg_{name}"]
        e = m10b.maxabs(garr, tref)
        rows[name] = {"err": e, "torch_rms": m10b.rms(tref)}
    if rows[name]["err"] is not None and rows[name]["err"] > worst:
        worst, worst_name = rows[name]["err"], name
hgrad_errs = {}
for li in range(fm.N_LAYERS):
    gv = b.ggml_graph_get_grad(gb, mdl["nodes_b"][f"L{li}-out"])
    if not gv:
        hgrad_errs[li] = None; continue
    hgrad_errs[li] = m10b.maxabs(
        m10b.tensor_get(b, gv, (T, fm.HIDDEN)), npz[f"tg_Hgrad{li}"])
rel_rows = {k: (v["err"] / v["torch_rms"] if v["err"] is not None else None)
            for k, v in rows.items()}
worst_rel = max(v for v in rel_rows.values() if v is not None)
worst_rel_name = max(rel_rows, key=lambda k: rel_rows[k] or -1)
hg_rel = {li: hgrad_errs[li] / m10b.rms(npz[f"tg_Hgrad{li}"])
          for li in hgrad_errs if hgrad_errs[li] is not None}
print(f"[cpu] worst_grad_rel={worst_rel:.3e}({worst_rel_name}) "
      f"worst_hgrad_rel={max(hg_rel.values()):.3e} "
      f"worst_grad_abs={worst:.3e}({worst_name})", flush=True)
# per-type median rel, for the 1D-vs-2D split
from collections import defaultdict
byt = defaultdict(list)
for k, v in rel_rows.items():
    if v is None: continue
    byt[k.split(".")[1] if "." in k else k].append(v)
for typ in sorted(byt):
    vs = sorted(byt[typ])
    print(f"  [cpu] {typ:>10}: median={vs[len(vs)//2]:.2e} max={vs[-1]:.2e}", flush=True)
print(f"M10B_PROBE_DONE cpu-dot-T8 {'PASS' if worst_rel < 1e-3 else 'FAIL'} "
      f"worst_rel={worst_rel:.3e} seconds={time.perf_counter()-t_start:.1f}")
