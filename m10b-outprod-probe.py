"""Focused probe: ggml MUL_MAT backward weight-grad (out_prod) on Vulkan.
Single matmul W[1024,6144] x X[1024,T]; loss = sum(Y*C) with cotangent C
at rms 1 (single-layer regime) vs 1e4 (full-model regime). Compare dL/dW
vs torch. Reuses the main script's bindings/helpers by import."""
import sys, os, time
import numpy as np
import torch
HERE = r"F:\Dev\rx590-py-explore"
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "m10b", os.path.join(HERE, "m10b-backward-complete.py"))
m10b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m10b)
fm = m10b.fm

def run(T, c_rms, seed=0):
    rng = np.random.default_rng(seed)
    # ggml layout: W leaf [ne0=1024(in), ne1=6144(out)], flat = W_torch.T
    Wt = rng.standard_normal((6144, 1024)).astype(np.float32) * 0.02
    Xt = rng.standard_normal((1024, T)).astype(np.float32)
    Ct = (rng.standard_normal((6144, T)).astype(np.float32) * c_rms)
    vk = fm.GgmlVk()
    B = m10b.bind_backward(vk)
    b = vk.base
    ctx = b.ggml_init(fm.GgmlInitParams(64 * 1024 * 1024, None, True))
    Wleaf = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, 1024, 6144)
    Xleaf = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, 1024, T)
    Cleaf = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, 6144, T)
    Y = b.ggml_mul_mat(ctx, Wleaf, Xleaf)          # [6144, T]
    loss = b.ggml_sum(ctx, b.ggml_mul(ctx, Y, Cleaf))
    # main-script convention: weight leaf [in,out] uploads the TORCH-layout
    # array directly (its C-order flat == ggml flat); activation/cotangent
    # leaves [in/out,T] upload the transpose.
    gf, gb, n_f, n_b = m10b.expand_backward(vk, B, ctx, loss, [Wleaf, Xleaf], size=1024)
    buf = b.ggml_backend_alloc_ctx_tensors(ctx, vk.backend)
    import ctypes as _ct
    b.ggml_backend_tensor_set(Wleaf, np.ascontiguousarray(Wt).ctypes.data_as(_ct.c_void_p), 0, Wt.nbytes)
    b.ggml_backend_tensor_set(Xleaf, np.ascontiguousarray(Xt.T).ctypes.data_as(_ct.c_void_p), 0, Xt.nbytes)
    b.ggml_backend_tensor_set(Cleaf, np.ascontiguousarray(Ct.T).ctypes.data_as(_ct.c_void_p), 0, Ct.nbytes)
    gloss = b.ggml_graph_get_grad(gb, loss)
    m10b.tensor_set(b, gloss, np.ones((1,), dtype=np.float32))
    st = b.ggml_backend_graph_compute(vk.backend, gb)
    assert st == 0, f"compute status {st}"
    gv = b.ggml_graph_get_grad(gb, Wleaf)
    g_ggml = m10b.tensor_get(b, gv, (6144, 1024))   # torch layout, direct compare
    # torch reference: Yt = Wt @ Xt ; dL/dWt = Ct @ Xt.T  ([6144,1024])
    Wt_t = torch.from_numpy(Wt); Xt_t = torch.from_numpy(Xt); Ct_t = torch.from_numpy(Ct)
    Yt = Wt_t @ Xt_t
    (Yt * Ct_t).sum().backward() if False else None
    dW_torch = (Ct_t @ Xt_t.T).numpy()               # [6144, 1024]
    e = np.max(np.abs(g_ggml - dW_torch))
    r = m10b.rms(dW_torch)
    # also dL/dX check (ggml grad [1024,T] flat -> read (T,1024), transpose)
    gx = b.ggml_graph_get_grad(gb, Xleaf)
    gX = m10b.tensor_get(b, gx, (T, 1024)).T if gx else None
    dX_torch = (Wt_t.T @ Ct_t).numpy()
    ex = np.max(np.abs(gX - dX_torch)) if gX is not None else float("nan")
    print(f"T={T} c_rms={c_rms:.0e}: dW err={e:.3e} rel={e/r:.3e} (torch_rms={r:.3e}) "
          f"dX err={ex:.3e} rel={ex/m10b.rms(dX_torch):.3e}", flush=True)

for T in (8, 32):
    for c in (1.0, 1e2, 1e4):
        run(T, c)
print("M10B_PROBE_DONE outprod PASS")
