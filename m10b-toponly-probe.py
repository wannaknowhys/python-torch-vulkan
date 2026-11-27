"""Minimal repro: ONE full layer (L23, true weights) + final norm + lm_head,
random H input, loss = sum(logits). Same loss structure as the full model,
but a tiny graph. If L23 weight grads are correct here (rel ~1e-5), the
~1e-2 error in the full model comes from the 24-layer graph context
(buffer reuse / scheduling); if they are ~1e-2 here, the loss structure
(lm_head / final norm path) is the cause."""
import sys, os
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
import ctypes

T = 8
rng = np.random.default_rng(7)
ALL, emb, w_final, layer_types, _ = fm.load_all_weights()
fm.LAYER_TYPES = layer_types
W = ALL[23]
# torch side: weights in torch layout (out,in) via fm.torch_weights_full
Wt = fm.torch_weights_full(W)
Ht = torch.from_numpy(rng.standard_normal((T, fm.HIDDEN)).astype(np.float32))
for k in Wt: Wt[k] = Wt[k].clone().requires_grad_(True)
emb_t = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32))
w_final_t = torch.from_numpy(np.ascontiguousarray(w_final, dtype=np.float32)).clone().requires_grad_(True)
Ht_req = Ht.clone().requires_grad_(True)
Hout_t, _ = m10b.ref_layer_dbg(Ht_req, Wt)
Hf_t = fm._rmsnorm_torch(Hout_t, w_final_t)
logits_t = Hf_t @ emb_t.T
logits_t.sum().backward()
print("torch done", flush=True)

vk = fm.GgmlVk()
B = m10b.bind_backward(vk)
b = vk.base
ctx = b.ggml_init(fm.GgmlInitParams(64 * 1024 * 1024, None, True))
leaves, params, param_meta = [], [], []
bag = m10b.Bag(leaves)
def leaf2d(ne0, ne1, arr, name):
    p = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, ne0, ne1)
    leaves.append((p, np.ascontiguousarray(arr.T.astype(np.float32))))
    params.append(p); param_meta.append((name, p, arr.T.shape))
    return p
def leaf1d(n, arr, name):
    p = b.ggml_new_tensor_1d(ctx, fm.GGML_F32, n)
    leaves.append((p, np.ascontiguousarray(arr.astype(np.float32))))
    params.append(p); param_meta.append((name, p, tuple(arr.shape)))
    return p
# ALL stores weights in ggml layout [in,out]; leaf2d uploads arr.T (torch layout).
emb_leaf = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, fm.HIDDEN, fm.VOCAB)
leaves.append((emb_leaf, np.ascontiguousarray(emb, dtype=np.float32)))
wf_leaf = leaf1d(fm.HIDDEN, w_final, "final_norm")
L = {
    "Aq": leaf2d(fm.HIDDEN, fm.HEADS * fm.HEAD_DIM, W["Wq_Q"], "Wq_Q"),
    "Ag": leaf2d(fm.HIDDEN, fm.HEADS * fm.HEAD_DIM, W["Wq_G"], "Wq_G"),
    "Ak": leaf2d(fm.HIDDEN, fm.KV_HEADS * fm.HEAD_DIM, W["Wk"], "Wk"),
    "Av": leaf2d(fm.HIDDEN, fm.KV_HEADS * fm.HEAD_DIM, W["Wv"], "Wv"),
    "Ao": leaf2d(fm.HEADS * fm.HEAD_DIM, fm.HIDDEN, W["Wo"], "Wo"),
    "Amlpg": leaf2d(fm.HIDDEN, 3584, W["Wg"], "Wg"),
    "Amlpu": leaf2d(fm.HIDDEN, 3584, W["Wu"], "Wu"),
    "Amlpd": leaf2d(3584, fm.HIDDEN, W["Wd"], "Wd"),
    "Wn_in": leaf1d(fm.HIDDEN, W["w_in"], "w_in"),
    "Wn_post": leaf1d(fm.HIDDEN, W["w_post"], "w_post"),
    "Wn_q": leaf1d(fm.HEAD_DIM, W["w_qn"], "w_qn"),
    "Wn_k": leaf1d(fm.HEAD_DIM, W["w_kn"], "w_kn"),
}
H_leaf = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, fm.HIDDEN, T)
# H_torch is (T, HIDDEN); its C-order flat (t*1024+in) == ggml [1024,T]
# flat (in+1024*t), so upload it directly (no transpose).
leaves.append((H_leaf, np.ascontiguousarray(Ht.numpy().astype(np.float32))))
params.append(H_leaf); param_meta.append(("H_in", H_leaf, (T, fm.HIDDEN)))
pos = b.ggml_new_tensor_1d(ctx, fm.GGML_I32, T)
leaves.append((pos, np.arange(T, dtype=np.int32)))
mask = b.ggml_new_tensor_2d(ctx, fm.GGML_F32, T, T)
leaves.append((mask, fm.causal_mask_np(T)))
H, nd = m10b.layer_full_bwd(vk, ctx, bag, H_leaf, L["Aq"], L["Ag"], L["Ak"],
    L["Av"], L["Ao"], L["Amlpg"], L["Amlpu"], L["Amlpd"], L["Wn_in"],
    L["Wn_post"], L["Wn_q"], L["Wn_k"], pos, mask, T)
Hf = b.ggml_mul(ctx, b.ggml_rms_norm(ctx, H, ctypes.c_float(fm.EPS)), wf_leaf)
logits = b.ggml_mul_mat(ctx, emb_leaf, Hf)
loss = b.ggml_sum(ctx, logits)
gf, gb, n_f, n_b = m10b.expand_backward(vk, B, ctx, loss, params, size=4096)
print(f"fwd_nodes={n_f} bwd_nodes={n_b}", flush=True)
buf = b.ggml_backend_alloc_ctx_tensors(ctx, vk.backend)
for ptr, arr in leaves:
    b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
gloss = b.ggml_graph_get_grad(gb, loss)
m10b.tensor_set(b, gloss, np.ones((1,), dtype=np.float32))
st = b.ggml_backend_graph_compute(vk.backend, gb)
print(f"compute status={st}", flush=True)
assert st == 0
# forward check
H_vk = m10b.tensor_get(b, H, (T, fm.HIDDEN))
print(f"fwd H err={m10b.maxabs(H_vk, Hout_t.detach().numpy()):.3e}", flush=True)
for name, ptr, tshape in param_meta:
    gv = b.ggml_graph_get_grad(gb, ptr)
    if not gv:
        print(f"{name}: no grad"); continue
    g = m10b.tensor_get(b, gv, tshape)
    if name == "H_in":
        tref = Ht_req.grad.numpy()
    elif name == "final_norm":
        tref = w_final_t.grad.numpy()
    elif name in ("Wq_Q", "Wq_G"):
        # torch Wq is the combined [Q|G] per head; split like _torch_grad_dict.
        wq = Wt["Wq"].grad.numpy()
        if name == "Wq_Q":
            tref = np.concatenate(
                [wq[hh * 512:hh * 512 + 256] for hh in range(fm.HEADS)],
                axis=0).copy()
        else:
            tref = np.concatenate(
                [wq[hh * 512 + 256:hh * 512 + 512] for hh in range(fm.HEADS)],
                axis=0).copy()
    else:
        tref = Wt[name].grad.numpy()
    e = m10b.maxabs(g, tref)
    print(f"{name:>10}: err={e:.3e} torch_rms={m10b.rms(tref):.3e} rel={e/m10b.rms(tref):.3e}", flush=True)
print("M10B_PROBE_DONE toponly PASS")
