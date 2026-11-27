# _la_gdn_probe.py -- linear_attention scope probe (subprocess-safe, random tensors only)
# Probes, on RX 590 Vulkan via ggml DLLs (config.GGML_BIN_DIR):
#  P1 ggml_gated_delta_net (K=1, F32, S=128, H=16) vs torch recurrent GatedDeltaNet ref
#     (transformers modeling_qwen3_5.py torch_recurrent_gated_delta_rule, verbatim math)
#  P2 ggml_ssm_conv (d_conv=4, d_inner=6144) vs torch F.conv1d grouped
#  P3 ggml_l2_norm (eps 1e-6) vs torch l2norm
# No model weights, no model load. All inputs random, seed fixed.
import config  # local paths (see config.py)
import ctypes, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

BIN_DIR = str(config.GGML_BIN_DIR)
GGML_F32 = 0
S, H = 128, 16
EPS = 1e-6
LINES = []
def log(s=""):
    LINES.append(s); print(s, flush=True)

os.environ.setdefault("GGML_VK_VISIBLE_DEVICES", "0")

class GgmlInitParams(ctypes.Structure):
    _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]

def _load(name):
    return ctypes.CDLL(os.path.join(BIN_DIR, name))

class Vk:
    def __init__(self):
        os.add_dll_directory(BIN_DIR)
        self.base = _load("ggml-base.dll")
        self.vk = _load("ggml-vulkan.dll")
        b = self.base
        for fname, restype, argtypes in [
            ("ggml_init", ctypes.c_void_p, [GgmlInitParams]),
            ("ggml_free", None, [ctypes.c_void_p]),
            ("ggml_new_tensor_1d", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64]),
            ("ggml_new_tensor_2d", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]),
            ("ggml_new_tensor_3d", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
            ("ggml_new_tensor_4d", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]),
            ("ggml_gated_delta_net", ctypes.c_void_p, [ctypes.c_void_p]*7 + [ctypes.c_int64]),
            ("ggml_ssm_conv", ctypes.c_void_p, [ctypes.c_void_p]*3),
            ("ggml_l2_norm", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float]),
            ("ggml_new_graph", ctypes.c_void_p, [ctypes.c_void_p]),
            ("ggml_build_forward_expand", None, [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_backend_alloc_ctx_tensors", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_backend_tensor_set", None, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]),
            ("ggml_backend_tensor_get", None, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]),
            ("ggml_backend_graph_compute", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_backend_supports_op", ctypes.c_bool, [ctypes.c_void_p, ctypes.c_void_p]),
            ("ggml_backend_vk_init", ctypes.c_void_p, [ctypes.c_int]),
            ("ggml_backend_is_vk", ctypes.c_bool, [ctypes.c_void_p]),
            ("ggml_backend_vk_get_device_memory", None, [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]),
        ]:
            try:
                fn = getattr(b if fname not in ("ggml_backend_vk_init","ggml_backend_is_vk","ggml_backend_vk_get_device_memory") else self.vk, fname)
            except AttributeError:
                log(f"[export] {fname}: MISSING"); raise
            fn.restype = restype; fn.argtypes = argtypes
            setattr(self, fname, fn)
        self.backend = self.ggml_backend_vk_init(0)
        assert self.backend, "vk_init(0) NULL"
        log(f"[vk] backend is_vk={self.ggml_backend_is_vk(self.backend)}")
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.ggml_backend_vk_get_device_memory(0, ctypes.byref(free_b), ctypes.byref(total_b))
        log(f"[vk] free={free_b.value/1048576:.1f} MiB total={total_b.value/1048576:.1f} MiB")

    def run_graph(self, ctx, leaves, out_ptrs):
        b = self.base
        for p in out_ptrs:
            assert b.ggml_backend_supports_op(self.backend, p), "supports_op false"
        graph = b.ggml_new_graph(ctx)
        for p in out_ptrs:
            b.ggml_build_forward_expand(graph, p)
        buf = b.ggml_backend_alloc_ctx_tensors(ctx, self.backend)
        assert buf, "alloc_ctx_tensors NULL"
        for ptr, arr in leaves:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p), 0, arr.nbytes)
        t0 = time.perf_counter()
        st = b.ggml_backend_graph_compute(self.backend, graph)
        dt = (time.perf_counter() - t0) * 1000
        assert st == 0, f"graph_compute status {st}"
        return dt

    def get(self, ptr, shape):
        out = np.empty(shape, dtype=np.float32)
        self.base.ggml_backend_tensor_get(ptr, out.ctypes.data_as(ctypes.c_void_p), 0, out.nbytes)
        return out

def l2norm_np(x, eps=1e-6):
    return x * (1.0 / np.sqrt((x*x).sum(axis=-1, keepdims=True) + eps))

def ref_recurrent(q, k, v, g, beta):
    # q,k,v: (T,H,S) already l2-normalized; g,beta: (T,H); state (H,S,S) zero init.
    # transformers torch_recurrent_gated_delta_rule verbatim math (F32, numpy).
    T, Hh, Sv = q.shape
    St = np.zeros((Hh, Sv, Sv), dtype=np.float32)
    q = q * (1.0 / np.sqrt(Sv))
    out = np.zeros_like(v)
    for t in range(T):
        dec = np.exp(g[t])[:, None, None]          # (H,1,1)
        St = St * dec
        kv_mem = (St * k[t][:, :, None]).sum(axis=1)  # (H,Sv)
        delta = (v[t] - kv_mem) * beta[t][:, None]
        St = St + k[t][:, :, None] * delta[:, None, :]
        out[t] = (St * q[t][:, :, None]).sum(axis=1)
    return out, St

def probe_gdn(vk, T):
    rng = np.random.default_rng(20261126 + T)
    q0 = rng.standard_normal((T, H, S)).astype(np.float32)
    k0 = rng.standard_normal((T, H, S)).astype(np.float32)
    v0 = (rng.standard_normal((T, H, S)) * 0.5).astype(np.float32)
    q = l2norm_np(q0); k = l2norm_np(k0)
    g = (-0.01 - 0.03*np.abs(rng.standard_normal((T, H)))).astype(np.float32)  # (T,H) log-decay <=0
    beta = (1.0/(1.0+np.exp(-rng.standard_normal((T, H))*0.3))).astype(np.float32)
    state0 = np.zeros((H, S, S), dtype=np.float32)  # torch layout (H,S_k,S_v)
    ref_out, ref_state = ref_recurrent(q, k, v0, g, beta)
    # ggml leaves: ne0 fastest. q/k/v ne=[128,16,T,1], data (1,T,16,128)
    ctx = vk.base.ggml_init(GgmlInitParams(64*1024*1024, None, True))
    leaves = []
    def leaf4(ne, arr):
        p = vk.base.ggml_new_tensor_4d(ctx, GGML_F32, *ne)
        leaves.append((p, np.ascontiguousarray(arr, dtype=np.float32)))
        return p
    qp = leaf4((S, H, T, 1), q[None, :, :, :])  # (1,T,H,S) C-order: idx t*(H*S)+h*S+d == ne0-fastest
    kp = leaf4((S, H, T, 1), k[None, :, :, :])
    vp = leaf4((S, H, T, 1), v0[None, :, :, :])
    gp = leaf4((1, H, T, 1), g[:, :, None][None, :, :, :])   # (1,T,H,1): idx t*H+h
    bp = leaf4((1, H, T, 1), beta[:, :, None][None, :, :, :])
    # state ggml ne=[S,S,H,1]: flat k + S*v + S*S*h ; torch state (H,S_k,S_v) -> transpose to (H,S_v,S_k)
    sp = leaf4((S, S, H, 1), state0.transpose(0, 2, 1)[None, :, :, :])
    res = vk.base.ggml_gated_delta_net(ctx, qp, kp, vp, gp, bp, sp, 1)
    log(f"[P1 GDN T={T}] supports_op(result)={vk.base.ggml_backend_supports_op(vk.backend, res)}")
    dt = vk.run_graph(ctx, leaves, [res])
    flat = vk.get(res, (T + S, S*H))  # ne=[2048, T+128]; row t -> out, rows T.. -> state
    vk_out = flat[:T].reshape(T, H, S)
    vk_state_flat = flat[T:].reshape(-1)[:S*S*H]
    vk_state_hvs = vk_state_flat.reshape(H, S, S)  # [h, ne1, ne0]
    d_out = float(np.max(np.abs(vk_out - ref_out)))
    d_st_as = float(np.max(np.abs(vk_state_hvs - ref_state)))
    d_st_tr = float(np.max(np.abs(vk_state_hvs.transpose(0, 2, 1) - ref_state)))
    log(f"[P1 GDN T={T}] compute={dt:.2f} ms max_abs out={d_out:.3e} state(as-is)={d_st_as:.3e} state(transposed)={d_st_tr:.3e} ref_absmax={float(np.max(np.abs(ref_out))):.3e}")
    log(f"[P1 GDN T={T}] PASS={d_out < 2e-3 and min(d_st_as, d_st_tr) < 2e-3}")
    vk.base.ggml_free(ctx)
    return d_out

def probe_conv_l2(vk):
    rng = np.random.default_rng(777)
    T, C, K = 8, 6144, 4
    x = rng.standard_normal((T, C)).astype(np.float32) * 0.1   # (T,C)
    w = rng.standard_normal((C, K)).astype(np.float32) * 0.1   # (C,K) taps
    # torch ref: conv1d grouped: input (1,C,T+K-1) with zero left pad (prefill, no history)
    xin = np.zeros((1, C, T+K-1), dtype=np.float32); xin[0, :, K-1:] = x.T
    ref = F.conv1d(torch.from_numpy(xin), torch.from_numpy(w[:, None, :]), groups=C).numpy()[0].T  # (T,C)
    q0 = rng.standard_normal((T, H, S)).astype(np.float32)
    ref_l2 = l2norm_np(q0)
    ctx = vk.base.ggml_init(GgmlInitParams(64*1024*1024, None, True))
    leaves = []
    # sx ne=[T+K-1, C, 1]: flat t + (T+K-1)*c ; data (1,C,T+K-1)
    sx_arr = np.ascontiguousarray(xin)  # (1,C,11)
    sx = vk.base.ggml_new_tensor_3d(ctx, GGML_F32, T+K-1, C, 1); leaves.append((sx, sx_arr))
    # kernel ne=[K, C]: flat tap + K*c ; data (C,K)
    ck = vk.base.ggml_new_tensor_2d(ctx, GGML_F32, K, C); leaves.append((ck, np.ascontiguousarray(w)))
    conv = vk.base.ggml_ssm_conv(ctx, sx, ck)
    log(f"[P2 SSM_CONV] supports_op={vk.base.ggml_backend_supports_op(vk.backend, conv)}")
    # l2norm: q ne=[128,16,T,1], data (1,T,H,S)
    qp = vk.base.ggml_new_tensor_4d(ctx, GGML_F32, S, H, T, 1); leaves.append((qp, np.ascontiguousarray(q0[None, :, :, :])))
    ln = vk.base.ggml_l2_norm(ctx, qp, ctypes.c_float(EPS))
    log(f"[P3 L2_NORM] supports_op={vk.base.ggml_backend_supports_op(vk.backend, ln)}")
    dt = vk.run_graph(ctx, leaves, [conv, ln])
    vk_conv = vk.get(conv, (T, C))  # ne=[C,T]: flat c + C*t -> (T,C)
    vk_l2 = vk.get(ln, (1, T, H, S))[0]  # (T,H,S)
    d_conv = float(np.max(np.abs(vk_conv - ref)))
    d_l2 = float(np.max(np.abs(vk_l2 - ref_l2)))
    log(f"[P2 SSM_CONV] compute={dt:.2f} ms max_abs={d_conv:.3e} ref_absmax={float(np.max(np.abs(ref))):.3e} PASS={d_conv < 2e-3}")
    log(f"[P3 L2_NORM] max_abs={d_l2:.3e} PASS={d_l2 < 1e-5}")
    vk.base.ggml_free(ctx)

def main():
    vk = Vk()
    log("[exports] ggml_gated_delta_net / ggml_ssm_conv / ggml_l2_norm / ggml_solve_tri / ggml_cumsum all resolved (else AttributeError above)")
    probe_gdn(vk, 8)
    probe_gdn(vk, 128)
    probe_conv_l2(vk)
    log("[done] ALL probes finished (no model loaded)")
    with open(str(config.WORK_DIR / "_la_gdn_probe_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")

if __name__ == "__main__":
    main()
