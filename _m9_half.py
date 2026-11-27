# _m9_half.py -- localize the seq-128 slowdown: resident attention-half vs MLP-half.
# AttnHalf: full node set built, graph expanded from R1 only (MLP nodes are not
# ancestors of R1, so they are not computed). MlpHalf: minimal fresh graph
# (rms_norm -> gate/up -> swiglu -> down) with a random R1-like input.
# Run: python -u _m9_half.py
import config  # local paths (see config.py)
import importlib.util
import statistics
import time

import numpy as np
import torch

spec = importlib.util.spec_from_file_location(
    "lf", str(config.WORK_DIR / "layer-forward-vk.py"))
lf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lf)

vk = lf.GgmlVk()
W, cfg = lf.load_layer_weights()
rng = np.random.default_rng(777)


def timed(fn, n_warm=3, n_timed=10):
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), ts


class ResidentHalf:
    """Resident graph expanded from a chosen final node (attn half: R1)."""

    def __init__(self, vk, W, M):
        self.vk = vk
        self.b = vk.base
        self.M = M
        self.ctx = self.b.ggml_init(lf.GgmlInitParams(16 * 1024 * 1024, None, True))
        self.Aq = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, 2048)
        self.Ag = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, 2048)
        self.Ak = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, 512)
        self.Av = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, 512)
        self.Ao = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 2048, 1024)
        self.Amlpg = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, 3584)
        self.Amlpu = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, 3584)
        self.Amlpd = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 3584, 1024)
        self.Wn_in = self.b.ggml_new_tensor_1d(self.ctx, lf.GGML_F32, 1024)
        self.Wn_post = self.b.ggml_new_tensor_1d(self.ctx, lf.GGML_F32, 1024)
        self.Wn_q = self.b.ggml_new_tensor_1d(self.ctx, lf.GGML_F32, 256)
        self.Wn_k = self.b.ggml_new_tensor_1d(self.ctx, lf.GGML_F32, 256)
        self._data = [
            (self.Aq, np.ascontiguousarray(W["Wq_Q"].T.astype(np.float32))),
            (self.Ag, np.ascontiguousarray(W["Wq_G"].T.astype(np.float32))),
            (self.Ak, np.ascontiguousarray(W["Wk"].T.astype(np.float32))),
            (self.Av, np.ascontiguousarray(W["Wv"].T.astype(np.float32))),
            (self.Ao, np.ascontiguousarray(W["Wo"].T.astype(np.float32))),
            (self.Amlpg, np.ascontiguousarray(W["Wg"].T.astype(np.float32))),
            (self.Amlpu, np.ascontiguousarray(W["Wu"].T.astype(np.float32))),
            (self.Amlpd, np.ascontiguousarray(W["Wd"].T.astype(np.float32))),
            (self.Wn_in, np.ascontiguousarray(W["w_in"].astype(np.float32))),
            (self.Wn_post, np.ascontiguousarray(W["w_post"].astype(np.float32))),
            (self.Wn_q, np.ascontiguousarray(W["w_qn"].astype(np.float32))),
            (self.Wn_k, np.ascontiguousarray(W["w_kn"].astype(np.float32))),
        ]
        self.B = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, M)
        self.pos = self.b.ggml_new_tensor_1d(self.ctx, lf.GGML_I32, M)
        self.mask = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, M, M)
        Y, nodes = lf.layer_graph_nodes(vk, self.ctx, self.B, self.Aq,
                                        self.Ag, self.Ak, self.Av, self.Ao,
                                        self.Amlpg, self.Amlpu, self.Amlpd,
                                        self.Wn_in, self.Wn_post, self.Wn_q,
                                        self.Wn_k, self.pos, self.mask, M)
        self.nodes = nodes
        self.Y = nodes["resid1"]  # attention half only
        graph = self.b.ggml_new_graph(self.ctx)
        self.b.ggml_build_forward_expand(graph, self.Y)
        self.buf = self.b.ggml_backend_alloc_ctx_tensors(self.ctx, vk.backend)
        for ptr, arr in self._data:
            self.b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(
                __import__("ctypes").c_void_p), 0, arr.nbytes)
        import ctypes as _ct
        self.b.ggml_backend_tensor_set(
            self.pos, np.arange(M, dtype=np.int32).ctypes.data_as(_ct.c_void_p),
            0, M * 4)
        self.b.ggml_backend_tensor_set(
            self.mask, np.ascontiguousarray(lf.causal_mask_np(M)).ctypes.data_as(
                _ct.c_void_p), 0, M * M * 4)
        self.graph = graph

    def run(self, X):
        import ctypes as _ct
        x = np.ascontiguousarray(X, dtype=np.float32)
        self.b.ggml_backend_tensor_set(self.B, x.ctypes.data_as(_ct.c_void_p),
                                       0, x.nbytes)
        st = self.b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        assert st == 0
        out = np.empty((self.M, 1024), dtype=np.float32)
        self.b.ggml_backend_tensor_get(self.Y, out.ctypes.data_as(_ct.c_void_p),
                                       0, out.nbytes)
        return out

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
        if self.ctx:
            self.b.ggml_free(self.ctx)


class ResidentMlpHalf:
    """Minimal resident graph: rms_norm -> gate/up -> swiglu -> down."""

    def __init__(self, vk, W, M):
        self.vk = vk
        self.b = vk.base
        self.M = M
        self.ctx = self.b.ggml_init(lf.GgmlInitParams(16 * 1024 * 1024, None, True))
        self.Ag = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, 3584)
        self.Au = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, 3584)
        self.Ad = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 3584, 1024)
        self.Wn = self.b.ggml_new_tensor_1d(self.ctx, lf.GGML_F32, 1024)
        self._data = [
            (self.Ag, np.ascontiguousarray(W["Wg"].T.astype(np.float32))),
            (self.Au, np.ascontiguousarray(W["Wu"].T.astype(np.float32))),
            (self.Ad, np.ascontiguousarray(W["Wd"].T.astype(np.float32))),
            (self.Wn, np.ascontiguousarray(W["w_post"].astype(np.float32))),
        ]
        self.B = self.b.ggml_new_tensor_2d(self.ctx, lf.GGML_F32, 1024, M)
        b = self.b
        H2 = b.ggml_mul(self.ctx, b.ggml_rms_norm(self.ctx, self.B,
                                            __import__("ctypes").c_float(lf.EPS)),
                        self.Wn)
        Gm = b.ggml_mul_mat(self.ctx, self.Ag, H2)
        Um = b.ggml_mul_mat(self.ctx, self.Au, H2)
        Hm = b.ggml_swiglu_split(self.ctx, Gm, Um)
        self.Y = b.ggml_mul_mat(self.ctx, self.Ad, Hm)
        graph = b.ggml_new_graph(self.ctx)
        b.ggml_build_forward_expand(graph, self.Y)
        self.buf = b.ggml_backend_alloc_ctx_tensors(self.ctx, vk.backend)
        import ctypes as _ct
        for ptr, arr in self._data:
            b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(_ct.c_void_p),
                                      0, arr.nbytes)
        self.graph = graph

    def run(self, X):
        import ctypes as _ct
        x = np.ascontiguousarray(X, dtype=np.float32)
        self.b.ggml_backend_tensor_set(self.B, x.ctypes.data_as(_ct.c_void_p),
                                       0, x.nbytes)
        st = self.b.ggml_backend_graph_compute(self.vk.backend, self.graph)
        assert st == 0
        out = np.empty((self.M, 1024), dtype=np.float32)
        self.b.ggml_backend_tensor_get(self.Y, out.ctypes.data_as(_ct.c_void_p),
                                       0, out.nbytes)
        return out

    def close(self):
        if self.buf and self.vk._buffer_free is not None:
            self.vk._buffer_free(self.buf)
        if self.ctx:
            self.b.ggml_free(self.ctx)


for M in (32, 128):
    X = rng.standard_normal((M, 1024)).astype(np.float32) * 0.1
    ah = ResidentHalf(vk, W, M)
    med, _ = timed(lambda: ah.run(rng.standard_normal((M, 1024)).astype(np.float32) * 0.1))
    print(f"[half-attn-{M}] resident_median_ms={med:.2f} (warmup=3 timed=10)", flush=True)
    ah.close()
    mh = ResidentMlpHalf(vk, W, M)
    med, _ = timed(lambda: mh.run(rng.standard_normal((M, 1024)).astype(np.float32) * 0.1))
    print(f"[half-mlp-{M}] resident_median_ms={med:.2f} (warmup=3 timed=10)", flush=True)
    mh.close()
print("HALF_DONE", flush=True)
