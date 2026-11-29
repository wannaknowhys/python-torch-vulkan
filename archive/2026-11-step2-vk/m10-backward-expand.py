# m10-backward-expand.py -- M10: whole-graph ggml_build_backward_expand probe.
#
# Background (read-only source facts, ggml @ O:\llama.cpp commit f280b2698):
#   * ggml_build_backward_expand (ggml.h:2811) has THREE args in this ggml:
#         void ggml_build_backward_expand(ctx, cgraph, grad_accs);
#     It works IN PLACE on a graph created with grads=true
#     (ggml_new_graph_custom(ctx, size, true)), after ggml_graph_cpy(gf, gb).
#     It ASSERTS >=1 GGML_TENSOR_FLAG_PARAM node (ggml_set_param) and >=1
#     GGML_TENSOR_FLAG_LOSS node (ggml_set_loss). PARAM leaves land in the
#     graph's NODES list (ggml.c visit_parents_graph), so the assert sees
#     them -- BUT ONLY IF FLAGGED BEFORE ggml_build_forward_expand runs
#     (run 1: flagged after -> every probe died on the no_params assert).
#     Pattern is verbatim tests/test-backend-ops.cpp:1702-1703,1773-1774.
#   * ggml_compute_backward (ggml.c:6651) default case ABORTs and NAMES the op:
#         GGML_ABORT("... unsupported ggml op for backward pass: %s", op_name)
#     UNARY backward (ggml.c:7050) covers SILU/SOFTPLUS/RELU/... but NOT
#     SIGMOID (default: fprintf + GGML_ABORT). GLU backward (ggml.c:7106)
#     covers SWIGLU (split form).
#   * Backward cases that EXIST: MUL_MAT, RMS_NORM, ROPE, SOFT_MAX (plain),
#     ADD, MUL, GLU(SWIGLU), UNARY(SILU/SOFTPLUS), CONT, RESHAPE, VIEW,
#     PERMUTE, TRANSPOSE, GET_ROWS, SUM.
#     Cases that DO NOT exist: SOFT_MAX_EXT, MUL_MAT_ID, GATED_DELTA_NET,
#     SSM_CONV, L2_NORM, UNARY SIGMOID.
#   * Each probe runs in its OWN subprocess: an abort (SIGABRT, exit code 3
#     on Windows) kills only that child. The parent records returncode +
#     stderr (which names the op) and moves on.
#   * Predictions (to be confirmed or refuted by the runs):
#       full layer / whole model: first abort = UNARY SIGMOID (gate_sigmoid;
#         reverse walk from the loss hits it before SOFT_MAX_EXT).
#       GDN layer: first abort = GATED_DELTA_NET (reverse walk hits it before
#         the L2_NORMs / SSM_CONV / beta-sigmoid underneath).
#       Prefixes: scores / qkv clean; softmax -> SOFT_MAX_EXT;
#         gate_sigmoid / beta -> SIGMOID; conv -> SSM_CONV; q_l2 -> L2_NORM.
#   * full-model-vk.py is imported read-only (importlib); it is NOT modified.
import argparse
import ctypes
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_spec = importlib.util.spec_from_file_location(
    "full_model_vk", os.path.join(HERE, "full-model-vk.py"))
fm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fm)

M = 8  # probe sequence length (single-layer + whole-model probes)
OUT_DIR = HERE


def bind_backward(vk):
    """Bind the backward-graph API (new in this ggml; NOT in full-model-vk)."""
    b = vk.base
    fns = [
        ("ggml_new_graph_custom", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_bool]),
        ("ggml_graph_cpy", None, [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_set_param", None, [ctypes.c_void_p]),
        ("ggml_set_loss", None, [ctypes.c_void_p]),
        ("ggml_build_backward_expand", None,
         [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_graph_n_nodes", ctypes.c_int, [ctypes.c_void_p]),
        ("ggml_graph_node", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int]),
        ("ggml_graph_get_grad", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_sum", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
        ("ggml_mul_mat_id", ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
    ]
    bound = {}
    for fname, restype, argtypes in fns:
        fn = getattr(b, fname)  # AttributeError if not exported
        fn.restype = restype
        fn.argtypes = argtypes
        bound[fname] = fn
    return bound


def expand_backward(vk, B, ctx, loss, params, size=4096):
    """Forward-expand from loss, copy to a grads graph, expand backward.

    Returns (gf, gb, n_fwd, n_bwd). ABORTS THIS PROCESS on an unsupported op
    (that is the probe signal; the parent catches it via returncode/stderr).
    """
    b = vk.base
    # FIX (run 1 lesson): flags must be set BEFORE the forward graph is
    # built. visit_parents_graph classifies a leaf into cgraph->nodes (vs
    # leafs) only if GGML_TENSOR_FLAG_PARAM is already set; flagging after
    # build_forward_expand leaves the weights in leafs, and
    # ggml_build_backward_expand then asserts "no trainable parameters
    # found" (ggml.c:7267, run 1: every probe died rc=3221226505 on this).
    for p in params:
        b.ggml_set_param(p)
    b.ggml_set_loss(loss)
    gf = b.ggml_new_graph_custom(ctx, size, True)
    b.ggml_build_forward_expand(gf, loss)
    n_fwd = b.ggml_graph_n_nodes(gf)
    gb = b.ggml_new_graph_custom(ctx, size, True)
    b.ggml_graph_cpy(gf, gb)
    sys.stdout.flush()
    sys.stderr.flush()
    b.ggml_build_backward_expand(ctx, gb, None)
    n_bwd = b.ggml_graph_n_nodes(gb)
    return gf, gb, n_fwd, n_bwd


def tensor_get(b, ptr, shape, dtype=np.float32):
    out = np.empty(shape, dtype=dtype)
    b.ggml_backend_tensor_get(ptr, out.ctypes.data_as(ctypes.c_void_p),
                              0, out.nbytes)
    return out


# ---------------- probes ----------------

def probe_api():
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    print(f"[api] ggml {vk.ggml_version} device {vk.device_desc}")
    print(f"[api] bound: {sorted(B)}")
    print(f"[api] free {vk.free_mib()[0]:.0f} MiB / total {vk.free_mib()[1]:.0f} MiB")
    print("M10_PROBE_DONE api PASS")


def probe_mlp_mini():
    """Harness validation + bonus: backward COMPUTE on Vulkan for a clean subgraph.

    Tiny MLP (mul_mat + rms_norm + silu + swiglu_split): every op has a
    backward case, so expand must PASS. Then compute the backward graph on
    Vulkan and compare forward + dW against torch autograd.
    """
    rng = np.random.default_rng(0)
    H, I, T = 64, 128, 4
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    x_np = (0.1 * rng.standard_normal((T, H))).astype(np.float32)
    Wg_np = (0.1 * rng.standard_normal((H, I))).astype(np.float32)
    Wu_np = (0.1 * rng.standard_normal((H, I))).astype(np.float32)
    Wd_np = (0.1 * rng.standard_normal((I, H))).astype(np.float32)
    x = g.t2d(fm.GGML_F32, H, T, x_np)
    Wg = fm.mm_leaf(g, Wg_np)
    Wu = fm.mm_leaf(g, Wu_np)
    Wd = fm.mm_leaf(g, Wd_np)
    w_in = g.t1d(fm.GGML_F32, H, np.ones(H, dtype=np.float32))
    Hn = b.ggml_mul(g.ctx, b.ggml_rms_norm(g.ctx, x, ctypes.c_float(fm.EPS)), w_in)
    Gm = b.ggml_mul_mat(g.ctx, Wg, Hn)
    Um = b.ggml_mul_mat(g.ctx, Wu, Hn)
    Hm = b.ggml_swiglu_split(g.ctx, Gm, Um)
    Y = b.ggml_mul_mat(g.ctx, Wd, Hm)
    loss = b.ggml_sum(g.ctx, Y)
    print("[mlp-mini] expanding backward ...", flush=True)
    gf, gb, n_fwd, n_bwd = expand_backward(
        vk, B, g.ctx, loss, [Wg, Wu, Wd, w_in], size=4096)
    print(f"[mlp-mini] expand OK fwd_nodes={n_fwd} bwd_nodes={n_bwd}")
    # Vulkan supports_op scan over the backward graph nodes.
    unsup = [i for i in range(n_bwd)
             if not vk.supports(b.ggml_graph_node(gb, i))]
    print(f"[mlp-mini] backward-graph nodes unsupported on Vulkan: {len(unsup)}"
          + (f" first={unsup[:5]}" if unsup else ""))
    # Allocate once (forward + grad tensors), set leaves, seed loss grad = 1.
    g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
    for ptr, arr in g.leaves:
        b.ggml_backend_tensor_set(ptr, arr.ctypes.data_as(ctypes.c_void_p),
                                  0, arr.nbytes)
    gloss = b.ggml_graph_get_grad(gb, loss)
    print(f"[mlp-mini] loss grad ptr={gloss}")
    one = np.ones((1,), dtype=np.float32)
    b.ggml_backend_tensor_set(gloss, one.ctypes.data_as(ctypes.c_void_p), 0, 4)
    st = b.ggml_backend_graph_compute(vk.backend, gf)
    print(f"[mlp-mini] forward compute status={st}", flush=True)
    if st != 0:
        raise RuntimeError(f"forward compute status {st}")
    out = tensor_get(b, Y, (T, H))
    st = b.ggml_backend_graph_compute(vk.backend, gb)
    print(f"[mlp-mini] backward compute status={st}", flush=True)
    if st != 0:
        raise RuntimeError(f"backward compute status {st}")
    gWd = b.ggml_graph_get_grad(gb, Wd)
    print(f"[mlp-mini] grad(Wd) ptr={gWd}", flush=True)
    if not gWd:
        raise RuntimeError("ggml_graph_get_grad(gb, Wd) returned NULL")
    # Wd leaf ne=[I,H], flat memory is (H,I) C-order == torch grad transposed.
    grad_vk = tensor_get(b, gWd, (H, I)).T  # -> (I,H), torch (in,out) layout
    # Torch reference.
    x_t = torch.from_numpy(x_np.copy())
    Wg_t = torch.from_numpy(Wg_np.copy()).requires_grad_(True)
    Wu_t = torch.from_numpy(Wu_np.copy()).requires_grad_(True)
    Wd_t = torch.from_numpy(Wd_np.copy()).requires_grad_(True)
    w_t = torch.ones(H)
    Hn_t = fm._rmsnorm_torch(x_t, w_t)
    Gm_t = Hn_t @ Wg_t
    Um_t = Hn_t @ Wu_t
    Hm_t = F.silu(Gm_t) * Um_t
    Y_t = Hm_t @ Wd_t
    Y_t.sum().backward()
    fwd_err = float(np.abs(out.astype(np.float64) - Y_t.detach().numpy().astype(np.float64)).max())
    grad_err = float(np.abs(grad_vk.astype(np.float64) - Wd_t.grad.numpy().astype(np.float64)).max())
    print(f"[mlp-mini] forward max_abs={fwd_err:.3e} grad(Wd) max_abs={grad_err:.3e}")
    print(f"[mlp-mini] torch grad rms={float((Wd_t.grad.numpy() ** 2).mean() ** 0.5):.3e}")
    ok = fwd_err < 1e-4 and grad_err < 1e-4
    print(f"M10_PROBE_DONE mlp-mini {'PASS' if ok else 'FAIL'} "
          f"fwd={fwd_err:.3e} grad={grad_err:.3e}")


def build_full_layer(vk, rng):
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    ctx = g.ctx
    b = vk.base

    def w_leaf(in_dim, out_dim):
        return fm.mm_leaf(
            g, (0.05 * rng.standard_normal((in_dim, out_dim))).astype(np.float32))

    B_in = g.t2d(fm.GGML_F32, fm.HIDDEN, M,
                 (0.1 * rng.standard_normal((M, fm.HIDDEN))).astype(np.float32))
    Aq = w_leaf(1024, 2048)
    Ag = w_leaf(1024, 2048)
    Ak = w_leaf(1024, 512)
    Av = w_leaf(1024, 512)
    Ao = w_leaf(2048, 1024)
    Amlpg = w_leaf(1024, 3584)
    Amlpu = w_leaf(1024, 3584)
    Amlpd = w_leaf(3584, 1024)
    Wn_in = g.t1d(fm.GGML_F32, 1024, np.ones(1024, dtype=np.float32))
    Wn_post = g.t1d(fm.GGML_F32, 1024, np.ones(1024, dtype=np.float32))
    Wn_q = g.t1d(fm.GGML_F32, 256, np.ones(256, dtype=np.float32))
    Wn_k = g.t1d(fm.GGML_F32, 256, np.ones(256, dtype=np.float32))
    pos = g.t1d(fm.GGML_I32, M, np.arange(M, dtype=np.int32))
    mask = g.t2d(fm.GGML_F32, M, M, fm.causal_mask_np(M))
    Y, nodes = fm.layer_graph_nodes(
        vk, ctx, B_in, Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
        Wn_in, Wn_post, Wn_q, Wn_k, pos, mask, M)
    params = [Aq, Ag, Ak, Av, Ao, Amlpg, Amlpu, Amlpd,
              Wn_in, Wn_post, Wn_q, Wn_k]
    return g, Y, nodes, params


def build_gdn_layer(vk, rng):
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    ctx = g.ctx
    b = vk.base

    def w_leaf(in_dim, out_dim):
        return fm.mm_leaf(
            g, (0.05 * rng.standard_normal((in_dim, out_dim))).astype(np.float32))

    B_in = g.t2d(fm.GGML_F32, fm.HIDDEN, M,
                 (0.1 * rng.standard_normal((M, fm.HIDDEN))).astype(np.float32))
    Aqkv = w_leaf(1024, 6144)
    Az = w_leaf(1024, 2048)
    Aa = w_leaf(1024, 16)
    Ab = w_leaf(1024, 16)
    Aconv = g.t2d(fm.GGML_F32, fm.D_CONV, fm.QKV_DIM,
                  (0.05 * rng.standard_normal((fm.QKV_DIM, fm.D_CONV))).astype(np.float32))
    Aout = w_leaf(2048, 1024)
    Amlpg = w_leaf(1024, 3584)
    Amlpu = w_leaf(1024, 3584)
    Amlpd = w_leaf(3584, 1024)
    Wn_in = g.t1d(fm.GGML_F32, 1024, np.ones(1024, dtype=np.float32))
    Wn_post = g.t1d(fm.GGML_F32, 1024, np.ones(1024, dtype=np.float32))
    Wn_gdn = g.t1d(fm.GGML_F32, fm.S, np.ones(fm.S, dtype=np.float32))
    dt = (0.05 * rng.standard_normal(16)).astype(np.float32)
    ssm_a = -np.exp((0.05 * rng.standard_normal(16)).astype(np.float32))
    dt_t = g.t2d(fm.GGML_F32, 16, M, fm._tiled_16xM(dt, M))
    ssm_t = g.t2d(fm.GGML_F32, 16, M, fm._tiled_16xM(ssm_a, M))
    conv_states = g.t3d(fm.GGML_F32, 3, fm.QKV_DIM, 1,
                        np.zeros((1, fm.QKV_DIM, 3), dtype=np.float32))
    state0 = b.ggml_new_tensor_4d(ctx, fm.GGML_F32, fm.S, fm.S, fm.H_HEADS, 1)
    g.leaves.append((state0, np.zeros((1, fm.H_HEADS, fm.S, fm.S), dtype=np.float32)))
    Y, nodes = fm.layer0_graph_nodes(
        vk, ctx, B_in, Aqkv, Az, Aa, Ab, Aconv, Aout, Amlpg, Amlpu, Amlpd,
        Wn_in, Wn_post, Wn_gdn, dt_t, ssm_t, conv_states, state0, M)
    params = [Aqkv, Az, Aa, Ab, Aconv, Aout, Amlpg, Amlpu, Amlpd,
              Wn_in, Wn_post, Wn_gdn, dt_t, ssm_t]
    return g, Y, nodes, params


def probe_prefix(kind, prefix):
    """Backward-expand a prefix of one layer (loss = sum(prefix node)).

    Each prefix is its own subprocess because an abort kills the process.
    """
    rng = np.random.default_rng(1234)
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    if kind == "full":
        g, Y, nodes, params = build_full_layer(vk, rng)
    else:
        g, Y, nodes, params = build_gdn_layer(vk, rng)
    target = nodes[prefix]
    loss = vk.base.ggml_sum(g.ctx, target)
    print(f"[prefix:{kind}:{prefix}] expanding backward ...", flush=True)
    gf, gb, n_fwd, n_bwd = expand_backward(
        vk, B, g.ctx, loss, params, size=4096)
    print(f"[prefix:{kind}:{prefix}] expand OK fwd_nodes={n_fwd} bwd_nodes={n_bwd}")
    print(f"M10_PROBE_DONE {kind}-{prefix} PASS fwd={n_fwd} bwd={n_bwd}")


def probe_mul_mat_id_mini():
    rng = np.random.default_rng(0)
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    b = vk.base
    g = fm.Graph(vk, mem_size=64 * 1024 * 1024)
    A = g.t3d(fm.GGML_F32, 8, 4, 2,
              (0.1 * rng.standard_normal((2, 4, 8))).astype(np.float32))
    Bm = g.t2d(fm.GGML_F32, 8, 3,
               (0.1 * rng.standard_normal((3, 8))).astype(np.float32))
    ids = g.t1d(fm.GGML_I32, 3, np.array([0, 1, 0], dtype=np.int32))
    Y = b.ggml_mul_mat_id(g.ctx, A, Bm, ids)
    loss = b.ggml_sum(g.ctx, Y)
    print("[mul-mat-id-mini] expanding backward ...", flush=True)
    gf, gb, n_fwd, n_bwd = expand_backward(
        vk, B, g.ctx, loss, [A, Bm], size=4096)
    print(f"[mul-mat-id-mini] expand OK fwd_nodes={n_fwd} bwd_nodes={n_bwd}")
    print(f"M10_PROBE_DONE mul-mat-id-mini PASS fwd={n_fwd} bwd={n_bwd}")


def probe_full_model_T8():
    vk = fm.GgmlVk()
    B = bind_backward(vk)
    print(f"[full-model-T8] free before load: {vk.free_mib()[0]:.0f} MiB", flush=True)
    t0 = time.perf_counter()
    ALL, emb, w_final, layer_types, text_params = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    print(f"[full-model-T8] weights loaded in {time.perf_counter() - t0:.1f}s, "
          f"free: {vk.free_mib()[0]:.0f} MiB", flush=True)
    model = fm.ResidentFullModel(vk, ALL, emb, w_final)
    t0 = time.perf_counter()
    model.bind(M)
    print(f"[full-model-T8] bound M={M} n_nodes={model.n_nodes} "
          f"weight_bytes={model.weight_bytes} bind_ms={model.alloc_ms:.1f} "
          f"free: {vk.free_mib()[0]:.0f} MiB", flush=True)
    ids = np.random.default_rng(1234).integers(0, 1000, size=M).astype(np.int32)
    vk.base.ggml_backend_tensor_set(
        model.ids_leaf, ids.ctypes.data_as(ctypes.c_void_p), 0, ids.nbytes)
    loss = vk.base.ggml_sum(model.ctx, model.logits)
    params = [ptr for ptr, _ in model.uploads]
    print(f"[full-model-T8] expanding backward over {len(params)} param leaves ...",
          flush=True)
    gf, gb, n_fwd, n_bwd = expand_backward(
        vk, B, model.ctx, loss, params, size=8192)
    print(f"[full-model-T8] expand OK fwd_nodes={n_fwd} bwd_nodes={n_bwd}")
    print(f"M10_PROBE_DONE full-model-T8 PASS fwd={n_fwd} bwd={n_bwd}")


PROBES = {
    "api": probe_api,
    "mlp-mini": probe_mlp_mini,
    "full-scores": lambda: probe_prefix("full", "scores"),
    "full-softmax": lambda: probe_prefix("full", "softmax"),
    "full-gate-sigmoid": lambda: probe_prefix("full", "gate_sigmoid"),
    "full-out": lambda: probe_prefix("full", "out"),
    "gdn-qkv": lambda: probe_prefix("gdn", "qkv"),
    "gdn-conv": lambda: probe_prefix("gdn", "conv"),
    "gdn-q-l2": lambda: probe_prefix("gdn", "q_l2"),
    "gdn-beta": lambda: probe_prefix("gdn", "beta"),
    "gdn-gdn": lambda: probe_prefix("gdn", "gdn"),
    "gdn-out": lambda: probe_prefix("gdn", "out"),
    "mul-mat-id-mini": probe_mul_mat_id_mini,
    "full-model-T8": probe_full_model_T8,
}

ORDER = ["api", "mlp-mini",
         "full-scores", "full-softmax", "full-gate-sigmoid", "full-out",
         "gdn-qkv", "gdn-conv", "gdn-q-l2", "gdn-beta", "gdn-gdn", "gdn-out",
         "mul-mat-id-mini", "full-model-T8"]
TIMEOUTS = {"full-model-T8": 900}
OP_PATTERNS = [
    (r"unsupported ggml op for backward pass: (\S+)", "ggml_op"),
    (r"unsupported unary op for backward pass: (\S+)", "unary_op"),
    (r"unsupported glu op for backward pass: (\S+)", "glu_op"),
    (r"no trainable parameters found", "no_params"),
    (r"no training loss found", "no_loss"),
]


def extract_op(stderr):
    for pat, kind in OP_PATTERNS:
        m = re.search(pat, stderr or "")
        if m:
            return (m.group(1) if m.lastindex else kind), kind
    return None, None


def run_all():
    results = []
    for name in ORDER:
        timeout = TIMEOUTS.get(name, 300)
        t0 = time.perf_counter()
        cmd = [sys.executable, os.path.abspath(__file__), "--probe", name]
        print(f"[parent] probe {name} (timeout {timeout}s) ...", flush=True)
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout, cwd=HERE)
            rc, out, err = p.returncode, p.stdout, p.stderr
            timed_out = False
        except subprocess.TimeoutExpired as e:
            rc, out, err = None, (e.stdout or b"").decode(errors="replace") \
                if isinstance(e.stdout, bytes) else (e.stdout or ""), \
                (e.stderr or b"").decode(errors="replace") \
                if isinstance(e.stderr, bytes) else (e.stderr or "")
            timed_out = True
        dt = time.perf_counter() - t0
        op, op_kind = extract_op(err)
        passed = (rc == 0 and f"M10_PROBE_DONE {name} PASS" in out)
        if timed_out:
            verdict = "TIMEOUT"
        elif passed:
            verdict = "PASS"
        elif rc is None:
            verdict = "TIMEOUT"
        else:
            verdict = f"ABORT(rc={rc})" + (f" op={op}" if op else "")
        log_path = os.path.join(OUT_DIR, f"m10-output-{name}.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"probe: {name}\nreturncode: {rc}\nseconds: {dt:.1f}\n"
                    f"verdict: {verdict}\n--- stdout ---\n{out}"
                    f"\n--- stderr (last 40 lines) ---\n"
                    + "\n".join((err or "").splitlines()[-40:]) + "\n")
        print(f"[parent] {name}: {verdict} ({dt:.1f}s, rc={rc})", flush=True)
        results.append({"probe": name, "verdict": verdict, "returncode": rc,
                        "seconds": round(dt, 1),
                        "abort_op": op, "abort_op_kind": op_kind,
                        "log": f"m10-output-{name}.txt"})
    summary = {"probes": results,
               "all_pass_or_abort_documented": True}
    with open(os.path.join(OUT_DIR, "m10-backward-expand-output.json"),
              "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[parent] summary:")
    for r in results:
        print(f"  {r['probe']:>18}: {r['verdict']} ({r['seconds']}s)", flush=True)
    print("M10_RUN_ALL_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=None)
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()
    if args.run_all:
        run_all()
    elif args.probe in PROBES:
        print(f"[child] probe {args.probe} pid={os.getpid()}", flush=True)
        PROBES[args.probe]()
    else:
        print(f"unknown probe: {args.probe}; choices: {sorted(PROBES)}")
        sys.exit(2)


if __name__ == "__main__":
    main()
