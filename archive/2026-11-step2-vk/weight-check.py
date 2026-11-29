# weight-check.py -- (c) phase 0: BF16->F32 load audit.
# Question: could the T=336 error come from the weight load itself, before
# any operator runs? Checks, in order:
#  1. safetensors dtypes per key (expect: BF16 everywhere except A_log and
#     linear_attn.norm.weight which are FP32; NO FP16 anywhere).
#  2. Conversion exactness, verified INDEPENDENTLY of torch/safetensors
#     decoding: parse the safetensors header + raw LE bytes by hand,
#     BF16 bits (uint16) -> F32 by (u32 << 16) bit pattern, compare against
#     what fm.load_all_weights() produced (max_abs, expect exact 0.0).
#     BF16->F32 must be an exact extension (8 exp bits shared, 7 mantissa
#     bits zero-extended); any nonzero diff = a real load bug (wrong dtype
#     branch, endianness, truncation).
#  3. Torch side vs Vulkan side are the SAME converted arrays: torch
#     weights (torch_weights_full/gdn, from the same ALL dict) vs the
#     numpy ALL arrays, and VK leaves fetched BACK from the device
#     (tensor_get after alloc+set, no compute) vs the same ALL arrays.
#     Big weights checked whole: embed (248320x1024), L3 q/o/mlp, L0 qkv.
# Does NOT modify full-model-vk.py (imports it as a module).
# Run: F:\Dev\llm-info-geometry\.venv\Scripts\python.exe weight-check.py
import importlib.util
import json
import os
import struct
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
FM_PATH = os.path.join(HERE, "full-model-vk.py")
spec = importlib.util.spec_from_file_location("fm", FM_PATH)
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)


def report(name, a, b):
    """max_abs / nan counts of a vs b (float64 diff). Returns max_abs."""
    ad = np.asarray(a, dtype=np.float64)
    bd = np.asarray(b, dtype=np.float64)
    assert ad.shape == bd.shape, f"{name}: shape {ad.shape} vs {bd.shape}"
    d = float(np.abs(ad - bd).max()) if ad.size else 0.0
    n_nan = int(np.isnan(ad).sum() + np.isnan(bd).sum())
    n_inf = int(np.isinf(ad).sum() + np.isinf(bd).sum())
    print(f"[wc] {name}: shape={tuple(ad.shape)} max_abs={d:.3e} "
          f"nan={n_nan} inf={n_inf}", flush=True)
    return d


def raw_decode(path):
    """Independent safetensors reader: header JSON + raw LE bytes.
    Returns {key: (dtype_str, shape, f32_numpy)} for every key."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen
        f.seek(0, 2)
        total = f.tell()
        out = {}
        for key, meta in header.items():
            if key == "__metadata__":
                print(f"[wc] safetensors __metadata__: {meta}", flush=True)
                continue
            dt = meta["dtype"]
            shape = tuple(meta["shape"])
            s, e = meta["data_offsets"]
            f.seek(data_start + s)
            raw = f.read(e - s)
            n = 1
            for d in shape:
                n *= d
            if dt == "BF16":
                u = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
                assert u.size == n, f"{key}: {u.size} vs {n}"
                arr = ((u << np.uint32(16)).view(np.float32)).reshape(shape)
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").astype(
                    np.float32).reshape(shape)
                assert arr.size == n, f"{key}: {arr.size} vs {n}"
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(
                    np.float32).reshape(shape)
            else:
                raise RuntimeError(f"{key}: unexpected dtype {dt}")
            out[key] = (dt, shape, np.ascontiguousarray(arr))
        print(f"[wc] raw file bytes={total} header_len={hlen} "
              f"keys={len(out)}", flush=True)
        return out


def main():
    t00 = time.perf_counter()
    path = os.path.join(fm.MODEL_DIR, fm.SAFETENSORS)
    print(f"[wc] file: {path} ({os.path.getsize(path)} bytes)", flush=True)

    # ---- 1. dtype census (torch view) + independent raw decode ----
    raw = raw_decode(path)
    from collections import Counter
    print(f"[wc] dtype histogram (all keys): "
          f"{dict(Counter(dt for dt, _, _ in raw.values()))}", flush=True)
    text_keys = sorted(k for k in raw if k.startswith("model.language_model."))
    print(f"[wc] text-model keys: {len(text_keys)} of {len(raw)} total",
          flush=True)
    non_bf16 = [(k, raw[k][0], raw[k][1]) for k in text_keys
                if raw[k][0] != "BF16"]
    print(f"[wc] non-BF16 text keys ({len(non_bf16)}):", flush=True)
    for k, dt, sh in non_bf16:
        print(f"[wc]   {k} dtype={dt} shape={sh}", flush=True)
    f16 = [k for k, (dt, _, _) in raw.items() if dt == "F16"]
    print(f"[wc] F16 keys anywhere: {len(f16)} {f16[:5]}", flush=True)

    # torch-decoded .float() vs independent raw decode, per text key
    worst = 0.0
    with safe_open(path, framework="pt") as h:
        for k in text_keys:
            t = h.get_tensor(k)
            f = t.float().numpy()
            dt, shape, manual = raw[k]
            assert tuple(t.shape) == shape, f"{k}: torch {tuple(t.shape)} vs raw {shape}"
            d = report(f"torch-vs-raw {k}", f, manual)
            worst = max(worst, d)
    print(f"[wc] torch .float() vs independent raw decode: worst max_abs={worst:.3e} "
          f"(expect 0.0: BF16->F32 is an exact extension)", flush=True)
    assert worst == 0.0, "BF16->F32 conversion is NOT exact -- STOP"

    # ---- 2. fm.load_all_weights() vs independent raw decode ----
    ALL, emb, w_final, layer_types, text_params = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    worst = 0.0

    def chk(name, a, b):
        nonlocal worst
        worst = max(worst, report(name, a, b))

    pfx_e = "model.language_model.embed_tokens.weight"
    chk("embed", emb, raw[pfx_e][2])
    chk("w_final(1+w)", w_final,
        1.0 + raw["model.language_model.norm.weight"][2])
    for li, W in enumerate(ALL):
        p = f"model.language_model.layers.{li}."
        typ = layer_types[li]
        chk(f"L{li} w_in(1+w)", W["w_in"],
            1.0 + raw[p + "input_layernorm.weight"][2])
        chk(f"L{li} w_post(1+w)", W["w_post"],
            1.0 + raw[p + "post_attention_layernorm.weight"][2])
        if typ == "full_attention":
            qf = raw[p + "self_attn.q_proj.weight"][2]
            chk(f"L{li} Wq_full", W["Wq_full"], qf)
            idx_q, idx_g = [], []
            for hh in range(fm.HEADS):
                idx_q += list(range(hh * 512, hh * 512 + 256))
                idx_g += list(range(hh * 512 + 256, hh * 512 + 512))
            chk(f"L{li} Wq_Q(rowsel.T)", W["Wq_Q"],
                np.ascontiguousarray(qf[idx_q].T))
            chk(f"L{li} Wq_G(rowsel.T)", W["Wq_G"],
                np.ascontiguousarray(qf[idx_g].T))
            for nk, wk in (("self_attn.k_proj.weight", "Wk"),
                           ("self_attn.v_proj.weight", "Wv"),
                           ("self_attn.o_proj.weight", "Wo"),
                           ("mlp.gate_proj.weight", "Wg"),
                           ("mlp.up_proj.weight", "Wu"),
                           ("mlp.down_proj.weight", "Wd")):
                chk(f"L{li} {wk}", W[wk],
                    np.ascontiguousarray(raw[p + nk][2].T))
            chk(f"L{li} w_qn(1+w)", W["w_qn"],
                1.0 + raw[p + "self_attn.q_norm.weight"][2])
            chk(f"L{li} w_kn(1+w)", W["w_kn"],
                1.0 + raw[p + "self_attn.k_norm.weight"][2])
        else:
            for nk, wk in (("linear_attn.in_proj_qkv.weight", "Wqkv"),
                           ("linear_attn.in_proj_z.weight", "Wz"),
                           ("linear_attn.in_proj_a.weight", "Wa"),
                           ("linear_attn.in_proj_b.weight", "Wb"),
                           ("linear_attn.out_proj.weight", "Wout"),
                           ("mlp.gate_proj.weight", "Wg"),
                           ("mlp.up_proj.weight", "Wu"),
                           ("mlp.down_proj.weight", "Wd")):
                chk(f"L{li} {wk}", W[wk],
                    np.ascontiguousarray(raw[p + nk][2].T))
            chk(f"L{li} Wconv", W["Wconv"],
                raw[p + "linear_attn.conv1d.weight"][2].squeeze(1))
            chk(f"L{li} w_gdn(raw,no+1)", W["w_gdn"],
                raw[p + "linear_attn.norm.weight"][2])
            chk(f"L{li} A_log(F32)", W["A_log"],
                raw[p + "linear_attn.A_log"][2])
            chk(f"L{li} dt_bias", W["dt_bias"],
                raw[p + "linear_attn.dt_bias"][2])
            chk(f"L{li} ssm_a=-exp(A_log)", W["ssm_a"],
                -np.exp(raw[p + "linear_attn.A_log"][2]))
            # NOTE: -np.exp on the float32 array stays float32, exactly as
            # load_all_weights does; exp in float64 then cast differs by
            # <=1 F32 ulp (4.8e-07 seen) and is NOT a load error.
    print(f"[wc] load_all_weights vs independent raw decode: worst={worst:.3e} "
          f"(expect 0.0)", flush=True)
    assert worst == 0.0, "load_all_weights disagrees with raw bytes -- STOP"

    # ---- 3a. torch side: torch_weights_* tensors vs the same ALL arrays ----
    worst = 0.0
    for li, W in enumerate(ALL):
        if layer_types[li] == "full_attention":
            T = fm.torch_weights_full(W)
            pairs = [("Wq", T["Wq"].numpy(), W["Wq_full"]),
                     ("Wk", T["Wk"].numpy(), W["Wk"].T),
                     ("Wo", T["Wo"].numpy(), W["Wo"].T),
                     ("Wg", T["Wg"].numpy(), W["Wg"].T),
                     ("Wd", T["Wd"].numpy(), W["Wd"].T),
                     ("w_in", T["w_in"].numpy(), W["w_in"])]
        else:
            T = fm.torch_weights_gdn(W)
            pairs = [("Wqkv", T["Wqkv"].numpy(), W["Wqkv"].T),
                     ("Wout", T["Wout"].numpy(), W["Wout"].T),
                     ("Wg", T["Wg"].numpy(), W["Wg"].T),
                     ("Wd", T["Wd"].numpy(), W["Wd"].T),
                     ("w_gdn", T["w_gdn"].numpy(), W["w_gdn"]),
                     ("A_log", T["A_log"].numpy(), W["A_log"])]
        for nk, a, b in pairs:
            d = float(np.abs(np.asarray(a, dtype=np.float64)
                             - np.asarray(b, dtype=np.float64)).max())
            worst = max(worst, d)
            if d != 0.0:
                print(f"[wc] TORCH MISMATCH L{li} {nk}: {d:.3e}", flush=True)
    print(f"[wc] torch side vs ALL arrays: worst max_abs={worst:.3e} "
          f"(expect 0.0: torch tensors share the same numpy buffers)",
          flush=True)

    # ---- 3b. Vulkan side: fetch weight leaves back from the device ----
    vk = fm.GgmlVk()
    print(f"[wc] torch {torch.__version__} ggml_version={vk.ggml_version} "
          f"device={vk.device_desc} free_MiB={vk.free_mib()[0]:.0f}",
          flush=True)
    b = vk.base
    with fm.Graph(vk) as g:
        fetch = []  # (name, ptr, shape_np, source_np)
        # embed leaf, ResidentFullModel convention: ne=[HIDDEN, VOCAB],
        # data = emb (VOCAB, HIDDEN) C-order.
        p = g.t2d(fm.GGML_F32, fm.HIDDEN, fm.VOCAB,
                  np.ascontiguousarray(emb, dtype=np.float32))
        fetch.append(("embed-leaf", p, (fm.VOCAB, fm.HIDDEN), emb))
        # one full layer (L3): all mm leaves + norm leaves
        W3 = ALL[3]
        for nk, src in (("Wq_Q", W3["Wq_Q"]), ("Wq_G", W3["Wq_G"]),
                        ("Wk", W3["Wk"]), ("Wv", W3["Wv"]),
                        ("Wo", W3["Wo"]), ("Wg", W3["Wg"]),
                        ("Wu", W3["Wu"]), ("Wd", W3["Wd"])):
            p = fm.mm_leaf(g, src)
            # mm_leaf data is W.T with leaf ne=[K, N]; fetch back as (N, K)
            # i.e. numpy (out, in) == src.T
            fetch.append((f"L3-{nk}-leaf", p, src.T.shape,
                          np.ascontiguousarray(src.T)))
        for nk, src in (("w_in", W3["w_in"]), ("w_post", W3["w_post"]),
                        ("w_qn", W3["w_qn"]), ("w_kn", W3["w_kn"])):
            p = g.t1d(fm.GGML_F32, src.shape[0],
                      np.ascontiguousarray(src, dtype=np.float32))
            fetch.append((f"L3-{nk}-leaf", p, src.shape, src))
        # one GDN layer (L0): all mm leaves + conv kernel + gdn norm + A_log
        W0 = ALL[0]
        for nk, src in (("Wqkv", W0["Wqkv"]), ("Wz", W0["Wz"]),
                        ("Wa", W0["Wa"]), ("Wb", W0["Wb"]),
                        ("Wout", W0["Wout"]), ("Wg", W0["Wg"]),
                        ("Wu", W0["Wu"]), ("Wd", W0["Wd"])):
            p = fm.mm_leaf(g, src)
            fetch.append((f"L0-{nk}-leaf", p, src.T.shape,
                          np.ascontiguousarray(src.T)))
        p = g.t2d(fm.GGML_F32, fm.D_CONV, fm.QKV_DIM,
                  np.ascontiguousarray(W0["Wconv"].astype(np.float32)))
        fetch.append(("L0-Wconv-leaf", p, W0["Wconv"].shape, W0["Wconv"]))
        for nk, src in (("w_gdn", W0["w_gdn"]), ("A_log", W0["A_log"]),
                        ("dt_bias", W0["dt_bias"])):
            p = g.t1d(fm.GGML_F32, src.shape[0],
                      np.ascontiguousarray(src, dtype=np.float32))
            fetch.append((f"L0-{nk}-leaf", p, src.shape, src))
        # alloc + upload + fetch back, NO graph compute.
        g.buf = b.ggml_backend_alloc_ctx_tensors(g.ctx, vk.backend)
        if not g.buf:
            raise RuntimeError("alloc_ctx_tensors returned NULL")
        for ptr, arr in g.leaves:
            b.ggml_backend_tensor_set(
                ptr, arr.ctypes.data_as(__import__("ctypes").c_void_p),
                0, arr.nbytes)
        worst = 0.0
        for name, ptr, shape, src in fetch:
            got = np.empty(shape, dtype=np.float32)
            b.ggml_backend_tensor_get(
                ptr, got.ctypes.data_as(__import__("ctypes").c_void_p),
                0, got.nbytes)
            d = report(f"vk-leaf-fetchback {name}", got, src)
            worst = max(worst, d)
        print(f"[wc] VK leaf fetch-back vs ALL arrays: worst max_abs={worst:.3e} "
              f"(expect 0.0: leaves are exact copies of the same F32 arrays)",
              flush=True)
    print(f"[wc] total_ms={(time.perf_counter() - t00) * 1e3:.0f}")
    print("WEIGHT_CHECK_DONE")


if __name__ == "__main__":
    raise SystemExit(main())
