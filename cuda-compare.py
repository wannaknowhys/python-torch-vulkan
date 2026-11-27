"""Three-way pairwise comparison: Vulkan vs CPU vs CUDA (Qwen3.5-0.8B, F32).

Inputs (all already on disk, no model run):
  * diag-336-full-logits.npz -- vk/ref full logits + hidden, T=336 (diag (b))
  * cuda-prefill.npz          -- cuda hidden/logits T=8/32/336 + cpu T=8/32
                                 (+ cpu hidden T=336, sampled T=336)
  * full-model-prefill-336.npz -- vk/ref sampled layers, T=336 (Step 2)
  * model.safetensors          -- embed + final norm only, for the lm_head
                                 isolation recheck (diag section 3 method)

Outputs (stdout, redirect to cuda-compare-output.txt):
  * pairwise max_abs / rms / mean_abs for hidden and logits, per T
    (T=8/32 vk-vs-cpu are Step-2 REPORTED numbers, not recomputed:
    vk arrays for T=8/32 were never saved to disk)
  * logits Top-1 agreement (all positions), Top-5 overlap (last pos),
    last-position Top-1/Top-2 gap per source
  * T=336 max-error localization (top 6) for CUDA-vs-CPU and VK-vs-CUDA,
    threshold counts, per-position-bin medians
  * lm_head isolation for CUDA (logits recomputed from cuda hidden)
  * final-norm hidden RMS by position bin per pair
  * sampled-layer max_abs per layer, all three pairs, T=336
Read-only w.r.t. model/data files; writes nothing.
"""
import config  # local paths (see config.py)
import os

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = str(config.MODEL_DIR)
SAFETENSORS = "model.safetensors-00001-of-00001.safetensors"
EPS = 1e-6
SAMPLED = [3, 7, 11, 15, 19, 23]


def stats(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    return (float(np.abs(d).max()), float(np.sqrt((d ** 2).mean())),
            float(np.abs(d).mean()))


def top_stats(la, lb):
    """Top-1 agreement (all pos), Top-5 overlap (last pos), last gaps."""
    agree = float(np.mean(la.argmax(axis=-1) == lb.argmax(axis=-1)))
    t5a = set(la[-1].argsort()[::-1][:5].tolist())
    t5b = set(lb[-1].argsort()[::-1][:5].tolist())
    s_a = np.sort(la[-1])[::-1]
    s_b = np.sort(lb[-1])[::-1]
    return agree, len(t5a & t5b), float(s_a[0]), float(s_a[0] - s_a[1]), \
        float(s_b[0]), float(s_b[0] - s_b[1])


def top_err(a, b, ref, k=6):
    """Top-k |a-b| entries: pos, token, err, a_val, b_val, ref_rank, ref_top1."""
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    flat = np.argpartition(d.ravel(), -k)[-k:]
    flat = flat[np.argsort(-d.ravel()[flat])]
    rows = []
    for f in flat:
        pos, tok = divmod(int(f), a.shape[1])
        err = float(d[pos, tok])
        ref_row = ref[pos].astype(np.float64)
        rank = int((ref_row > ref_row[tok]).sum()) + 1
        rows.append((pos, tok, err, float(a[pos, tok]),
                     float(b[pos, tok]), rank,
                     int(ref_row.argmax())))
    return rows


def pos_bins(d, width=32):
    """Per-position max_abs: median + max per bin (diag section 2 method)."""
    pm = np.abs(d).max(axis=1)
    out = []
    for s in range(0, d.shape[0], width):
        seg = pm[s:s + width]
        out.append((s, min(s + width, d.shape[0]),
                    float(np.median(seg)), float(seg.max())))
    return out


def rms_bins(d, width=48):
    """Per-position RMS of a (T,1024) error matrix, median per bin."""
    pr = np.sqrt((d.astype(np.float64) ** 2).mean(axis=1))
    out = []
    for s in range(0, d.shape[0], width):
        seg = pr[s:s + width]
        out.append((s, min(s + width, d.shape[0]), float(np.median(seg))))
    return out


def rmsnorm_torch(x, w_eff):
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)
    return (y * w_eff.float()).to(x.dtype)


def main():
    diag = np.load(os.path.join(HERE, "diag-336-full-logits.npz"))
    cu = np.load(os.path.join(HERE, "cuda-prefill.npz"))
    fm = np.load(os.path.join(HERE, "full-model-prefill-336.npz"))
    vk_logits, ref_logits = diag["vk_logits"], diag["ref_logits"]
    vk_h, ref_h = diag["vk_hidden"], diag["ref_hidden"]
    cu_logits, cu_h = cu["cuda_logits_T336"], cu["cuda_hidden_T336"]
    assert (diag["ids"] == cu["ids_T336"]).all(), "ids mismatch T=336"
    print("ids T=336 match between diag npz and cuda npz: True", flush=True)

    print("\n=== 1. Pairwise hidden / logits, T=336 (full arrays) ===",
          flush=True)
    pairs = [("VK-vs-CPU", vk_logits, ref_logits, vk_h, ref_h),
             ("CUDA-vs-CPU", cu_logits, ref_logits, cu_h, ref_h),
             ("VK-vs-CUDA", vk_logits, cu_logits, vk_h, cu_h)]
    for name, la, lb, ha, hb in pairs:
        sh = stats(ha, hb)
        sl = stats(la, lb)
        ag, t5, top1a, gap_a, top1b, gap_b = top_stats(la, lb)
        print(f"[{name} T=336] hidden max_abs={sh[0]:.3e} rms={sh[1]:.3e} "
              f"mean_abs={sh[2]:.3e}", flush=True)
        print(f"[{name} T=336] logits max_abs={sl[0]:.3e} rms={sl[1]:.3e} "
              f"mean_abs={sl[2]:.3e} ref_absmax="
              f"{float(np.abs(ref_logits).max()):.3e}", flush=True)
        print(f"[{name} T=336] top1_agree_all={ag:.4f} top5_overlap(last)="
              f"{t5}/5 last_top1_a={top1a:.0f} gap_a={gap_a:.4f} "
              f"last_top1_b={top1b:.0f} gap_b={gap_b:.4f}", flush=True)

    print("\n=== 2. T=8 / T=32: CUDA-vs-CPU recomputed; VK-vs-CPU Step-2 "
          "reported ===", flush=True)
    for T in (8, 32):
        sh = stats(cu[f"cuda_hidden_T{T}"], cu[f"cpu_hidden_T{T}"])
        sl = stats(cu[f"cuda_logits_T{T}"], cu[f"cpu_logits_T{T}"])
        ag, t5, *_ = top_stats(cu[f"cuda_logits_T{T}"],
                               cu[f"cpu_logits_T{T}"])
        print(f"[CUDA-vs-CPU T={T}] hidden max_abs={sh[0]:.3e} rms={sh[1]:.3e} "
              f"mean_abs={sh[2]:.3e} | logits max_abs={sl[0]:.3e} "
              f"rms={sl[1]:.3e} mean_abs={sl[2]:.3e} "
              f"top1_agree_all={ag:.4f} top5_overlap={t5}/5", flush=True)
    print("[VK-vs-CPU T=8, REPORTED Step 2] hidden max_abs=8.059e-04 "
          "logits max_abs=2.211e-03 top1_agree_all=1.0000 top5=5/5",
          flush=True)
    print("[VK-vs-CPU T=32, REPORTED Step 2] hidden max_abs=1.355e-03 "
          "logits max_abs=4.773e-03 top1_agree_all=1.0000 top5=5/5",
          flush=True)
    print("(VK T=8/32 arrays were never saved; VK-vs-CUDA at T=8/32 "
          "cannot be computed.)", flush=True)

    print("\n=== 3. Ratio table: how many times larger is VK error than "
          "CUDA error? (T=336) ===", flush=True)
    for qty, a, b in (("hidden max_abs", vk_h, cu_h),
                      ("logits max_abs", vk_logits, cu_logits)):
        pass
    v_h = stats(vk_h, ref_h)
    c_h = stats(cu_h, ref_h)
    v_l = stats(vk_logits, ref_logits)
    c_l = stats(cu_logits, ref_logits)
    for label, v, c in (("hidden max_abs", v_h[0], c_h[0]),
                        ("hidden rms", v_h[1], c_h[1]),
                        ("logits max_abs", v_l[0], c_l[0]),
                        ("logits rms", v_l[1], c_l[1]),
                        ("logits mean_abs", v_l[2], c_l[2])):
        print(f"[ratio] {label}: VK-vs-CPU {v:.3e} / CUDA-vs-CPU {c:.3e} "
              f"= {v / c:.1f}x", flush=True)

    print("\n=== 4. T=336 max-error localization ===", flush=True)
    for name, la, lb in (("CUDA-vs-CPU", cu_logits, ref_logits),
                         ("VK-vs-CUDA", vk_logits, cu_logits)):
        d = np.abs(la.astype(np.float64) - lb.astype(np.float64))
        n = la.size
        print(f"[{name}] >0.01: {(d > 0.01).sum()} / {n} "
              f"({(d > 0.01).mean() * 100:.5f}%)  >0.005: {(d > 0.005).sum()} "
              f" >0.002: {(d > 0.002).sum()}", flush=True)
        for pos, tok, err, va, vb, rank, top1 in top_err(la, lb, ref_logits):
            print(f"[{name}] pos={pos} tok={tok} err={err:.4e} "
                  f"a={va:.4f} b={vb:.4f} ref_rank={rank} "
                  f"ref_top1={top1}", flush=True)
        bins = pos_bins(la.astype(np.float64) - lb.astype(np.float64))
        print(f"[{name}] per-pos max_abs median by 32-bin: " +
              " ".join(f"{s}-{e}:{m:.2e}" for s, e, m, _ in bins),
              flush=True)

    print("\n=== 5. lm_head isolation (diag section 3 method, torch CPU "
          "recompute from hidden) ===", flush=True)
    with safe_open(os.path.join(MODEL_DIR, SAFETENSORS),
                   framework="pt") as h:
        emb = h.get_tensor(
            "model.language_model.embed_tokens.weight").float()
        w_final = 1.0 + h.get_tensor(
            "model.language_model.norm.weight").float()
    for name, hid, logits in (("CUDA", cu_h, cu_logits),
                              ("VK(recheck)", vk_h, vk_logits)):
        hf = rmsnorm_torch(torch.from_numpy(hid), w_final)
        lg = (hf @ emb.T).numpy()
        d_self = stats(lg, logits)
        d_ref = stats(lg, ref_logits)
        print(f"[{name}] logits_from_hidden vs own logits: "
              f"max_abs={d_self[0]:.3e} | vs ref logits: "
              f"max_abs={d_ref[0]:.3e}", flush=True)
    hf_ref = rmsnorm_torch(torch.from_numpy(ref_h), w_final)
    lg_ref = (hf_ref @ emb.T).numpy()
    print(f"[check] logits from REF hidden vs ref logits: "
          f"max_abs={stats(lg_ref, ref_logits)[0]:.3e} (expect 0.0)",
          flush=True)

    print("\n=== 6. Final-norm hidden RMS by position bin (diag section 4 "
          "method) ===", flush=True)
    hf_vk = rmsnorm_torch(torch.from_numpy(vk_h), w_final).numpy()
    hf_cu = rmsnorm_torch(torch.from_numpy(cu_h), w_final).numpy()
    hf_rf = rmsnorm_torch(torch.from_numpy(ref_h), w_final).numpy()
    for name, a, b in (("VK-vs-CPU", hf_vk, hf_rf),
                       ("CUDA-vs-CPU", hf_cu, hf_rf),
                       ("VK-vs-CUDA", hf_vk, hf_cu)):
        bins = rms_bins(a - b)
        print(f"[{name}] dHf RMS median by 48-bin: " +
              " ".join(f"{s}-{e}:{m:.2e}" for s, e, m in bins), flush=True)

    print("\n=== 7. Sampled layers, T=336, max_abs per layer ===",
          flush=True)
    cu_s = cu["cuda_sampled_T336"]
    cp_s = cu["cpu_sampled_T336"]
    vk_s = fm["vk_sampled"]
    rf_s = fm["ref_sampled"]
    assert (cu["sampled_layers"] == fm["sampled_layers"]).all()
    for i, li in enumerate(SAMPLED):
        a = stats(vk_s[i], rf_s[i])[0]
        b = stats(cu_s[i], cp_s[i])[0]
        c = stats(vk_s[i], cu_s[i])[0]
        print(f"[L{li}] VK-vs-CPU {a:.3e} | CUDA-vs-CPU {b:.3e} | "
              f"VK-vs-CUDA {c:.3e} (ratio VK/CUDA vs CPU: {a / b:.1f}x)",
              flush=True)

    print("\n=== 8. Last-position Top-1/Top-2 gaps per source (T=336) ===",
          flush=True)
    for name, lg in (("ref(CPU)", ref_logits), ("vk", vk_logits),
                     ("cuda", cu_logits)):
        s = np.sort(lg[-1].astype(np.float64))[::-1]
        print(f"[{name}] last top1={int(lg[-1].argmax())} "
              f"top1_logit={s[0]:.4f} gap={s[0] - s[1]:.4f}", flush=True)
    print("COMPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
