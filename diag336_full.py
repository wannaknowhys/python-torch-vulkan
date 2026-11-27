# diag336_full.py -- (b) diagnostic run: locate the T=336 full-logits max error.
# Reuses full-model-vk.py as a module (no edits to it): same weights, same
# torch CPU ref, same resident graph. Only T=336 golden prompt + T=8/T=32
# random-ids (same rng 1234 order as Step 2) for scaling comparison.
# Saves full vk/ref logits for T=336 only (diag-336-full-logits.npz).
# Analysis: per-position max/rms, global top-30 (pos,token), rank of the
# worst token in the ref row, error-vs-position bins, hidden-error
# correspondence, and lm_head isolation (logits recomputed in torch from
# the VK final hidden, so lm_head kernel error separates from hidden error).
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FM_PATH = os.path.join(HERE, "full-model-vk.py")
spec = importlib.util.spec_from_file_location("fm", FM_PATH)
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)

VOCAB = fm.VOCAB
SAMPLED = fm.SAMPLED


def rank_in_row(row_ref, tok):
    # rank (0-based, descending) of token tok in the ref row
    return int((row_ref > row_ref[tok]).sum())


def analyse(T, ids, tag, H_vk, logits_vk, sampled_vk, H_ref, logits_ref, sampled_ref,
            emb_f, w_final_t):
    ref = logits_ref.numpy().astype(np.float64)
    vk = logits_vk.astype(np.float64)
    err = vk - ref
    aerr = np.abs(err)
    print(f"[diag-T{T}] tag={tag} shape={vk.shape} "
          f"max_abs={aerr.max():.6e} rms={np.sqrt((err ** 2).mean()):.6e} "
          f"mean_abs={aerr.mean():.6e} ref_absmax={np.abs(ref).max():.3f}")
    # thresholds
    for th in (0.01, 0.005, 0.002):
        print(f"[diag-T{T}] count |err|>{th}: {int((aerr > th).sum())} "
              f"of {aerr.size} ({100.0 * (aerr > th).mean():.5f}%)")
    # per-position stats
    pos_max = aerr.max(axis=1)
    pos_rms = np.sqrt((err ** 2).mean(axis=1))
    pos_argtok = aerr.argmax(axis=1)
    print(f"[diag-T{T}] per-pos max_abs: min={pos_max.min():.3e} "
          f"median={np.median(pos_max):.3e} p90={np.percentile(pos_max, 90):.3e} "
          f"max={pos_max.max():.3e} at pos={int(pos_max.argmax())}")
    # binned by position (32-wide)
    for lo in range(0, T, 32):
        hi = min(lo + 32, T)
        print(f"[diag-T{T}] pos[{lo:3d}:{hi:3d}) pos_max median={np.median(pos_max[lo:hi]):.3e} "
              f"max={pos_max[lo:hi].max():.3e} rms_mean={pos_rms[lo:hi].mean():.3e}")
    # global top-30 (pos, token)
    flat = aerr.ravel()
    top = np.argpartition(flat, -30)[-30:]
    top = top[np.argsort(flat[top])[::-1]]
    print(f"[diag-T{T}] global top-30 (pos, token, |err|, ref, vk, ref_rank, ref_prob_rank):")
    for idx in top:
        p, tok = divmod(int(idx), VOCAB)
        r = ref[p]
        print(f"[diag-T{T}]   pos={p:3d} tok={tok:6d} |err|={aerr[p, tok]:.6e} "
              f"ref={r[tok]:+.4f} vk={vk[p, tok]:+.4f} "
              f"ref_rank={rank_in_row(r, tok)} ref_top1={int(r.argmax())} "
              f"ref_row_absmax={np.abs(r).max():.3f}")
    # worst position in detail: its ref row top-5 and the worst token's rank
    wp = int(pos_max.argmax())
    wt = int(pos_argtok[wp])
    r = ref[wp]
    order = np.argsort(r)[::-1][:5]
    print(f"[diag-T{T}] worst pos={wp} (input id={ids[wp]}) worst tok={wt} "
          f"|err|={pos_max[wp]:.6e} ref_rank={rank_in_row(r, wt)} "
          f"ref_top5={[(int(t), round(float(r[t]), 3)) for t in order]}")
    # hidden error per position + correspondence with logits error
    herr = np.abs(H_vk.astype(np.float64) - H_ref.numpy().astype(np.float64))
    hpos_max = herr.max(axis=1)
    print(f"[diag-T{T}] hidden per-pos max_abs: median={np.median(hpos_max):.3e} "
          f"max={hpos_max.max():.3e} at pos={int(hpos_max.argmax())} "
          f"at worst-logits-pos={hpos_max[wp]:.3e}")
    print(f"[diag-T{T}] corr(pos_max_logits, pos_max_hidden)="
          f"{float(np.corrcoef(pos_max, hpos_max)[0, 1]):.3f}")
    # sampled layers: per-position max at worst-logits position vs their global max
    for li in SAMPLED:
        s_err = np.abs(sampled_vk[li].astype(np.float64)
                       - sampled_ref[li].numpy().astype(np.float64))
        print(f"[diag-T{T}] sampled L{li}: max_abs={s_err.max():.3e} "
              f"at pos={int(s_err.max(axis=1).argmax())}, "
              f"at worst-logits-pos={s_err[wp].max():.3e}")
    # lm_head isolation: torch logits from VK final hidden (rmsnorm + @embed.T)
    Hf_vk = fm._rmsnorm_torch(torch.from_numpy(H_vk), w_final_t)
    logits_hvk = (Hf_vk @ emb_f.T).numpy().astype(np.float64)
    # sanity: same recomputation from ref hidden must reproduce ref logits
    Hf_ref = fm._rmsnorm_torch(H_ref, w_final_t)
    logits_href = (Hf_ref @ emb_f.T).numpy().astype(np.float64)
    print(f"[diag-T{T}] sanity logits_from_ref_hidden vs ref_logits max_abs="
          f"{np.abs(logits_href - ref).max():.3e}")
    print(f"[diag-T{T}] lm_head-isolation: |logits_from_vk_hidden - vk_logits| max_abs="
          f"{np.abs(logits_hvk - vk).max():.3e} rms={np.sqrt(((logits_hvk - vk) ** 2).mean()):.3e}")
    print(f"[diag-T{T}] lm_head-isolation: |logits_from_vk_hidden - ref_logits| max_abs="
          f"{np.abs(logits_hvk - ref).max():.3e} rms={np.sqrt(((logits_hvk - ref) ** 2).mean()):.3e}")
    return {
        "pos_max": pos_max, "pos_rms": pos_rms, "pos_argtok": pos_argtok,
        "hpos_max": hpos_max,
    }


def main():
    vk = fm.GgmlVk()
    print(f"torch {torch.__version__} ggml_version={vk.ggml_version} "
          f"free_MiB={vk.free_mib()[0]:.0f}")
    ALL, emb, w_final, layer_types, text_params = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    TL = [fm.torch_weights_full(W) if t == "full_attention" else fm.torch_weights_gdn(W)
          for W, t in zip(ALL, layer_types)]
    emb_f = torch.from_numpy(emb)
    w_final_t = torch.from_numpy(w_final)
    with open(os.path.join(HERE, "golden_prompt_ids.json"), encoding="utf-8") as f:
        golden = json.load(f)
    assert len(golden["input_ids"]) == 336
    rng = np.random.default_rng(1234)
    cases = [
        (8, rng.integers(0, VOCAB, size=8).tolist(), "random-ids"),
        (32, rng.integers(0, VOCAB, size=32).tolist(), "random-ids"),
        (336, [int(x) for x in golden["input_ids"]], "golden-prompt"),
    ]
    stats = {}
    for T, ids, tag in cases:
        t0 = time.perf_counter()
        H_ref, logits_ref, sampled_ref = fm.ref_full_model(ids, TL, emb_f, w_final_t)
        print(f"[diag-ref-T{T}] ref_ms={(time.perf_counter() - t0) * 1e3:.0f} "
              f"ref_last_top1={int(logits_ref[-1].argmax())}")
        res = fm.ResidentFullModel(vk, ALL, emb, w_final)
        res.bind(T)
        H_vk, logits_vk, sampled_vk = res.run(ids)
        print(f"[diag-vk-T{T}] vk_last_top1={int(logits_vk[-1].argmax())} "
              f"top1_agree={float(np.mean(logits_vk.argmax(axis=-1) == logits_ref.numpy().argmax(axis=-1))):.4f}")
        st = analyse(T, ids, tag, H_vk, logits_vk, sampled_vk,
                     H_ref, logits_ref, sampled_ref, emb_f, w_final_t)
        stats[T] = st
        if T == 336:
            out_path = os.path.join(HERE, "diag-336-full-logits.npz")
            np.savez(out_path, ids=np.array(ids, dtype=np.int32),
                     vk_logits=logits_vk, ref_logits=logits_ref.numpy(),
                     vk_hidden=H_vk, ref_hidden=H_ref.numpy())
            print(f"[diag-save] wrote {out_path} ({os.path.getsize(out_path)} bytes)")
        res.close()
    # scaling summary across T
    for T in (8, 32, 336):
        pm = stats[T]["pos_max"]
        print(f"[diag-scale] T={T}: pos_max median={np.median(pm):.3e} "
              f"p90={np.percentile(pm, 90):.3e} max={pm.max():.3e}")
    # token decoding for the worst T=336 tokens (best effort, offline)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(fm.MODEL_DIR)
        pm = stats[336]["pos_max"]
        wp = int(pm.argmax())
        print(f"[diag-decode] worst pos={wp}: worst token ids/text:")
        for p, t in [(wp, int(stats[336]["pos_argtok"][wp]))]:
            print(f"[diag-decode]   pos={p} tok={t} text={tok.decode([t])!r}")
        # top-5 worst (pos,token) pairs decoded
        print("[diag-decode] top-5 worst (pos,token) texts done in analyse table above")
    except Exception as e:
        print(f"[diag-decode] unavailable: {type(e).__name__}: {e}")
    print("DIAG_DONE")


if __name__ == "__main__":
    raise SystemExit(main())
