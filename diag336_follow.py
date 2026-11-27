# diag336_follow.py -- read-only follow-up on diag-336-full-logits.npz (no model run).
# Questions left open by diag336_full.py:
#  (1) per-position mean error over vocab: is there a near-constant bias?
#  (2) dot-product decomposition at the worst (pos,token): err = dHf . E_tok
#      -> dHf norm/rms at pos 327, E_tok norm, cosine.
#  (3) is the worst token's error systematic across positions (same token,
#      other positions)?
#  (4) hidden RMS per position (not just max) vs logits error.
import config  # local paths (see config.py)
import numpy as np
import torch
from safetensors import safe_open

BASE = str(config.WORK_DIR)
d = np.load(BASE + r"\diag-336-full-logits.npz")
vk_l, ref_l = d["vk_logits"].astype(np.float64), d["ref_logits"].astype(np.float64)
vk_h, ref_h = d["vk_hidden"].astype(np.float64), d["ref_hidden"].astype(np.float64)
ids = d["ids"]
err = vk_l - ref_l
print(f"[follow] shapes logits {vk_l.shape} hidden {vk_h.shape}")

# (1) per-position mean/std of err over vocab
pm = err.mean(axis=1)
ps = err.std(axis=1)
print(f"[follow] per-pos mean err over vocab: min={pm.min():+.3e} median={np.median(pm):+.3e} "
      f"max={pm.max():+.3e} at pos={int(pm.argmax())} (most negative {pm.min():+.3e} at {int(pm.argmin())})")
for lo in range(0, 336, 48):
    hi = min(lo + 48, 336)
    print(f"[follow] pos[{lo:3d}:{hi:3d}) mean_err median={np.median(pm[lo:hi]):+.3e} "
          f"std median={np.median(ps[lo:hi]):.3e}")
# worst position 327 row
print(f"[follow] pos327: mean_err={pm[327]:+.3e} std={ps[327]:.3e} "
      f"frac |err|>0.005 = {float((np.abs(err[327]) > 0.005).mean()):.4f}")

# (2) dot-product decomposition. Need final-normed hidden: Hf = rmsnorm(H, 1+w).
# Recompute exactly as fm._rmsnorm_torch: x / sqrt(mean(x^2)+eps) * (1+w).
with safe_open(str(config.MODEL_DIR / "model.safetensors-00001-of-00001.safetensors"),
               framework="pt") as f:
    emb = f.get_tensor("model.language_model.embed_tokens.weight").float().numpy().astype(np.float64)  # (248320,1024)
    wfin = f.get_tensor("model.language_model.norm.weight").float().numpy().astype(np.float64)        # (1024,)

def rmsnorm(H):
    return H / np.sqrt((H ** 2).mean(axis=-1, keepdims=True) + 1e-6) * (1.0 + wfin)

Hf_vk, Hf_ref = rmsnorm(vk_h), rmsnorm(ref_h)
dHf = Hf_vk - Hf_ref
print(f"[follow] dHf (final-normed hidden err): rms overall={np.sqrt((dHf**2).mean()):.3e} "
      f"max={np.abs(dHf).max():.3e}")
for p, tok in [(327, 443), (327, 45), (327, 89176), (319, 3746), (189, 8646)]:
    e = emb[tok]
    dot = float(dHf[p] @ e)
    print(f"[follow] pos={p} tok={tok}: dHf_rms={np.sqrt((dHf[p]**2).mean()):.3e} "
          f"dHf_norm={np.linalg.norm(dHf[p]):.3e} |E_tok|={np.linalg.norm(e):.3f} "
          f"cos={float(dHf[p] @ e / (np.linalg.norm(dHf[p]) * np.linalg.norm(e))):+.3f} "
          f"dot={dot:+.6e} actual_err={err[p, tok]:+.6e} match={abs(dot - err[p, tok]) < 1e-6}")
# hidden RMS per position bins (final-normed)
hrms = np.sqrt((dHf ** 2).mean(axis=1))
for lo in range(0, 336, 48):
    hi = min(lo + 48, 336)
    print(f"[follow] hidden-rms pos[{lo:3d}:{hi:3d}) median={np.median(hrms[lo:hi]):.3e} "
          f"max={hrms[lo:hi].max():.3e}")
print(f"[follow] hidden-rms at pos327={hrms[327]:.3e} (median {np.median(hrms):.3e}), "
      f"corr(hidden_rms, pos_max_logits)="
      f"{float(np.corrcoef(hrms, np.abs(err).max(axis=1))[0, 1]):.3f}")

# (3) same-token across positions: token 443, 45, 89176
for tok in (443, 45, 89176, 34461):
    col = err[:, tok]
    print(f"[follow] tok={tok}: err across 336 pos: mean={col.mean():+.3e} "
          f"median={np.median(col):+.3e} max|.|={np.abs(col).max():.3e} "
          f"at pos={int(np.abs(col).argmax())}, at pos327={col[327]:+.3e}, "
          f"frac |err|>0.005 = {float((np.abs(col) > 0.005).mean()):.3f}")
print("FOLLOW_DONE")
