# analyze_s2s.py -- CPU-only follow-up analysis of shoulder2shoulder.npz.
# No GPU, no model run: reads the saved tables + worst-layer tensors.
# Prints: (1) all full layers' key-tensor iso errors (is S ~0.3 everywhere?);
# (2) all GDN layers' key-tensor iso errors (what amplifies inside GDN?);
# (3) RMSNorm gain (norm_post/resid1) per layer; (4) worst-L23 S/rope
# error vs position (does it grow with position? causal only?);
# (5) S error relative to |S| (rms and max).
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "shoulder2shoulder.npz"))
keys = [str(k) for k in z["tensor_keys"]]
iso = z["iso_tensor_max"]   # (24, nkeys) max_abs, isolated
cum = z["cum_tensor_max"]   # (24, nkeys) max_abs, cumulative-context
LAYER_TYPES = (["linear_attention"] * 3 + ["full_attention"]
               + ["linear_attention"] * 3 + ["full_attention"]
               + ["linear_attention"] * 3 + ["full_attention"]
               + ["linear_attention"] * 3 + ["full_attention"]
               + ["linear_attention"] * 3 + ["full_attention"]
               + ["linear_attention"] * 3 + ["full_attention"])
assert LAYER_TYPES[3] == "full_attention" and LAYER_TYPES[23] == "full_attention"


def col(name):
    return keys.index(name)


print("== (1) full layers: key-tensor ISO max_abs ==")
hdr = ["layer", "rope_q", "scores", "scores_causal", "softmax", "pv",
       "norm_post", "mlp_h", "out"]
print(" ".join(f"{h:>14s}" for h in hdr))
for li in (3, 7, 11, 15, 19, 23):
    print(f"L{li:<12d}" + " ".join(
        f"{iso[li, col(k)]:14.3e}" for k in hdr[1:]))

print("== (2) GDN layers: key-tensor ISO max_abs (all 18) ==")
hdr2 = ["layer", "q_l2", "k_l2", "gdn", "core_norm", "norm_post", "out"]
print(" ".join(f"{h:>14s}" for h in hdr2))
for li in range(24):
    if LAYER_TYPES[li] != "linear_attention":
        continue
    print(f"L{li:<12d}" + " ".join(
        f"{iso[li, col(k)]:14.3e}" for k in hdr2[1:]))

print("== (3) RMSNorm gain: norm_post_max / resid1_max (iso), per layer ==")
for li in range(24):
    r = iso[li, col("resid1")]
    n = iso[li, col("norm_post")]
    print(f"L{li:2d} {LAYER_TYPES[li][:4]}: resid1={r:.3e} "
          f"norm_post={n:.3e} gain={n / r:.2f}")

print("== (4) worst L23: S / rope error vs position (causal S only) ==")
M = 336
vk_s = z["worst23_vk_scores"]    # (8, M, M) raw
rf_s = z["worst23_ref_scores"]
d = np.abs(vk_s.astype(np.float64) - rf_s.astype(np.float64))
q_idx = np.arange(M)[:, None]
k_idx = np.arange(M)[None, :]
valid = (k_idx <= q_idx)
d_causal = np.where(valid[None, :, :], d, 0.0)
pos_max = d_causal.max(axis=(0, 2))  # per q position, over heads+k
pos_rms = np.sqrt((d_causal ** 2).sum(axis=(0, 2))
                  / (valid.sum(axis=1) * 8))
for lo in range(0, M, 48):
    hi = min(lo + 48, M)
    print(f"pos[{lo:3d}:{hi:3d}) S_err max median={np.median(pos_max[lo:hi]):.3e} "
          f"max={pos_max[lo:hi].max():.3e} rms_mean={pos_rms[lo:hi].mean():.3e}")
print(f"S_err overall: max={d_causal.max():.3e} rms="
      f"{float(np.sqrt((d[:, valid] ** 2).mean())):.3e}")
print(f"S |ref| rms={float(np.sqrt((rf_s[:, valid] ** 2).mean())):.3e} "
      f"absmax={float(np.abs(rf_s).max()):.3e}")
print(f"S relative rms err="
      f"{float(np.sqrt((d[:, valid] ** 2).mean())) / float(np.sqrt((rf_s[:, valid] ** 2).mean())):.3e}")
vk_r = z["worst23_vk_rope_q"]
rf_r = z["worst23_ref_rope_q"]
dr = np.abs(vk_r.astype(np.float64) - rf_r.astype(np.float64))
rpm = dr.max(axis=(1, 2))
for lo in range(0, M, 48):
    hi = min(lo + 48, M)
    print(f"pos[{lo:3d}:{hi:3d}) rope_q err max median={np.median(rpm[lo:hi]):.3e} "
          f"max={rpm[lo:hi].max():.3e}")
print(f"rope_q overall max={dr.max():.3e} rms="
      f"{float(np.sqrt((dr ** 2).mean())):.3e} "
      f"corr(pos, rope_q pos_max)="
      f"{float(np.corrcoef(np.arange(M), rpm)[0, 1]):.3f}")
print(f"corr(pos, S pos_max)="
      f"{float(np.corrcoef(np.arange(M), pos_max)[0, 1]):.3f}")
# where is the worst S error? (head, q, k)
idx = np.unravel_index(np.argmax(d_causal), d_causal.shape)
print(f"worst causal S err at head={idx[0]} q={idx[1]} k={idx[2]} "
      f"err={d_causal[idx]:.3e} ref={rf_s[idx]:+.3f} vk={vk_s[idx]:+.3f}")
print("ANALYZE_DONE")
