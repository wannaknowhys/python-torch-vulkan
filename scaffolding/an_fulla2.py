import numpy as np
z = np.load(r"F:\Dev\rx590-py-explore\m10b-full-a-T8.npz")
def rms(a): return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64)**2)))
# per-layer grad errors for full layers (Wq_Q, Wd) and GDN post-core (Wout, Wd)
print("layer  type   Wq/Wout rel   Wd rel   Wg rel")
for li in range(24):
    typ = "full" if li in (3,7,11,15,19,23) else "gdn"
    if typ=="full":
        names=[f"L{li}.Wq_Q", f"L{li}.Wd", f"L{li}.Wg"]
    else:
        names=[f"L{li}.Wout", f"L{li}.Wd", f"L{li}.Wg"]
    out=[]
    for n in names:
        if f"ga_{n}" not in z: out.append("  -  "); continue
        g=z[f"ga_{n}"]; t=z[f"tg_{n}"]
        out.append(f"{np.max(np.abs(g-t))/rms(t):.2e}")
    print(f"L{li:2d} {typ}  " + "  ".join(out))
# dcore error positions: per-t max err and per-head max err for L21, L20, L0
for li in [21, 20, 0]:
    vk=z[f"dcore_vk{li}"]; tt=z[f"tg_dcore_torch{li}"]
    e=np.abs(vk-tt)
    print(f"L{li} dcore err: per-t max:", " ".join(f"{v:.1e}" for v in e.max(axis=(1,2))))
    print(f"L{li} dcore err: per-head max:", " ".join(f"{v:.1e}" for v in e.max(axis=(0,2))))
    print(f"L{li} frac |err|>rms_torch: {(e>rms(tt)).mean():.3f}  frac |err|>0.1*rms: {(e>0.1*rms(tt)).mean():.3f}")
    # where is the max?
    idx=np.unravel_index(np.argmax(e), e.shape)
    print(f"L{li} argmax err at (t,h,d)={idx} vk={vk[idx]:.3e} torch={tt[idx]:.3e}")
