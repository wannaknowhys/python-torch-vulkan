import json
import numpy as np
d=json.load(open(r"F:\Dev\rx590-py-explore\m10b-output-full-iter-T32.json"))
z=np.load(r"F:\Dev\rx590-py-explore\m10b-full-a-T32.npz")
def rms(a): return float(np.sqrt(np.mean(np.asarray(a,dtype=np.float64)**2)))
print("worst_grad_rel", d["worst_grad_rel"], d["worst_grad_rel_name"])
print("worst_hgrad_rel", d["worst_hgrad_rel"], "L"+str(d["worst_hgrad_rel_name"]))
print("frontier", d["frontier_hist"])
# which dcore is stuck? final dcore rel per layer
print("final dcore rel per layer:")
for li, e in sorted(d["dcore_errs"].items(), key=lambda kv: int(kv[0])):
    li=int(li); print(f"  L{li:2d} err={e:.3e} rel={e/rms(z[f'tg_dcore_torch{li}']):.3e}")
# dcore rel history for the stuck layer(s): track across iterations
hist=d["dcore_hist"]
print("dcore rel trajectory (layers that were still >1e-2 at it=18):")
for li in sorted(hist[-1], key=lambda k: int(k)):
    rels=[h[li]/rms(z[f'tg_dcore_torch{int(li)}']) for h in hist]
    if rels[-1] > 1e-2:
        print(f"  L{li}: " + " ".join(f"{r:.1e}" for r in rels))
# per-type median rel
from collections import defaultdict
byt=defaultdict(list)
for k,v in d["grad_rel_rows"].items():
    if v is None: continue
    byt[k.split(".")[1] if "." in k else k].append(v)
for typ in sorted(byt):
    vs=sorted(byt[typ]); print(f"{typ:>10}: n={len(vs)} median={vs[len(vs)//2]:.2e} max={vs[-1]:.2e}")
print("hgrad rel per layer:")
for li in range(24):
    print(f"  L{li:2d} {d['hgrad_errs'][str(li)]/rms(z[f'tg_Hgrad{li}']):.2e}")
print("fwd: H", z["fwd_h_err"], "logits", z["fwd_l_err"])
