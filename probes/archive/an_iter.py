import json
d=json.load(open(r"F:\Dev\rx590-py-explore\m10b-output-full-iter-T8.json"))
rel=d["grad_rel_rows"]; hg=d["hgrad_errs"]
print("worst_grad_rel", d["worst_grad_rel"], d["worst_grad_rel_name"])
print("worst_hgrad_rel", d["worst_hgrad_rel"], "L"+str(d["worst_hgrad_rel_name"]))
# group by weight type: median/max rel per type
from collections import defaultdict
byt=defaultdict(list)
for k,v in rel.items():
    if v is None: continue
    typ=k.split(".")[1] if "." in k else k
    byt[typ].append(v)
for typ in sorted(byt):
    vs=sorted(byt[typ]); print(f"{typ:>10}: n={len(vs)} median={vs[len(vs)//2]:.2e} max={vs[-1]:.2e}")
print("per-layer worst rel (GDN layers, Wqkv/Wconv/Wout/Wd):")
for li in range(24):
    ks=[k for k in rel if k.startswith(f"L{li}.")]
    if not ks: continue
    w=max(ks,key=lambda k: rel[k] or -1)
    print(f"L{li:2d} worst={rel[w]:.2e} ({w})  Wqkv/Wconv={rel.get(f'L{li}.Wqkv',rel.get(f'L{li}.Wconv','-'))}")
print("hgrad rel per layer:")
import numpy as np
z=np.load(r"F:\Dev\rx590-py-explore\m10b-full-a-T8.npz")
def rms(a): return float(np.sqrt(np.mean(np.asarray(a,dtype=np.float64)**2)))
for li in range(24):
    print(f"L{li:2d} hgrad_rel={hg[str(li)]/rms(z[f'tg_Hgrad{li}']):.2e}")
