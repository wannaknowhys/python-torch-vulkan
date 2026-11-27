import numpy as np
z = np.load(r"F:\Dev\rx590-py-explore\m10b-full-a-T8.npz")
def rms(a): return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64)**2)))
print("fwd: H", z["fwd_h_err"], "logits", z["fwd_l_err"])
print("layer  dcore_vk_rms  dcore_torch_rms  err  rel  corr")
for li in [0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22]:
    vk = z[f"dcore_vk{li}"]; tt = z[f"tg_dcore_torch{li}"]
    e = np.max(np.abs(vk-tt))
    print(f"L{li:2d}  {rms(vk):.3e}  {rms(tt):.3e}  {e:.3e}  {e/rms(tt):.3e}  corr={np.corrcoef(vk.ravel(), tt.ravel())[0,1]:.4f}")
print("grad_a sample (err, torch_rms, rel, corr, ggml_rms):")
for name in ["L23.Wd","L23.Wq_Q","L22.Wout","L22.Wqkv","L6.Wout","L0.Wqkv","L0.Wout","final_norm"]:
    if f"ga_{name}" not in z:
        print(name, "NOT in ga"); continue
    g = z[f"ga_{name}"]; t = z[f"tg_{name}"]
    e = np.max(np.abs(g-t))
    print(f"{name:>10}  {e:.3e}  {rms(t):.3e}  {e/rms(t):.3e}  corr={np.corrcoef(g.ravel(), t.ravel())[0,1]:.4f}  ggml_rms={rms(g):.3e}")
for li in [3,7,11,15,19,23]:
    a=z[f"sampled_vk{li}"]; b=z[f"sampled_torch{li}"]
    print(f"sampled L{li} fwd err={np.max(np.abs(a-b)):.3e}")
