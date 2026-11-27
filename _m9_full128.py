# _m9_full128.py -- is the seq-128 full-layer 53ms real in isolation?
# Fresh process, only a seq-128 ResidentLayer: time it, then a second instance.
import config  # local paths (see config.py)
import importlib.util
import statistics
import time

import numpy as np

spec = importlib.util.spec_from_file_location(
    "lf", str(config.WORK_DIR / "layer-forward-vk.py"))
lf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lf)

vk = lf.GgmlVk()
W, cfg = lf.load_layer_weights()
rng = np.random.default_rng(777)


def timed(fn, n_warm=3, n_timed=10):
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), ts


M = 128
X0 = rng.standard_normal((M, 1024)).astype(np.float32) * 0.1
Wt = lf.torch_weights(W)
ref = lf.ref_layer(__import__("torch").from_numpy(X0), Wt).numpy()
for tag in ("inst1", "inst2"):
    res = lf.ResidentLayer(vk, W, qnorm_1d=True)
    res.bind(M)
    out = res.run(X0)
    d = float(np.abs(out.astype(np.float64) - ref.astype(np.float64)).max())
    med, ts = timed(lambda: res.run(
        rng.standard_normal((M, 1024)).astype(np.float32) * 0.1))
    print(f"[full128-{tag}] max_abs={d:.3e} median_ms={med:.2f} "
          f"min_ms={min(ts):.2f} max_ms={max(ts):.2f}", flush=True)
    res.close()
print("FULL128_DONE", flush=True)
