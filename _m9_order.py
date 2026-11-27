# _m9_order.py -- discriminate the seq-128 slowdown: bind 8, 32, 128 in one
# process (all alive, like the full run) and time each; then close 8/32 and
# re-time 128. Run: python -u _m9_order.py
import config  # local paths (see config.py)
import importlib.util
import statistics
import time

import numpy as np
import torch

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


def time_res(res, M):
    med, ts = timed(lambda: res.run(
        rng.standard_normal((M, 1024)).astype(np.float32) * 0.1))
    print(f"[order] M={M} median_ms={med:.2f} min={min(ts):.2f} max={max(ts):.2f}",
          flush=True)
    return med


r8 = lf.ResidentLayer(vk, W, qnorm_1d=True)
r8.bind(8)
time_res(r8, 8)
r32 = lf.ResidentLayer(vk, W, qnorm_1d=True)
r32.bind(32)
time_res(r32, 32)
r128 = lf.ResidentLayer(vk, W, qnorm_1d=True)
r128.bind(128)
time_res(r128, 128)
print("[order] re-time 8 and 32 with 128 alive", flush=True)
time_res(r8, 8)
time_res(r32, 32)
print("[order] close 8/32, re-time 128 alone", flush=True)
r8.close()
r32.close()
time_res(r128, 128)
r128.close()
print("ORDER_DONE", flush=True)
