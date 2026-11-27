# _m9_place.py -- placement hypothesis: bind 128 FIRST, then a second 128,
# then 8/32; time each. If the 2nd 128 is slow while the 1st stays fast, the
# slowdown follows allocation order (later large buffers land somewhere slow)
# and is set at bind time. Run: python -u _m9_place.py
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


def time_res(tag, res, M):
    med, ts = timed(lambda: res.run(
        rng.standard_normal((M, 1024)).astype(np.float32) * 0.1))
    print(f"[place] {tag} M={M} median_ms={med:.2f} min={min(ts):.2f} "
          f"max={max(ts):.2f}", flush=True)
    return med


a = lf.ResidentLayer(vk, W, qnorm_1d=True)
a.bind(128)
time_res("128-first", a, 128)
b = lf.ResidentLayer(vk, W, qnorm_1d=True)
b.bind(128)
time_res("128-second", b, 128)
time_res("128-first-again", a, 128)
r8 = lf.ResidentLayer(vk, W, qnorm_1d=True)
r8.bind(8)
time_res("8-third", r8, 8)
time_res("128-first-after-8", a, 128)
time_res("128-second-after-8", b, 128)
print("PLACE_DONE", flush=True)
