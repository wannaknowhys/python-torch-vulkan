# _m9_place2.py -- is the slow 2nd 128 about CONCURRENT large buffers or about
# cumulative allocation order? Bind 128a (fast), CLOSE it, bind 128b: fast or
# slow? Then bind 128c while 128b is alive. Run: python -u _m9_place2.py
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
    print(f"[place2] {tag} M={M} median_ms={med:.2f} min={min(ts):.2f} "
          f"max={max(ts):.2f} free_MiB={vk.free_mib()[0]:.0f}", flush=True)
    return med


a = lf.ResidentLayer(vk, W, qnorm_1d=True)
a.bind(128)
time_res("128a-first", a, 128)
a.close()
print("[place2] closed 128a", flush=True)
b = lf.ResidentLayer(vk, W, qnorm_1d=True)
b.bind(128)
time_res("128b-after-close-a", b, 128)
c = lf.ResidentLayer(vk, W, qnorm_1d=True)
c.bind(128)
time_res("128c-while-b-alive", c, 128)
time_res("128b-again", b, 128)
print("PLACE2_DONE", flush=True)
