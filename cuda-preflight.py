"""Preflight for the CUDA three-way control (P100).

Checks, on the Windows host venv python:
  1. torch.device("cuda") context redirects factory tensors to CUDA
     (torch.zeros / torch.tensor / torch.arange), while torch.from_numpy
     stays on CPU (so the full-model-vk.py reference code runs on CUDA
     unchanged once weights are moved explicitly).
  2. full-model-vk.py imports cleanly as a module (no GgmlVk init, no main).
  3. diag-336-full-logits.npz keys/shapes/dtypes (needed by the compare step).
  4. golden prompt ids agree with the diag npz ids.
Prints PREFLIGHT_OK at the end. Read-only; writes nothing.
"""
import config  # local paths (see config.py)
import importlib.util
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = config.WORK_DIR


def main():
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    with torch.device("cuda"):
        a = torch.zeros(3)
        b = torch.tensor([1, 2, 3])
        c = torch.arange(4, dtype=torch.float64)
        d = torch.ones(2, 2, dtype=torch.bool)
    print("in-context devices:", a.device, b.device, c.device, d.device)
    assert str(a.device) == "cuda:0" and str(b.device) == "cuda:0"
    assert str(c.device) == "cuda:0" and str(d.device) == "cuda:0"
    e = torch.from_numpy(np.zeros(3, dtype=np.float32))
    print("from_numpy device (expect cpu):", e.device)
    assert str(e.device) == "cpu"

    spec = importlib.util.spec_from_file_location(
        "fm", os.path.join(HERE, "full-model-vk.py"))
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    print("fm MODEL_DIR:", fm.MODEL_DIR, "SAMPLED:", fm.SAMPLED,
          "TOL_MODEL:", fm.TOL_MODEL, "VOCAB:", fm.VOCAB)

    import json
    with open(os.path.join(EXP, "golden_prompt_ids.json"),
              encoding="utf-8") as f:
        golden = json.load(f)
    print("golden ids len:", len(golden["input_ids"]),
          "first:", golden["input_ids"][:4],
          "last:", golden["input_ids"][-4:])

    z = np.load(os.path.join(EXP, "diag-336-full-logits.npz"))
    for k in z.files:
        print("diag key:", k, tuple(z[k].shape), z[k].dtype)
    dids = z["ids"] if "ids" in z.files else None
    if dids is not None:
        same = [int(x) for x in dids] == [int(x) for x in golden["input_ids"]]
        print("diag ids == golden ids:", same,
              "first:", dids[:4].tolist(), "last:", dids[-4:].tolist())
    print("PREFLIGHT_OK")


if __name__ == "__main__":
    main()
