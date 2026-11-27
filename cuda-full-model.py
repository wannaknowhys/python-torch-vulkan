"""CUDA three-way control: P100 forward of Qwen3.5-0.8B (F32), vs CPU ref and Vulkan.

What this is: the missing third leg of the Step-2 / diag-336 comparison.
Step 2 compared Vulkan (RX 590, ggml F32) against a torch CPU F32 reference
and found T=336 logits max_abs 1.379e-02 > tol 1e-2. The diagnosis says the
error is most likely 24-layer accumulation + F32 summation-order difference,
unproven. This run tests that story: the SAME torch reference code, executed
on CUDA (P100), same weights, same ids. If CUDA-vs-CPU lands at the same
1e-02 magnitude, the 1.38e-02 is ordinary cross-platform F32 summation noise
and (a) conditional pass gets stronger. If CUDA-vs-CPU is an order of
magnitude smaller, Vulkan has an extra error source and (c) comes first.

Method (deliberately boring, to keep the comparison clean):
  * Import full-model-vk.py as a module (importlib) and reuse its reference
    verbatim: load_all_weights (BF16->F32 numpy), torch_weights_full/gdn,
    ref_full_model / ref_layer / ref_layer0. NOTHING in that file is edited.
  * Same ids, same order as Step 2 main(): rng = np.random.default_rng(1234),
    T=8 draw first, T=32 draw second, then golden_prompt_ids.json (T=336).
  * CPU run: reference as-is on CPU (fresh recompute; T=336 is cross-checked
    in-process against diag-336-full-logits.npz ref arrays -- must be ~0).
  * CUDA run: weights moved to cuda with .to("cuda"); the reference runs
    inside `with torch.device("cuda"):` so its factory-created tensors
    (causal mask, RoPE arange, GDN state, conv1d pad) land on CUDA too.
    Same math, same op order -- only the backend kernels differ.
  * Precision lock: TF32 OFF for both matmul and cudnn, printed at start,
    so CUDA F32 is true FP32, not TF32.
  * Saves cuda-prefill.npz: per-T cuda_hidden / cuda_logits (+ cpu_hidden /
    cpu_logits for T=8/32; T=336 cpu logits are NOT duplicated -- the diag
    npz already holds them; T=336 cpu hidden is saved for the cross-check
    record). Sampled layers (L3..L23) saved for T=336, cuda + cpu.

Run: F:\\Dev\\llm-info-geometry\\.venv\\Scripts\\python.exe cuda-full-model.py
  (long: GDN recurrent loop is 18 layers x T small CUDA kernels; run in
  background, output to cuda-full-model-output.txt).
"""
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = HERE
OUT_NPZ = os.path.join(EXP, "cuda-prefill.npz")
DIAG_NPZ = os.path.join(EXP, "diag-336-full-logits.npz")
TOL = 1e-2


def smi():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,"
             "utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60)
        return r.stdout.strip()
    except Exception as e:
        return f"unavailable: {type(e).__name__}: {e}"


def stats(a, b):
    """max_abs / rms / mean_abs of a-b in float64 (same formula as check())."""
    d = a.astype(np.float64) - b.astype(np.float64)
    return (float(np.abs(d).max()), float(np.sqrt((d ** 2).mean())),
            float(np.abs(d).mean()))


def main():
    print(f"torch {torch.__version__} cuda_available="
          f"{torch.cuda.is_available()}", flush=True)
    assert torch.cuda.is_available(), "CUDA not available"
    print("device:", torch.cuda.get_device_name(0), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("allow_tf32 matmul:",
          torch.backends.cuda.matmul.allow_tf32,
          "cudnn:", torch.backends.cudnn.allow_tf32, flush=True)
    print("[nvidia-smi before]", smi(), flush=True)

    spec = importlib.util.spec_from_file_location(
        "fm", os.path.join(HERE, "full-model-vk.py"))
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)

    ALL, emb, w_final, layer_types, text_params = fm.load_all_weights()
    fm.LAYER_TYPES = layer_types
    TL_cpu = [fm.torch_weights_full(W) if t == "full_attention"
              else fm.torch_weights_gdn(W)
              for W, t in zip(ALL, layer_types)]
    emb_f = torch.from_numpy(emb)
    w_final_t = torch.from_numpy(w_final)
    TL_cuda = [{k: v.to("cuda") for k, v in Wt.items()} for Wt in TL_cpu]
    emb_c = emb_f.to("cuda")
    w_final_c = w_final_t.to("cuda")
    print(f"[cuda] weights on cuda: {torch.cuda.memory_allocated() / 1048576:.1f} "
          f"MiB allocated, {torch.cuda.memory_reserved() / 1048576:.1f} MiB "
          f"reserved", flush=True)

    with open(os.path.join(EXP, "golden_prompt_ids.json"),
              encoding="utf-8") as f:
        golden = json.load(f)
    assert len(golden["input_ids"]) == 336
    rng = np.random.default_rng(1234)
    cases = [
        (8, rng.integers(0, fm.VOCAB, size=8).tolist(), "random-ids"),
        (32, rng.integers(0, fm.VOCAB, size=32).tolist(), "random-ids"),
        (336, [int(x) for x in golden["input_ids"]], "golden-prompt"),
    ]

    save = {}
    for T, ids, tag in cases:
        t0 = time.perf_counter()
        H_ref, logits_ref, sampled_ref = fm.ref_full_model(
            ids, TL_cpu, emb_f, w_final_t)
        cpu_ms = (time.perf_counter() - t0) * 1e3
        H_ref_np = H_ref.numpy()
        logits_ref_np = logits_ref.numpy()
        print(f"[cpu-T{T}] ms={cpu_ms:.0f} last_top1="
              f"{int(logits_ref[-1].argmax())} tag={tag}", flush=True)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.device("cuda"):
            H_c, logits_c, sampled_c = fm.ref_full_model(
                ids, TL_cuda, emb_c, w_final_c)
        torch.cuda.synchronize()
        cuda_ms = (time.perf_counter() - t0) * 1e3
        H_c_np = H_c.cpu().numpy()
        logits_c_np = logits_c.cpu().numpy()
        print(f"[cuda-T{T}] ms={cuda_ms:.0f} last_top1="
              f"{int(logits_c[-1].argmax())} "
              f"mem_alloc_MiB={torch.cuda.memory_allocated() / 1048576:.0f}",
              flush=True)

        mh = stats(H_c_np, H_ref_np)
        ml = stats(logits_c_np, logits_ref_np)
        agree = float(np.mean(
            logits_c_np.argmax(axis=-1) == logits_ref_np.argmax(axis=-1)))
        top5_c = set(logits_c_np[-1].argsort()[::-1][:5].tolist())
        top5_r = set(logits_ref_np[-1].argsort()[::-1][:5].tolist())
        print(f"[cuda-vs-cpu-T{T}] hidden max_abs={mh[0]:.3e} rms={mh[1]:.3e} "
              f"mean_abs={mh[2]:.3e} | logits max_abs={ml[0]:.3e} "
              f"rms={ml[1]:.3e} mean_abs={ml[2]:.3e} | top1_agree_all="
              f"{agree:.4f} top5_overlap={len(top5_c & top5_r)}/5 "
              f"pass_hidden={mh[0] < TOL} pass_logits={ml[0] < TOL}",
              flush=True)

        save[f"cuda_hidden_T{T}"] = H_c_np
        save[f"cuda_logits_T{T}"] = logits_c_np
        save[f"ids_T{T}"] = np.array(ids, dtype=np.int32)
        if T in (8, 32):
            save[f"cpu_hidden_T{T}"] = H_ref_np
            save[f"cpu_logits_T{T}"] = logits_ref_np
        else:
            save["cpu_hidden_T336"] = H_ref_np
            save["cuda_sampled_T336"] = np.stack(
                [sampled_c[li].cpu().numpy() for li in fm.SAMPLED])
            save["cpu_sampled_T336"] = np.stack(
                [sampled_ref[li].numpy() for li in fm.SAMPLED])
            save["sampled_layers"] = np.array(fm.SAMPLED, dtype=np.int32)
            # Cross-check: fresh CPU T=336 ref vs the diag npz ref arrays.
            # Same code + same weights must reproduce Step 2's CPU ref.
            z = np.load(DIAG_NPZ)
            dh = stats(H_ref_np, z["ref_hidden"])
            dl = stats(logits_ref_np, z["ref_logits"])
            print(f"[cpu-repro-T336] vs diag npz ref: hidden max_abs="
                  f"{dh[0]:.3e} logits max_abs={dl[0]:.3e} "
                  f"(expect 0.0: same code, same weights)", flush=True)
            assert dh[0] == 0.0 and dl[0] == 0.0, \
                "CPU reference did NOT reproduce Step 2 -- STOP, do not trust"
            print("[cpu-repro-T336] EXACT match with Step 2 CPU reference",
                  flush=True)

    np.savez(OUT_NPZ, **save)
    print(f"[save] wrote {OUT_NPZ} "
          f"({os.path.getsize(OUT_NPZ)} bytes)", flush=True)
    print("[nvidia-smi after]", smi(), flush=True)
    print("CUDA_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
