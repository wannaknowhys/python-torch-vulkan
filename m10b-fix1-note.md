# M10B FIX1 note (2026-11-27, ~07:27 EST)

## Which py was the problem

`m10b-backward-complete.py` (M10B, RX 590 Vulkan backward probes) — NOT
`step7-08b-causal.py`. Step 7 was verified line by line on the host and its
P2-gate edit is a pending FEATURE (not a bug): trigger is still the old
口径 (docstring L11-14; `StateTriggeredSteerer` L272-369: warmup 32-96,
`mu_early` = mean proj steps 32-95, EMA 0.15/0.85, trigger at L19 step>=96
when EMA(h19 @ u_Astra - mu_early) <= -0.60 OR rep8 >= 0.20, hysteresis off
at EMA >= -0.25 and rep8 < 0.15). Monitor dir is ALWAYS u_Astra
(`main()` L553-554), steer vec is mode-specific; the P2 gate needs
monitor = dw_orthj[19] (already built by `load_steering_vectors`, key
`dw_orthj`), o19_win64 = 64-step causal mean of h19 @ dw_orthj[19], no
mu_early, step7/step8 sign (NOT ignition_scan_cpu.py opposite sign).
Step 7 also hard-requires P100 (`main()` L501-502: raises unless CUDA sm_60)
and saves no .npz (only .txt + summary.json) — it cannot run on CPU/Vulkan
as-is.

## Root causes (all in the PROBE, not in ggml)

Sigmoid decomposition itself is CORRECT: sig-unit manual chain div err
1.2e-07; decomp-unit 07:13 sigmoid4d dec_vs_torch 5.96e-08, l2 4.47e-08,
ssm_conv dec_vs_numpy 0.0; sig-full 07:21 PASS (fwd 1.86e-05, gs 5.66e-07,
worst grad 2.44e-04 Av, grad(B_in) 8.35e-04). The 06:53 sig-unit 0.88 was
an uncomputed node (y2 not an ancestor of the loss); the file already
adds y2 to the loss (L736-740 NOTE).

Open problems found in `probe_gdn_hybrid`:

(a) CONTAMINATED torch reference for grad(B_in) — the 58.34 error.
`Y_t.sum().backward()` (L1006) gives the correct full-layer x_t.grad.
`torch_grads` snapshots Wt grads (L1007-1008) but NOT x_t.grad. The
core-only graph then runs `(r1+mlp).sum().backward()` (L1027), and r1 =
x_t + out, so it accumulates extra grad into the SAME x_t.grad (no
zero_() in between). The probe reads x_t.grad at L1184 as the reference.
CPU-only proof (`agent-mcp/data/temp/m10b_bin_contamination_cpu.py`, venv
python, CUDA_VISIBLE_DEVICES=""):
  - after 1st backward: x_grad rms 1.512e+02, max 6.231e+02
  - after 2nd backward: rms 1.524e+02 (probe printed torch_rms 1.524e+02)
  - contamination max_abs 5.834e+01, rms 1.136e+01, argmax (0,448)
  - ratio contamination_max / reported bin_err (58.336) = 1.0000
  - the M10B agent own 07:26 diagnostics independently report err_rms
    1.136e+01 — identical. So the reported grad(B_in) error IS the
    contamination; ggml grad(B_in) is NOT proven wrong (at the argmax
    element it matches the correct 1st-backward reference to ~0.004).

(b) Wn_gdn grad read crash — FIXED BY THE IN-FLIGHT M10B AGENT at 07:21:22
(inherited into this copy): leaf is [128] (t1d fm.S), probe read it as
(fm.V_DIM,) = (2048,) -> GGML_ASSERT offset+size <= nbytes, exit
-1073740791. Current code reads each norm grad with the torch grad own
shape (L1190-1196 NOTE). gdn-hybrid 07:26 run completes, exit=0,
grad(Wn_gdn) 2.828e-04 vs rms 50.73.

(c) Absolute 1e-3 grad bar mis-scaled: calibrated for sig-full rms 5-25;
gdn-hybrid rms reaches ~150 (Aconv worst 4.639e-03, rel 3.1e-05; sig-full
worst rel ~1e-05). FIX1 adds a relative bar (rel < 1e-4) alongside the
absolute bar, with rationale in the code.

Remaining known non-bugs: conv_orig_err 1.112 is a READ artifact (raw
ssm_conv node reads zero; its consumer conv_silu matches torch 2.38e-07;
decomposed conv_vs_torch 2.98e-07). dcore rel 5.9e-05, VJP err 8.5e-03.

## What FIX1 changes (copy only, original untouched)

File: `F:\Dev\rx590-py-explore\m10b-backward-complete-fix1.py`
(base: original 07:21:22 version, 95,062 B; copy after patch 98,155 B;
`py_compile` rc=0). Original never written by this task.
- Snapshot `x_grad_full = x_t.grad.numpy().copy()` right after the 1st
  backward; grad(B_in) compared against the snapshot; bin_rel reported.
- worst_rel tracked per grad; verdict gate adds `or worst_rel < 1e-4` /
  `or bin_rel < 1e-4`; both rels printed and written to json.
- OUT_DIR isolated to `m10b-fix1/` so runs never clobber the agent files.
- Patch scripts: `agent-mcp/data/temp/m10b_fix1_patch2.py` (+fix_patch3.py
  for the 19-vs-20-space indent fix) and CPU repro
  `agent-mcp/data/temp/m10b_bin_contamination_cpu.py`.

## Verification status (07:27 EST)

- CPU proof of (a): DONE, numbers above (ratio 1.0000).
- 590 probes from the fix1 copy: NOT RUN YET. The M10B agent is iterating
  every ~2 min (file rewrites 07:18:40, 07:21:22, 07:26:06; probe runs
  07:18:46, 07:19:51, 07:21:27, 07:26:11) and P100 is busy with
  `bp_decode_coding.py --kept kept_A.json --K 128` (since 07:19:13).
  Do NOT run concurrently with the agent; run when the 590 is quiet:
  `python m10b-backward-complete-fix1.py --probe sig-unit` then
  `--probe sig-full` then `--probe gdn-hybrid` (each its own subprocess;
  outputs land in `m10b-fix1/`). Expected after fix: sig-unit PASS,
  sig-full PASS, gdn-hybrid grad(B_in) ~1e-03 scale and PASS on the
  scale-aware gate (worst Aconv ~4.6e-03 abs / ~3e-05 rel).
- sig-full already PASS on the ORIGINAL (agent run 07:21:27, same numbers).

## Torch-Vulkan side: does it have the equivalent?

NO, on all counts (grep, file:line):
- `step3-golden-decode-vk.py:107` / `step3-edited-decode-vk.py:110`:
  fused `ggml_sigmoid(ctx, G2)` forward only; no decomposition, no
  trigger, no steering, no o19/dw_orthj.
- `full-model-vk.py:149,430,483`: `ggml_sigmoid` bindings + fused forward
  (full layer L430, GDN beta L483); `torch.sigmoid` only in CPU reference
  code (L316, L368). No decomposition, no trigger/steering.
- `custom_op_mm_vk.py:211,245`: only `probe_vk::mm` custom_op +
  `register_autograd` for mm. No sigmoid, no trigger/steering.
So the M10B sigmoid-decomposition bug cannot exist there (there is no
decomposition to be wrong), and the step7 trigger/steering logic has no
Vulkan equivalent yet — porting P2-gated steering to the 590 decode graph
would need new graph surgery (steering add-node + per-step hidden readout).

## Item 1 (GRPO offline recompute) on CPU / Vulkan?

`step8-p2p3-grpo-edit.py` is hardcoded CUDA: `.cuda()` L214-215, 220,
263-270, 285, 372, 436-437, 455, 465-466; `device_map="cuda"` L234-237.
- CPU: feasible with a small device-variable refactor (replace .cuda()
  with a device flag, load model on CPU). Cost estimate (labelled
  estimate): P100 took 137.5 s for 240 prefills; CPU FP32 prefill measured
  ~0.884 s/prompt at 128 tokens, so full rollouts are order ~30 min.
- Vulkan/590: NOT with step8 as-is — it is transformers torch code with
  no Vulkan path. A 590 run would need a new ggml prefill script that
  dumps per-step L15/L19 hidden states. Not recommended; CPU refactor is
  the cheap path while P100 is busy.
