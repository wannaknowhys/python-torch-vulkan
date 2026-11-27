# Fix: ggml_cont Qp/Kp before S — verification (2026-11-27)

## Fix

Diagnosis (c) (`layerwise-diag.md`, PROGRESS.md §15) located the error in
full-attention `S = mul_mat(Kp, Qp)`: `Qp`/`Kp` are `ggml_permute` views
(non-contiguous, `nb1=8192`), and ggml-vulkan's generic mul_mat path
(`ggml_vk_mul_mat_q_f16`, `ggml-vulkan.cpp:9165, 9206–9252`) downcasts
non-contiguous F32 inputs to FP16 before multiplying, injecting 0.24–0.31
raw error into S.

Change (identical 5-line insert, one site per file — `patch_cont_fix.py`
records it and asserts exactly 1 match per file):

```python
Qp = b.ggml_permute(ctx, Qr, 0, 2, 1, 3)   # (256, M, 8)
Kp = b.ggml_permute(ctx, Kr, 0, 2, 1, 3)   # (256, M, 2)
Vp = b.ggml_permute(ctx, V3, 0, 2, 1, 3)   # (256, M, 2)
# FIX 2026-11-27 (diag (c)): make Qp/Kp contiguous before S.
# ggml-vulkan mul_mat_q_f16 downcasts non-contiguous F32 inputs to
# FP16 first (S raw error 0.24-0.31); same ggml_cont practice as v_cont.
Qp = b.ggml_cont(ctx, Qp)
Kp = b.ggml_cont(ctx, Kp)
S = b.ggml_mul_mat(ctx, Kp, Qp)
```

Files patched:

| file | site | role |
|---|---|---|
| `full-model-vk.py:419-423` | `layer_graph_nodes` | shared builder; used by `ResidentFullModel` whole graph AND by `shoulder2shoulder-vk.py` via `fm` — one edit fixes both |
| `layer-forward-vk.py:515-519` | single-layer builder | M9 standalone script, same duplicated construction |
| `attention-rope-vk.py:352-356` | attention builder | M8 standalone script, same duplicated construction |

Nothing else changed: no weights, no RoPE, no GDN, no other op.
`ggml_cont` call form matches the existing `v_cont` line
(`Vt = b.ggml_cont(ctx, b.ggml_transpose(ctx, Vp))`).

## Verification protocol

Same as Step 2 / (c): torch CPU F32 ref, `default_rng(1234)` token
sequence, T=8/32 random ids + T=336 golden prompt. Two independent runs:

1. Shoulder-to-shoulder (`shoulder2shoulder-vk.py` → `fix-s2s-output2.txt`,
   `SHOULDER_DONE`, 61.7 s): isolation + 24-layer cumulative chain +
   single-op probes + whole graph, all in memory.
2. Whole-model Step-2 rerun (`full-model-vk.py` → `fix-full-model-output.txt`,
   `ALL_PASS=True`): T=8/32/336 hidden/logits, Top-1/Top-5, sampled layers,
   swap rerun, timing.

The two runs agree exactly on T=336 whole-graph numbers (hidden 3.395e-04,
logits 2.135e-03), and the shoulder npz cross-check confirms
(`whole_hidden_max=[0.00033951]`, `whole_logits_max=[0.00213528]`).

## Results — before vs after (max_abs, torch CPU F32 ref)

### Whole graph (Step-2 protocol, tol 1e-2)

| T | hidden pre → post | logits pre → post | Top-1 agree | Top-5 |
|---|---|---|---|---|
| 8 | 8.06e-04 → 1.726e-04 (4.7x) | 2.21e-03 → 1.352e-03 (1.6x) | 1.0000 | 5/5 |
| 32 | 1.36e-03 → 7.365e-04 (1.8x) | 4.77e-03 → 1.927e-03 (2.5x) | 1.0000 | 5/5 |
| 336 | 3.21e-03 → 3.395e-04 (9.4x) | 1.38e-02 → 2.135e-03 (6.5x) | 1.0000 | 5/5 |

**T=336 logits now passes tol 1e-2 with 4.7x margin** (was 38% over).
Sampled layers L3–L23 all pass at all sizes; swap rerun diff 0.0 at all
sizes. Last-position Top-1 unchanged: 198 / 220 / 271.

### Per-layer isolation (T=336, shoulder P2)

- Full layers iso_out: 2.0e-04–1.49e-03 → **1.7e-06–1.29e-05** (~100x).
  L23: 1.49e-03 → 1.287e-05 (116x); L3: → 2.265e-06; L7: → 1.669e-06.
- GDN layers iso_out: unchanged, 1.2e-06–5.7e-05, worst L10 5.734e-05
  (fix touches only full layers, as designed).
- Cumulative chain L23: 3.205e-03 → 3.395e-04. Biggest cumulative jump
  now L23 (+8.488e-05); isolated worst is now L10 (GDN, 5.734e-05) —
  the worst layer is no longer a full layer.
- Chain-vs-whole-graph sampled layers: all 0.0 (bit-exact).

### Timing (T=336, resident median)

560.29 ms post-fix vs 536.59 ms pre-fix (+4.4%; compute 373.22 ms vs
349.43 ms). Cost of two extra `ggml_cont` copies × 6 full layers is
~24 ms compute — negligible.

## Residual error — what is left

- T=336 whole graph: hidden 3.395e-04 / rms 1.306e-05, logits 2.135e-03 /
  rms 1.095e-04. Still ~26x CUDA-vs-CPU on logits (2.135e-03 vs
  8.214e-05) and ~41x on hidden (3.395e-04 vs 8.345e-06) — but inside
  tol 1e-2, and Top-1 agreement is 1.0000 everywhere.
- The residual is now dominated by GDN layers + RMSNorm amplification,
  not by S: GDN iso up to 5.7e-05 (L10), cumulative growth concentrates
  at L14/L18 (GDN), RMSNorm amplifies upstream error 3.7–21x/layer
  without creating it ((c) finding, unchanged).
- RoPE secondary effect (1.17e-04, (c)) was NOT re-measured separately
  post-fix: the shoulder P3 single-op probes now target the worst layer,
  which is GDN L10, so no post-fix full-layer `mm_scores` probe ran.
  The in-graph full-layer iso (≤1.3e-05) bounds the combined
  RoPE+S contribution per full layer; RoPE alone is at most ~1e-04
  scale and is not the driver. Re-measure only if the residual ever
  needs chasing.
- P3 probe artifact, not a real error: `conv: max_abs=1.122e+01` in the
  post-fix P3 GDN probes. The same layer's in-graph per-tensor `conv`
  error is 1.1e-05 (P2, real conv history), and `gdn_fused` is
  2.4e-08 — the P3 conv probe compares against a mismatched reference
  (zero conv history). Do not cite 11.22 as a model error.
- The (c) prediction "whole graph back to ~1e-04 scale" is met for
  hidden (3.4e-04) but logits sit at 2.1e-03 — one order above the
  hoped ~1e-04, because the residual is now GDN accumulation, not S.
  The fix did what it claimed (S error gone, ~100x per full layer);
  it did not make Vulkan match CUDA.

## Verdict

**PASS — Step 2 whole-model forward now passes tol 1e-2 at all sizes
(T=336 logits 2.135e-03).** The diagnosed error source is eliminated
(full-layer iso ~100x down, S no longer the worst op). Residual error
is GDN-dominated and inside tolerance; Step 3 (golden-task greedy
decode) is unblocked on accuracy grounds. No further fix attempted;
RoPE residual left for later if needed.

## Run incident (recorded, not hidden)

Each `Start-Process` background launch took ~40–46 s at the MCP client
(timed out at 45 s) and the server re-executed the launch, spawning a
second `system python (python.exe)` copy of the same script alongside the
intended venv-python process. First shoulder attempt: the two processes
shared one output file and one npz; the run stopped at P2 L21 with no
`SHOULDER_DONE` and no npz write. Duplicate killed, clean re-run
(`fix-s2s-output2.txt`, `SHOULDER_DONE`, 61.7 s) verified coherent
(single 24-layer sequence, chain-vs-whole-graph all 0.0, npz loads
cleanly). Same double-fire happened for the full-model run; the venv
run completed `ALL_PASS=True` and its numbers match the shoulder run
exactly, so the result stands. Lesson for future long runs: expect the
45 s client timeout on launches, check `Win32_Process` immediately,
and kill the `system Python` duplicate before it binds the GPU.

Pre-fix artifacts preserved: `shoulder2shoulder-pre-fix.npz`,
`shoulder2shoulder-output-pre-fix.txt`,
`full-model-prefill-336-pre-fix.npz`, `full-model-output-pre-fix.txt`.

## Files

- `fix-cont.md` (this file)
- `fix-s2s-output2.txt` / `fix-s2s-error2.txt` (shoulder verification)
- `fix-full-model-output.txt` / `fix-full-model-error.txt` (Step-2 rerun)
- `fix-s2s-output.txt` (first attempt, truncated at P2 L21 — superseded)
- `patch_cont_fix.py` (patch script, asserts 1 site per file)
- `shoulder2shoulder.npz` (post-fix; 347,509,438 B — larger than pre-fix
  224,379,564 B because worst layers are now GDN L10/L14, whose
  per-tensor dumps are wider, not because of corruption)
- `full-model-prefill-336.npz` (post-fix; 19,275,620 B)
- `full-model-vk.py`, `layer-forward-vk.py`, `attention-rope-vk.py`
  (patched, one site each)
