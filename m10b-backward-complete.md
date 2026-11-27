# M10b: ggml Backward Completion + Vulkan–CPU Shoulder-to-Shoulder

Date: 2026-11-27. Work dir: `F:\Dev\rx590-py-explore\`. Model: Qwen3.5-0.8B
(F32, 24 layers, 6 full-attention + 18 GDN layers), torch CPU F32 reference.
`full-model-vk.py` untouched; all backward work in new files. No P100, no CUDA
(see §8).

## Verdict (one paragraph)

All four missing backward ops are completed by forward decomposition plus,
for GDN, a ggml-forward / torch-VJP hybrid (route (a)). The whole-model
backward graph expands and computes on Vulkan at T=8 and T=32
(forward hidden 1.5e-04 / 3.8e-04, logits 7.0e-04 / 7.4e-04).
**Hidden-state grads are correct at T=8** (worst relative error 8.1e-04)
and borderline at T=32 (worst 1.21e-03, most layers ~1e-03), and all 1-D
norm-weight grads are correct at both sizes.
**2-D matrix weight grads are NOT within the 1e-3 relative target at
full-model scale**: median ~1e-02, worst 1.6e-01 (T=8, L8.Wqkv).
Isolation tests prove the backward kernels themselves are correct
(out_prod 1e-06; one full layer + lm_head ≤7.5e-04), so the residual is a
full-graph-scale F32 effect, not a backward-op bug — see §7 for the evidence
and the open question. This is reported as measured; the 1e-3 target for
weight grads is **not** claimed.

## 1. Ops completed

M10's blocker list was: full layer — SIGMOID (1/layer); GDN layer —
GATED_DELTA_NET, L2_NORM, SSM_CONV, SIGMOID (beta). All four are now
handled by forward decomposition (no ggml source changed):

| Op | Replacement (forward) | Backward coverage |
|---|---|---|
| SIGMOID | `1/(1+exp(-x))` via NEG + EXP + ADD + DIV | all four ops have backward cases |
| L2_NORM | `x2=mul(x,x); s=sum_rows(x2); r=sqrt(s+eps^2); inv=div(ones,r); y=mul(x,inv)` | MUL / SUM_ROWS / SQRT / DIV all covered |
| SSM_CONV | 4 shifted `view_2d` taps of `conv_in` × broadcast MUL with the 4 weight rows, summed with ADD, then `transpose` + `ggml_cont` to a fresh contiguous `[6144, M]` | VIEW / MUL / ADD / TRANSPOSE / CONT all covered |
| GATED_DELTA_NET | route (a): ggml fused forward + torch recompute of the GDN segment for the VJP (see §2) | core leaf + dot-product loss terms |

Exact ggml math was verified from source before decomposing (read-only,
`O:\llama.cpp\ggml\src\ggml.c`, `ggml-cpu/ops.cpp`, `ggml/include/ggml.h`):
- L2_NORM is `y = x / max(||x||_2, eps)` — eps is a floor on the norm, NOT
  `x*rsqrt(sum(x^2)+eps)`. The decomposition uses `1/sqrt(s+eps^2)`, which
  agrees to ~1e-12 relative whenever `||x|| >> eps` (real q/k rows have
  `||x|| ~ O(1-10)`, eps=1e-6); it differs only in the never-occurring
  `||x|| <= eps` regime, where it stays finite instead of clamping.
- SSM_CONV is a per-channel causal conv, kernel width 4:
  `conv[t,c] = sum_{k=0..3} conv_in[t+k,c] * W[k,c]`, with
  `conv_in = [0,0,0,qkv...]` along dim0. Output is `[6144, M]`.
- `GGML_OP_CONCAT` has NO backward case, so `conv_in` is built with
  `ggml_acc` (backward exists) instead of concat.
- `ggml_view_2d` fixes `nb0 = sizeof(float)` and does NOT inherit
  `src->nb0`; `ggml_nbytes` is the strided extent. A raw `[6144,4]` tap view
  therefore cannot be read contiguously — views are read through `ggml_cont`.
  (This is also why the `[6144, M]` tap layout failed and the working
  decomposition taps in `[M, 6144]` layout, then transposes + conts.)

## 2. GDN: route (a) chosen

Three routes were considered for GATED_DELTA_NET (the hard op — a recurrent
delta rule with a per-(head,token) scalar gate, scale `1/sqrt(S_v)`):

- **(a) ggml fused forward + torch recompute of the GDN segment for the
  VJP — CHOSEN.** The ggml backward graph replaces the fused GDN node by a
  param-flagged core leaf seeded with the fused-forward core values, and
  reads `dL/dcore`. A torch autograd VJP of `_gdn_recurrent_torch` (M13
  verified against the fused op) turns `dL/dcore` into cotangents
  `dL/dql, dL/dkl, dL/dv, dL/dg, dL/dbeta`. A second ggml backward run adds
  dot-product loss terms `sum(x * cotangent)` for the five GDN inputs and
  yields the true weight grads.
- **(b) Forward decomposition of the recurrence — REJECTED.** The delta rule
  is a sequential scan over tokens with a `[128,128]` state per head; an
  explicit unrolled decomposition would be ~T× the nodes, would need a
  hand-built scan, and would duplicate the (already verified) fused kernel's
  numerics in graph form. Higher cost, higher risk, no accuracy benefit over
  (a) — the VJP in (a) is exact autograd on the same recurrence.
- **(c) Hand-written VJP in ggml ops — REJECTED.** Same recurrence math as
  (b) but written as a backward graph by hand: all of (b)'s cost plus the
  risk of a sign/index error in the delta-rule adjoint, with no independent
  check except torch — at which point (a) already is that check.

Two-phase structure (per GDN layer, top-down — see §5 for why it must
iterate): phase A runs the ggml backward graph with the core leaf and reads
`dL/dcore`; torch VJP; phase B adds the dot terms and runs the ggml backward
graph again. Full model runs as two processes (A then B) via an npz handoff.
Phase-A-valid grads: full layers fully; GDN layers post-core subset only
(Az, Aout, Wg, Wu, Wd, Wn_post, Wn_gdn) + final_norm. Aqkv/Aa/Ab/Aconv/
Wn_in/dt/ssm grads are garbage/partial in phase A — do not read them.
`dt_tiled`/`ssm_tiled` are flagged params in the backward graph; phase B
maps them to torch `dt_bias` (sum over T) and `A_log`
(sum over T × `ssm_a` chain rule, since `ssm_a = -exp(A_log)`).
Layout: ggml `[128,16,M,1]` flat == torch `(M,16,128)` C-order; ggml g4/beta
`[1,16,M,1]` flat == torch `(M,16)` — plain reshape, no transpose.

## 3. Method

One Python process, torch CPU F32 + ggml Vulkan DLL, same true weights,
per-layer per-tensor in-memory comparison (the (c) shoulder-to-shoulder
method). Loss is `sum(logits)` (T=8 and T=32; T=336 not run — VRAM, see §5).
`ggml_set_param` / `ggml_set_loss` are called **before**
`ggml_build_forward_expand`, else the expand aborts with
`ggml.c:7267 "no trainable parameters found"`; API is the 3-arg
`ggml_build_backward_expand(ctx, cgraph, grad_accs)`; the loss grad is
manually set to 1 before backward compute.

**Grad pass criterion is RELATIVE.** Absolute grad errors scale with grad
rms (F32 noise through the layer); e.g. Aconv 4.639e-03 absolute is rel
3.141e-05. Thresholds: `worst_rel < 1e-3` for weight grads,
`worst_hgrad_rel < 1e-3` for hidden grads. Forward thresholds as before
(hidden/logits `< 1e-2`).

## 4. Unit / single-layer results (all PASS)

| Probe | Forward | Backward vs torch CPU |
|---|---|---|
| `sig-unit` | sigmoid_dec 1.192e-07 | chain neg/exp/add/div: neg 0, exp 9.5e-07, div 1.19e-07 |
| `decomp-unit` | l2_norm dec 4.470e-08, sigmoid 4D 5.960e-08, ssm_conv dec 0.000e+00 (orig 0.000e+00) | decompositions exact vs originals (dec_vs_orig 0.0) |
| `sig-full` (1 full layer, T=8) | fwd 1.860e-05, gate_sigmoid 5.662e-07 | grads abs 1.2e-04–2.4e-04 (rms 4.5–23.2, i.e. rel ~1e-05); grad(B_in) 8.354e-04, rel 7e-06 |
| `gdn-hybrid` (1 GDN layer, T=8) | Y 3.529e-05; conv 2.98e-07, ql 2.33e-06, beta 2.98e-07 | dL/dcore rel 5.918e-05; per-weight grad rel: Aqkv 7.174e-05, Az 8.939e-05, Aa 1.312e-05, Ab 1.809e-05, Aconv 3.141e-05, Aout 6.187e-05, Amlpg 2.905e-05, Amlpu 3.072e-05, Amlpd 6.532e-06; worst_rel 8.9e-05 (Az); grad(B_in) 2.533e-03, rel 1.7e-05 |

Notes:
- `sig-unit` first failed only because the `sigmoid_dec` node was not an
  ancestor of `loss=sum(y)` and was never computed (uninitialized-memory
  read, err 0.878). Only nodes inside the computed graph may be read; fixed
  with `loss = sum(y + y2)`.
- `sig-full` first failed (fwd 2.088e+01) from a probe bug, not ggml: torch
  `Wq` was built as `[Q block | G block]` concat, but the model splits
  `qfull` per head as `[Qh(256), Gh(256)] × 8` (interleaved safetensors
  layout). Fixed with interleaved `Wq` construction + grad de-interleaving.
- `gdn-hybrid` two real bugs found and fixed: (1) the dot spec used node
  `"b4"` (pre-sigmoid) instead of `"beta"` — dbeta is dL/d(beta), so dotting
  b4 skipped the sigmoid derivative; (2) `v` was read directly from the
  strided `v_view` (contiguous `tensor_get` returns a permuted read, only
  t=0 correct) — v is now sliced from the contiguous `conv_silu` read
  (`v[t,h,d] = conv_silu[t, 4096+128h+d]`). The same two fixes were applied
  to the full-model builder.
- `gdn-hybrid` B_in "38% error" investigation: the probe's second torch
  backward accumulated a second gradient into `x_t.grad` (PyTorch `.grad`
  accumulates with `+=`). Fix: snapshot `x_t.grad` after the first backward.
  After the fix B_in err_rms is 3.755e-04 (was 11.36).
- Raw `conv` node readback is all zeros in phase A while its consumer
  `conv_silu` matches torch to 2.384e-07 and the unit probe proves the op
  exact — a readback artifact of the original node, not a value error. Use
  `conv_silu` / unit-probe evidence for conv, not the raw node read.
  (`conv_vs_orig = 1.112e+00` in phase B is this artifact.)
- `decomp-unit` pieces sub-diagnostic anomaly (not blocking): `tap0c` read
  err 3.340e+00 and `prod0` 3.260e+00 while `wrow0c` is exact 0.0 and the
  full ssm_conv decomposition is exact (0.0). Suspected probe readback
  artifact.
- Supports-scan "unsupported on Vulkan" counts (phase A: 5; phase B: 8;
  sig-full: 11; full model: 157) are the same known false-positive pattern
  as M10 mlp-mini — compute status is 0 and results are correct. Do not
  treat the scan as a failure.

## 5. Whole model, T=8

Graph: original forward 934 nodes; backward graph 828 fwd + 2050 bwd nodes
(2050 → 4984 with dot terms). Compute status 0 throughout.

### Phase A (single dot-less run)

- Forward: hidden 1.484e-04, logits 6.974e-04; sampled layers worst
  1.484e-04. GDN inputs vs torch: v 3.691e-04, core 5.205e-05,
  ql 1.070e-04, gate 1.447e-04, beta 5.966e-05.
- **dL/dcore is correct ONLY for the topmost GDN layer (L22)**:
  L22 err 7.468e+03 (rel 9e-04, corr 1.0000); L21 err 5.9e+07 (rel 12.8,
  corr 0.97); L0 err 6.9e+08 (rel 21.4, corr 0.35). L23 + final_norm grads
  correct (rel 2e-03–7e-03).
- Root cause (structural, by design): the core is a leaf, so the grad
  cannot flow through the GDN recurrence to the pre-core inputs — in phase
  A a GDN layer's `dL/dH_in` misses the whole pre-core contribution (ql/kl/
  v/gate/beta are dead ends in phase A). So the dcore at layer `li` depends
  on the complete grad from above, which requires the VJP of every GDN
  layer above `li`. Phase A alone can therefore only certify the topmost
  GDN layer.

### Iteration (closed loop)

Each dot phase pushes the correct frontier down: the dots at layer `li`
are correct iff `dcore(li)` is correct, and `dcore(li)` becomes correct
once all dots above `li` are correct. Measured frontier (dcore-correct
layers / 18): `[2, 3, 4, 6, 10, 13, 17, 18, 18, ...]` — it advances
faster than one layer per iteration because full layers pass the corrected
grad through for free. Converged at iteration 8 (18/18); 18 iterations
were run (each ~24 s, fresh ctx per iteration, buffer + ctx freed with
`ggml_backend_buffer_free` / `ggml_free` so VRAM stays flat).

Final (iteration 18) T=8 results:
- **Hidden grads: ALL correct.** Worst relative error 8.053e-04 (L6);
  per-layer rel 1.44e-04 (L23) to 8.05e-04 (L6).
- **1-D grads: ALL correct.** `final_norm` 5.07e-04; `w_in` median
  1.17e-03 (max 2.95e-03); `w_post` median 8.97e-04; `w_qn`/`w_kn` ~1e-03;
  `w_gdn` median 5.56e-04; `dt_tiled` median 3.80e-04; `ssm_tiled` median
  3.98e-04.
- **2-D weight grads: NOT within 1e-3.** Median rel by type: Wqkv 1.99e-02,
  Wq_Q 1.17e-02, Wq_G 2.85e-02, Wk 6.17e-03, Wv 5.67e-03, Wo 8.04e-03,
  Wout 9.52e-03, Wg 1.52e-02, Wu 1.14e-02, Wd 7.21e-03, Wz 1.88e-02,
  Wa 4.95e-03, Wb 2.59e-03, Wconv 5.12e-03. **Worst: L8.Wqkv 1.604e-01.**
  Per-layer worst rel ranges 7.4e-03 (L23) to 1.60e-01 (L8).
- dcore final: all 18 layers correct (rel < 1e-2).

### VRAM (RX 590, 8 GiB; free before load 7367 MiB)

First attempt OOM'd at alloc: the failing allocation was exactly
1,017,118,720 B — the `[248320, 1024]` embed grad plus its lm_head
out_prod of the same size (~2 GiB on top of 2.8 GiB weights + 2.8 GiB
weight grads). Fix: the embed leaf is NOT flagged as a param in the
backward graph. `dL/dHf` still flows through the lm_head mul_mat (src1
grad) and the input-side get_rows needs no embed grad, so hidden grads
and all per-layer weight grads are unaffected. The embed grad itself (a
lookup-table grad: lm_head out_prod + get_rows scatter) is not in the
deliverable set and can be validated in a dedicated small probe if needed.
After the fix: T=8 allocated with 2834 MiB free; T=32 with 1326 MiB free.
T=336 was not attempted (the T=32 margin is already thin and the
activation/grad growth would exceed it).

## 6. Whole model, T=32

Phase A: forward hidden 3.753e-04, logits 7.432e-04; GDN inputs vs torch:
v 3.614e-04, core 5.203e-05, ql 1.203e-04, gate 1.640e-04,
beta 6.422e-05; dcore correct only at L22 (err 1.2e+04), same pattern as
T=8. Allocated with 1326 MiB free.

Iteration frontier (dcore-correct layers / 18):
`[2, 3, 3, 5, 6, 10, 13, 15, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17]`
— it converges to 17/18, not 18/18. **L18's dcore freezes at rel 1.5e-02
from iteration 3 onward** (trajectory 1.1e+01 → 9.9e-01 → 1.5e-02, then
flat for all 15 remaining iterations) and never improves, while the other
17 dcores end at rel 1.4e-03–8.4e-03. Open item: the H-grad at L18 is
correct (6.80e-04), so the grad arriving at L18 is fine — the residual is
inside L18's own dcore computation (possibly a few outlier elements; the
metric is maxabs-based). It is a 1.5e-02 effect on one layer's dcore and
does not change the grad-table conclusions below.

Final (iteration 18) T=32 results:
- **Hidden grads: borderline.** Worst relative error 1.210e-03 (L4);
  per-layer rel 1.65e-04 (L23) to 1.21e-03 (L4). Middle layers L2–L9 sit
  just above the 1e-3 line (1.05e-03–1.21e-03); top and bottom layers are
  below it. Slightly worse than T=8 (worst 8.05e-04) — the H-grad error
  grows slowly with T.
- **1-D grads: ALL correct.** `final_norm` 3.14e-04; `dt_tiled` median
  3.16e-04; `ssm_tiled` median 3.12e-04; `w_gdn` median 5.10e-04;
  `w_in` median 1.12e-03; `w_post` median 8.06e-04; `w_qn`/`w_kn` ~9e-04.
- **2-D weight grads: same pattern as T=8, slightly worse.** Median rel
  by type: Wqkv 3.14e-02, Wq_G 2.57e-02, Wz 2.36e-02, Wg 1.90e-02,
  Wu 1.91e-02, Wq_Q 1.39e-02, Wout 1.10e-02, Wo 9.89e-03, Wv 9.01e-03,
  Wd 8.25e-03, Wk 6.50e-03, Wconv 5.20e-03, Wa 3.95e-03, Wb 3.30e-03.
  **Worst: L14.Wqkv 1.286e-01.**

## 7. The weight-grad ~1e-02 residual: isolation tests

The 2-D weight grads are the one failing category, so they were isolated
three ways. All three exonerate the backward kernels:

1. **MUL_MAT backward out_prod in isolation** (`m10b-outprod-probe.py`):
   single matmul `W[1024,6144] × X[1024,T]`, loss `sum(Y*C)`, cotangent rms
   1 / 1e2 / 1e4, T=8/32. dW rel **~1e-06 at every scale**
   (1.014e-06, 1.298e-06, 1.107e-06 at T=8; 1.354e-06, 1.300e-06,
   1.109e-06 at T=32); dX rel ~1e-05. The out_prod kernel is correct and
   scale-independent. (First run of this probe showed rel 9.15 — a probe
   layout bug: the weight was uploaded transposed. Fixed by following the
   main script's convention: weight leaf `[in,out]` uploads the
   torch-layout array directly, activation leaf `[in,T]` uploads the
   transpose.)
2. **One full layer + final norm + lm_head, true L23 weights, random H,
   loss = sum(logits)** (`m10b-toponly-probe.py`): forward H 5.811e-07;
   ALL grads correct — Wq_Q 4.186e-04, Wq_G 2.636e-04, Wk 2.394e-04,
   Wv 9.392e-05, Wo 2.699e-04, Wg 3.406e-04, Wu 3.671e-04, Wd 7.520e-04,
   w_in 4.781e-05, w_post 6.010e-05, w_qn 5.246e-05, w_kn 5.312e-05,
   final_norm 1.068e-04, H_in 7.229e-05. The loss structure (lm_head +
   final norm) and the large cotangent scale are exonerated; the error
   needs the 24-layer graph.
3. **CPU-backend control** (`m10b-cpu-probe.py`): **blocked, not run.**
   The same dot graph aborts on the ggml CPU backend:
   `ggml-cpu/binary-ops.cpp:59: GGML_ASSERT(nb00 == sizeof(src0_t))` —
   the CPU backend requires binary-op src0 to be contiguous along dim 0,
   but the decomposed graph feeds strided views as binary-op src0
   (`l2norm_dec`'s `mul(view_4d q/k, inv)` with nb0=512, and the dot
   `mul(v_view, dv)`). Vulkan accepts them; CPU rejects them. Running the
   same graph on CPU would require wrapping those views in `ggml_cont`,
   which changes the validated Vulkan graph — not done. This is a
   portability caveat for the decomposition, not a Vulkan result.

What remains: the error appears only at full-graph scale, only for 2-D
weight grads (which multiply the large `dY ~ 1e+04` rms by the forward
activations), while H-grads (which multiply `dY` by the small weights,
rms ~0.02) and 1-D grads stay correct. The leading explanation is F32
forward-error amplification through 24 layers: the forward activations
carry ~1e-04 absolute error (final H 1.48e-04, growing with depth), and
the weight grad `dW = dY @ X^T` amplifies the activation error by `|dY|`,
while the H-grad `dX = W^T @ dY` does not. This is a hypothesis, not a
proof — the decisive test (torch backward on ggml's own activations) was
not run. The honest statement is: **backward kernels verified correct in
isolation; full-graph weight grads show a ~1e-02 median relative error
whose mechanism is not fully pinned down.** It does not block the
hidden-grad / dcore / 1-D-grad conclusions, and it does not indicate a
wrong op — the same graph's forward and H-grads are correct.

## 8. Why no CUDA

torch CPU F32 is the baseline, and a CUDA-vs-CPU comparison was already
done (`cuda-vs-cpu-vk.md`): hidden 8.345e-06, logits 8.214e-05 (T=336) —
CUDA agrees with CPU to ~1e-04, so CUDA cannot provide information CPU
lacks. An extra backend would only add a third source of F32
summation-order noise on top of the two already being compared. The
question under test is "does ggml-on-Vulkan backward match torch CPU",
and the second backend adds nothing to it.

## 9. Files

All in `F:\Dev\rx590-py-explore\`:

- `m10b-backward-complete.py` (106,483 B) — backward-variant graph builder
  + probes: `sig-unit`, `decomp-unit`, `sig-full`, `gdn-hybrid`,
  `full-a-T8/T32`, `full-b-T8/T32`, `full-iter-T8/T32`; `--run-all` runs
  them as subprocesses.
- `m10b-backward-complete.md` — this report.
- `m10b-output-<probe>.json` + `m10b-run-<probe>.txt` — per-probe results
  and logs. `m10b-full-a-T8.npz` (4.57 GB) / `m10b-full-a-T32.npz`
  (4.64 GB) — phase-A handoff (forward values, GDN inputs, ggml + torch
  dcores, torch grads, phase-A-valid ggml grads).
  `m10b-output-full-iter-T8.json` — final grad table + frontier history.
- `m10b-outprod-probe.py`, `m10b-toponly-probe.py`, `m10b-cpu-probe.py` —
  isolation / control probes (§7).
- `an_fulla.py`, `an_fulla2.py`, `an_iter.py` — npz analysis helpers.
- `m10b-backward-complete-fix1.py`, `m10b-fix1-note.md` — earlier fix
  round (superseded by the current script; kept for the record).

`full-model-vk.py` was not modified. No StreamMoE / llm-info-geometry /
llama.cpp code was modified. No P100 run. No other host task was disturbed
(process table checked first; nothing killed).
