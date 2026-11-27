# Gated steering on the RX 590 — build note (2026-11-27)

Step 2 (online closed loop) + P3 (exit / re-arm) ported to the 590 decode
graph. Code only; **untested** — no 590 run, no model run. Written while
fix1 probes were running on the 590.

## Settled formula (from step7-08b-causal.py, verified by source read)

- Steering is a FIXED vector: `v_orthj = unit((I - P_J) u_Astra)`,
  `P_J = V V^T`, V = top-128 right singular vectors of `J_l`
  (step7 `load_steering_vectors` L63-147, `trig_orthj = orth_vec` L139).
  Per steered step, at L15 and L19, last position only:
  `h <- h + 0.25 * v_orthj` (delta norm exactly 0.25). `h_t` never enters delta.
- Gate monitor is a DIFFERENT vector, `dw_orthj[19]` (step7 L118-123,
  unsupervised `P_J^perp` split of `-w_loop_08B`):
  `o19 = h19 @ dw_orthj[19]`, `o19_win64` = 64-step causal mean,
  latch ON when `t >= 512 and o19_win64 <= -3.1` (robust point; -3.0 was
  fragile — findings SS39). `t` is absolute position. Sign is step7/step8,
  NOT `ignition_scan_cpu.py`'s opposite sign.

## Strategy interface (--strategy; shared with the P100 step7 side)

One flag, one vocabulary on both devices; default `gated` on both sides.
The P100 step7 parameter version (written in parallel) uses the same
`--strategy none/always/gated/p3` with the same meanings.

- `none` — leaf always zero (== step3 golden decode). The gate is STILL
  computed and logged on every step: when the gate conditions are met the
  run prints `[gate] WOULD-TRIGGER` and records `would_trigger_pos`, so
  the run shows when steering WOULD have turned on; it just never does.
- `always` — P1 fixed injection: leaf always `0.25*v_orthj` from t=0,
  where "t=0" is the start of generation in step7 `always_steer`
  semantics: the prefill's last position (`pos >= P-1`) and every decode
  step. Prompt positions before P-1 are never steered, in step7 or here
  (step7's prefill hook steers only the prefill's last position; steering
  earlier prompt positions would corrupt the prompt representation and
  break feed validation, and would no longer match P1's 5/22 baseline).
  Feed validation excludes pos P-1 in this mode (recorded in summary).
- `gated` (default) — leaf zero until the gate latches
  (`t>=512 and o19_win64 <= -3.1`), then `0.25*v_orthj` forever.
- `p3` — like `gated`, but steering turns OFF again after ignition and
  the gate re-arms, so a second (third, ...) episode can fire in the same
  generation. See P3 below.

## P3: exit + re-arm (long multi-round tasks, loop can come back)

- Turn-on gate: identical to `gated` (`t>=512`, `o19_win64 <= -3.1`,
  `dw_orthj[19]`, 64-step window).
- Exit (`--exit`, p3 only):
  - `recover` (default) — exit when `o19_win64 >= -2.0`. Hysteresis band:
    on at <= -3.1, off at >= -2.0, so it does not flap on the threshold.
    Principled default: exit when the trajectory has recovered.
  - `fixed` — exit after `--exit-steps N` steered steps (default 128;
    try 64 / 128 / 256 as separate runs).
  - `rep8` is NOT implemented on the 590 side. There is no rep8 tracking
    in this decode loop: step7's rep8 comes from its `LogitsProcessor`
    token feed (`StateTriggeredSteerer.recent_ids` + `rep8_window()`),
    which has no equivalent in the 590 `step()` loop, and the follow-up
    instruction was not to build new rep8 machinery for this. Only
    `recover` + `fixed` are accepted (`--exit` choices are exactly those
    two). It can be added later — `gen_ids` are already recorded per step.
- Episodes: every episode is logged as `{t_on, t_off, exit_reason,
  steered_steps}` — per-task summary (`episodes` / `n_episodes`), per-task
  `.npz` (`ep_t_on` / `ep_t_off` (-1 if still on) / `ep_exit_reason` /
  `ep_steered_steps`), aggregate `summary-{strategy}.json` (`n_episodes`),
  plus `[gate] TRIGGER` / `[gate] EXIT` lines on stdout. An episode still
  open at end of generation is closed with `t_off = None`,
  `exit_reason = "still-on-at-end"` (this also applies to `gated`'s single
  episode, so `episodes` means the same thing in both modes).
- Two caveats, both visible in the episode log if they occur:
  - While steering is on, recorded `o19` carries a
    `+alpha*(v_orthj19 . dw_orthj19) = 0.25 * 0.737479 ~= +0.18` offset
    from the L19 steer term itself — small vs the 1.1 hysteresis band,
    so a `recover` exit still means genuine recovery.
  - After a `fixed` exit, if `o19_win64` is still <= -3.1 the gate can
    re-fire at the very next step (no cooldown was specified), chaining
    episodes back-to-back. The episode log will show that plainly.

## Vectors (generated CPU-only, 2026-11-27 ~08:26 EST)

- Generator: `F:\Dev\llm-info-geometry\runs\make_gated_steer_vectors.py`
  (130 lines) — calls step7's `load_steering_vectors(j_top_k=128)` verbatim.
  No model load, no `.cuda()`; all returned tensors asserted CPU.
  Raw30 `.npz` live on O: (F: holds only `.txt`), so `step7.RAW30_DIR` was
  monkeypatched to `O:\llm-info-geometry\runs\step6-Qwen3.5-0.8B-raw30`
  (36 npz), same as the GRPO per-step CPU recompute. ~7 s wall, venv
  Python 3.11.9 / torch 2.14.1+cu126.
- Output: `gated-steer-vectors.npz` (26,126 B,
  SHA256 `5302cb65468e20b2ea9c1e51ae4c7aa94f4002c55514d79dd64dc2810e07ab66`)
  with keys `trig_orthj_15/19` (steer), `dw_orthj_15/19` (gate monitor),
  `u_astra_15/19` (verification). Provenance + source hashes in
  `gated-steer-vectors.json` (step7 `48cca341...`, astra edit
  `e92a92aa...`, jacobian-lens pt `aa26b68e...`, model safetensors
  `04b1c301...`, raw30 summary `d51b47e6...`).
- Verification (all norms 1.000000): `cos(u_Astra19, w_loop19) = -0.718097`
  (matches GRPO CPU recompute -0.7181; findings SS16: -0.7078 — sign anchor
  passed); `cos(dw_orthj19, -w_loop19) = 0.980841` (matches 0.9808);
  steer-vs-gate directions differ but are correlated:
  `cos(trig_orthj19, dw_orthj19) = 0.737479`,
  `cos(trig_orthj15, dw_orthj15) = 0.759316`.
- No saved steering vectors existed anywhere before this (glob for
  `*steer*.npz` / `*vector*.npz` under llm-info-geometry: none).
  `runs/p3-edits.npz` is the dw_crit weight edit, NOT these vectors.

## New code (originals untouched)

- `step3-gated-decode-vk.py` (49,335 B after the --strategy + p3 patches)
  — NEW file. `DecodeFullModel` + `decode_full_layer_nodes` copied
  verbatim from `step3-golden-decode-vk.py` (28,474 B, 2026-11-27
  05:10:16); every change is marked `GATED-STEER`. `full-model-vk.py`
  (60,083 B, 2026-11-27 04:40:10) imported, never edited;
  `step3-golden-decode-vk.py` and `step3-edited-decode-vk.py` (33,737 B,
  05:31:50) untouched (mtimes verified unchanged after writing).
  Patch history: `--strategy` rename applied by
  `agent-mcp/data/temp/apply_strategy_rename.py` (28x `steer_mode`, 1x
  `steer-mode`, 6x `baseline`); p3 applied by
  `agent-mcp/data/temp/apply_p3.py`. Both scripts assert exact-match
  counts and write only if all pass.
- Graph surgery: one host-updatable (1024,) F32 steer leaf per steered
  layer, created in `__init__` (uploaded as zeros), set per step via
  `tensor_set` before `graph_compute` (same precedent as ids/pos/mask).
  In `bind()`'s layer loop, after L15/L19: `H = ggml_add(ctx, H, leaf)`
  (+2 nodes, 669 -> 671; graph still built once and reused).
  `sampled_ptrs[15]/[19]` point at the ADD output (steered residual),
  exactly like step7's sample hook reading the tensor after the steerer.
- Gate: host-side, from the already-read-back h19 (no extra DtoH).
  64-step window of `h19 @ dw_orthj[19]`; `gated` latches ON at `t>=512`,
  `o19_win64 <= -3.1`, never unlatches; `p3` exits (`recover`/`fixed`)
  and re-arms. Pre-trigger the leaf is zero, so the gate sees clean
  (unsteered) h19; post-trigger o19 is telemetry (plus the +0.18 offset
  noted above while steering is on).
- Tasks: raw30_focus 22, read at runtime from
  `runs/step7-raw30_focus-trig_orthj_a0.25_t0/summary.json` (hardcoded
  fallback list in the file, same 22 in the same order). Prompt mode `raw`
  by default = step7's exact prompt (no chat template).
- Outputs (isolated): `gated-steer/{strategy}-{task}.txt/.npz/-summary.json`
  per task + `gated-steer/summary-{strategy}.json` aggregate. Per-task
  `.npz` carries gen_ids, top256 probs/idx, p_rest, residual_sampled (fp16),
  `o19` / `o19_win64` / `o19_pos` over ALL steps (feed + gen, absolute
  positions), `trigger_pos` (-1 if never), `would_trigger_pos` (-1 if
  never, `none` mode), `ep_*` episode arrays, generated_text, code, passed.
  A failed feed validation records the task and continues to the next one
  (exit code 2 at the end if any task failed/skipped).
- `py_compile` (warnings as errors): exit 0 after every patch.

## Still untested (needs a 590 run AFTER fix1 finishes)

1. `none` on 1 task (abc390_b): must reproduce step3 golden numbers
   (feed top1_agree / logits_maxabs / residuals) — proves the copied graph
   + zero leaves are bit-identical to step3.
2. `gated` on 1 short task: check the gate fires (or not) at sane `t` and
   the leaf actually flips (steer_active_steps > 0 after trigger).
3. `p3 --exit recover` on 1 task that triggers: check an episode opens
   and closes with exit_reason `recover` and a sane `t_off`.
4. Then the 22-task pilot per strategy (~20-30 min per run, serial).

## Pilot commands (DO NOT RUN until the 590 is free)

```
cd F:\Dev\rx590-py-explore
python step3-gated-decode-vk.py --strategy none --task-ids abc390_b
python step3-gated-decode-vk.py --strategy gated --task-ids abc390_b
python step3-gated-decode-vk.py --strategy p3 --task-ids abc390_b
python step3-gated-decode-vk.py --strategy p3 --exit fixed --exit-steps 128 --task-ids abc390_b
python step3-gated-decode-vk.py --strategy none
python step3-gated-decode-vk.py --strategy always
python step3-gated-decode-vk.py --strategy gated
python step3-gated-decode-vk.py --strategy p3
python step3-gated-decode-vk.py --strategy p3 --exit fixed --exit-steps 64
python step3-gated-decode-vk.py --strategy p3 --exit fixed --exit-steps 256
```

Run from the llm-info-geometry venv Python (3.11.9) as the other 590
scripts are run. Each strategy writes to `gated-steer/`; prefill npz files
(`step3-prefill-raw-{task}.npz`) are shared with / reused from step3
(`--no-prefill` reuses them).

## Fix 2026-11-27 ~08:44 EST (after the first 08:39 run failed)

Two bugs, both in step3-gated-decode-vk.py only (originals untouched):

1. L395 `H = b.ggml_add(ctx, H, self.steer_leaf[li])` -> `self.ctx`.
   Bare `ctx` is not defined in bind() scope (every other ggml call there
   uses self.ctx; `ctx` exists only as a parameter of the module-level
   helper decode_full_layer_nodes). The 08:39 none run died on this at
   bind(): gated-steer/summary-none.json records
   NameError("name 'ctx' is not defined"), total_s 11.0,
   n_failed_or_skipped 2.
2. L609 `pre_path = WORK / f"step3-prefill-{args.mode}-{task_id}.npz"` ->
   `out_dir / ...`. The 08:39 run overwrote the golden run's
   step3-prefill-raw-abc390_b.npz (342,001,994 B, mtime now 08:39:41)
   BEFORE failing at bind (prefill runs first in run_task). Content should
   in principle be identical -- same unsteered ResidentFullModel prefill,
   same prompt -- but no hash of the golden original exists, so it cannot
   be proven; the golden file as a byte-identical artifact is gone.
   From this fix on, each run writes its own prefill copy into
   gated-steer/step3-prefill-{mode}-{task}.npz, and --no-prefill reuses
   the gated-steer copy, never step3's. This supersedes the earlier note
   line "prefill npz files are shared with / reused from step3".
   The docstring OUTPUTS section now lists the prefill copy, so the claim
   "step3 outputs are never overwritten" is true.
