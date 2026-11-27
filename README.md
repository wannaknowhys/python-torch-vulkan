# python-torch-vulkan — Qwen3.5-0.8B on RX 590 via torch custom_op + ggml Vulkan

> **Scope warning — read first. / 先看这里。**
> Everything here was tested ONLY on an AMD Radeon RX 590 (Polaris 10, 8 GB)
> running Qwen3.5-0.8B. If you are on different hardware or a different model,
> treat this as inspiration and a starting point: verify every step and adapt
> the code to your setup. Nothing here is claimed to work anywhere else.
> 本仓库所有内容只在 RX 590 + Qwen3.5-0.8B 上测试过。别环境请作为启发和基础，
> 自行验证和调整，不要默认能直接跑通。

## What this is / 这是干嘛的

Python scripts that run Qwen3.5-0.8B transformer operators — and eventually the
whole model — on an RX 590 through llama.cpp's ggml Vulkan backend, driven
from PyTorch:

- torch `custom_op` forwards `mm` (and later linear / norm / RoPE / attention)
  to `ggml-base.dll` + `ggml-vulkan.dll` via ctypes;
- per-operator forward checks against a torch CPU reference (M4–M8), a resident
  single-layer forward (M9), a GDN linear-attention layer (M12–M13), a
  whole-model prefill graph, and a T=1 greedy decode graph (Step 3);
- three-way cross-checks: Vulkan vs torch CPU vs CUDA in `cuda-*.py`;
- diagnosis (c): why the T=336 full-logits error is what it is, and the
  `ggml_cont` fix.

What it is NOT: there is no full-model backward pass here (ggml's backward
switch has no `FLASH_ATTN_BACK`; only the `mm` custom_op has a backward), no
training, and no inference server. The goal is operator-level equivalence
proofs, not a production runtime.

## Prerequisites / 前置条件

- Windows 10/11, AMD RX 590 with a Vulkan driver (tested: Adrenalin 25.8.1,
  Vulkan 1.3.260, device 0x67df). The scripts use Vulkan device 0.
- Python 3.11 with torch 2.14.1+cu126, transformers 5.24.0.dev0 (main branch;
  Qwen3.5 needs >= 4.57.0.dev0), numpy, safetensors, accelerate. The CPU
  reference runs need no GPU; only `cuda-*.py` and `openai-template-baseline.py`
  need a CUDA GPU.
- llama.cpp DLLs — NOT in this repo. Build llama.cpp yourself (tested commit
  `f280b2698`) with `-DGGML_VULKAN=ON`, or point `config.GGML_BIN_DIR` at any
  compatible build. The two DLLs the scripts need:
  - `ggml-base.dll` (~0.74 MiB) and `ggml-vulkan.dll` (~53 MiB). Both are
    MIT-licensed llama.cpp/ggml build products (see "DLLs and licenses").
    `ggml.dll` is optional (the scripts try it and continue without it);
    `ggml-cpu.dll` is not needed by these scripts.
  - Your machine must also provide `vulkan-1.dll` (Vulkan loader, comes with
    the GPU driver / Vulkan SDK) and the MSVC runtime.
- Qwen3.5-0.8B weights — Hugging Face `Qwen/Qwen3.5-0.8B` (safetensors
  directory, ~1.75 GB; only the text part is used — the model is multimodal,
  the scripts load the language-model weights). Set `config.MODEL_DIR` to the
  local directory.
- Two files from the parent project (not in this repo):
  `step3-budget-forcing.py` (scoring / budget-forcing helpers,
  `config.STEP3_BF`) and `livecodebench/tasks-100.json` (`config.TASKS_JSON`).
  Without them, Step 3 and the OpenAI baseline cannot run; everything up to
  the whole-model prefill works without them.
- Optional, for the `raw` comparison in `compare_step3.py`: the step6 history
  files (`config.STEP6_HISTORY_NPZ` / `config.STEP6_HISTORY_TXT`).

## Setup / 怎么改 config.py

1. `copy config.example.py config.py` (`config.py` is git-ignored — your
   machine's paths stay local).
2. Edit `config.py`: `LLM_INFO_GEOMETRY_DIR` (parent project root),
   `MODEL_DIR`, `GGML_BIN_DIR` (llama.cpp `build/bin`), `VENV_PYTHON`,
   `TASKS_JSON`, `STEP3_BF`, and the optional step6 paths. Every script reads
   paths from here; no script hard-codes a machine path.
3. Run from the repo root with the venv python, e.g. `python probe_590.py`.
4. No dedicated venv: reuse the parent project's venv (`config.VENV_PYTHON`).

## Run order / 怎么跑：M0 → Step 3

| # | Script | What it proves |
|---|---|---|
| 1 | `probe_590.py` | Environment probe (no model load, ~6 s) |
| 2 | `probe_step2.py` | Step 2 pre-flight: model config, weight inventory, golden prompt tokens (writes `golden_prompt_ids.json`, git-ignored) |
| 3 | `custom_op_mm_vk.py` (M4) | torch custom_op `mm` → Vulkan, forward + backward |
| 4 | `fp16_probe_vk.py`, `weight_residency_vk.py` (M5) | FP16 matmul, weight residency |
| 5 | `ops_linear_norm_glu_vk.py` (M6) | linear / RMSNorm / SiLU / SwiGLU / full MLP |
| 6 | `mlp-resident-vk.py` (M7) | Resident MLP, one graph |
| 7 | `attention-rope-vk.py` (M8) | Decomposed attention + RoPE |
| 8 | `layer-forward-vk.py` (M9) | Whole layer 3, real weights; `_m9_*.py` are the seq-128 slowdown investigation |
| 9 | `_la_gdn_probe.py` (M12) | Gated DeltaNet / SSM_CONV / L2-norm scope probe (random tensors, no weights) |
| 10 | `layer0-gdn-vk.py` (M13) | Layer 0 GDN, real weights |
| 11 | `full-model-vk.py` | Whole-model prefill graph; `diag336_full.py` / `diag336_follow.py` / `_diag336.py` diagnose the T=336 logits error; `shoulder2shoulder-vk.py` + `analyze_s2s.py` compare Vulkan vs torch intermediates layer by layer |
| 12 | `patch_cont_fix.py` | Historical record of the 2026-11-27 `ggml_cont` fix. Already applied to the three graph builders; do NOT re-run it |
| 13 | `openai-template-baseline.py` | P100 (CUDA) OpenAI-style baseline, abc390_b + abc388_b. Needs a CUDA GPU; run once |
| 14 | `step3-prep.py` | Step 3 prompt prep (needs `golden_prompt_ids.json` from step 2 and the baseline .npz from step 13) |
| 15 | `step3-golden-decode-vk.py` | T=1 decode graph, three prompt variants (raw / Qwen template / OpenAI style) on abc390_b (+ OpenAI abc388_b) |
| 16 | `compare_step3.py raw\|openai` | Token-by-token comparison vs baselines |
| 17 | `cuda-compare.py`, `cuda-full-model.py`, `cuda-preflight.py` | CUDA three-way comparison (needs a CUDA GPU) |

## Results snapshot / 结果快照 (RX 590, 2026-11-26/27)

- M4 `mm`: F32 max_abs_diff 1.9e-06–4.96e-05 (tol 1e-4), ALL_PASS.
- M9 layer 3: seq 8/32/128 max_abs 2.39e-04 / 5.07e-04 / 7.22e-04 (tol 2e-3).
- M13 layer 0 (GDN): 4.08e-06 / 1.42e-05 / 7.39e-06.
- Whole-model prefill: 29/30 checks pass; the one failure is T=336 full-logits
  max_abs 1.379e-02 vs the pre-registered 1e-2 tolerance (38% over) — see
  `diag-336.md` / `layerwise-diag.md` / `fix-cont.md`. The `ggml_cont` fix
  removed the S error (0.24–0.31 raw); the remaining long-sequence logits error
  is still open.
- Step 3 decode: raw 257 tokens 3/3, Qwen template 823 tokens 1/3, OpenAI style
  416 tokens 1/3 — each token-identical to its baseline (see `step3-golden.md`).

## DLLs and licenses / DLL 与 license

- Our code: MIT (see `LICENSE`).
- The two DLLs are build products of llama.cpp/ggml (MIT, Copyright (c)
  2023-2026 The ggml authors; source commit `f280b2698`). MIT allows binary
  redistribution provided the copyright + permission notice travels with them.
  They are NOT vendored here: at ~53.7 MiB combined they would sit in git
  history forever, and they are tied to one build commit and one driver. Build
  them yourself (see Prerequisites) or, if you need one-clone runnability,
  vendor `ggml-base.dll` + `ggml-vulkan.dll` together with a copy of
  llama.cpp's `LICENSE` and a note of the source commit.
- DLL inventory (llama.cpp build `f280b2698`, `build/bin`, Release, `BUILD_SHARED_LIBS=ON`, `GGML_VULKAN=ON`, `GGML_BACKEND_DL=OFF`): `llama.dll` 2,898,944 B, `ggml.dll` 83,968 B, `ggml-base.dll` 773,120 B, `ggml-vulkan.dll` 55,550,464 B, `ggml-cpu.dll` 1,067,008 B, `llama-common.dll` 5,212,672 B, `llama-server-impl.dll` 13,317,120 B, `mtmd.dll` 1,707,008 B; `hidden-dump.exe` 61,440 B and `llama-server.exe` 9,216 B are thin launchers (sizes from the host build; `probe_590.py` checks the files it needs).
- `GGML_VK_VISIBLE_DEVICES` selects the Vulkan device (same role as `CUDA_VISIBLE_DEVICES`); the scripts use Vulkan device 0.
- torch is BSD-3; we only call it, we do not distribute it.

## Files / 文件

- `*.py` — the scripts above; `config.py` (local, ignored) /
  `config.example.py` (template).
- `PROGRESS.md` — work log 2026-11-26/27 (its §4 file list is a 2026-11-26
  snapshot; the repo itself is authoritative).
- Per-milestone notes: `segment-env-and-probes.md` (M0–M3),
  `custom-op-mm.md` (M4), `fp16-weight-residency.md` (M5),
  `ops-linear-norm-glu.md` (M6), `mlp-resident.md` (M7),
  `attention-rope.md` (M8), `layer-forward.md` (M9),
  `linear-attention-scope.md` (M12), `layer0-gdn.md` (M13), `full-model.md`,
  `diag-336.md`, `layerwise-diag.md`, `fix-cont.md`, `cuda-vs-cpu-vk.md`,
  `step3-golden.md`, `golden-task-1.md`.
