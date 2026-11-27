# CURRENT — python-torch-vulkan（后端仓库）

日期：2026-11-27。哪个版本是当前的，以这里为准，不以文件名考古。

| 线 | 当前文件 | 最后改动 |
|---|---|---|
| Step 3：golden 解码 | step3-golden-decode-vk.py | 2026-11-27 |
| Step 3：edited 解码 | step3-edited-decode-vk.py | 2026-11-27 |
| Step 3：gated 解码 | step3-gated-decode-vk.py | 2026-11-27 |
| Step 3：准备 / 对照 | step3-prep.py、compare_step3.py | 2026-11-27 |
| M10：整图反向探针 | m10-backward-expand.py | 2026-11-27 |
| M10B：反向补齐 + 肩并肩比对 | m10b-backward-complete.py、m10b-backward-complete-fix1.py | 2026-11-27 |
| 进度总账 | PROGRESS.md（§19/§20 已合并，§18 刻意缺失） | 2026-11-27 |
| 路径隔离 | config.py（本地，不入库）、config.example.py | 2026-11-27 |
| 08B screening | rx590-08b-screen.py（自 llm-info-geometry 移入，commit cf1c6c6） | 2026-11-27 |
| Step 5：后端 | backends/（base.py、ggml_vulkan.py、torch_cuda.py、torch_cpu.py） | 2026-11-27 |
| 一次性脚本 | scaffolding/（自 probes/archive/ 移入，11 个文件，见 README.md） | 2026-11-27 |

## 运行时输入（本地存在，不入库）

`gated-steer-vectors.npz`、`gated-steer-vectors.json`、`step3-prefill-raw-abc390_b.npz`（副本）、`golden_prompt_ids.json`、`step3-prompts.json`——均已在 `.gitignore` 中。

## KNOWN ISSUES

- 31 个顶层后端 `.py` 文件仍硬编码 `F:\` / `O:\` 路径（不含 `config.py` 本身与 `cuda-*` 脚本；`probes/` 下另有 11 个）——Step 4 经 `config.py` 改道，push 之前做。
- `step3-gated-decode-vk.py:112`：`BASE_DIR = Path(r"F:\Dev\llm-info-geometry")`，硬编码。
- `gated-steer-vectors.json` 内嵌旧路径 `F:\Dev\rx590-py-explore\gated-steer-vectors.npz`，已过期（Step 5f 重生成后更新）。

## Step 2 golden gate

- 全绿：完整 gate（含 prefill 计算）在 590 空闲后重跑三次全部通过（2026-11-27 11:27-11:34），数值与搬迁前一致：top1_agree 1.0、0 flips、logits_maxabs_max 1.101e-04、257 token、3/3 PASS、EOS（此前 `--no-prefill` 仅解码版通过的结论不变）。之前三次 prefill-bind OOM 是因为当时另一路的 llama.cpp server（10:09-11:13 跑数学 30 题）正占着 590 显存，不是搬家造成的，也不是堆碎片；教训：590 上不要同时跑两个整图。
- 修正（2026-11-27，Step 5c）：resident prefill bind 失败**不是**只有 llama.cpp 并发时才发生——590 空闲（7367 MiB free）时 abc391_d（P=718）同样在 prefill bind 失败（`ggml_backend_alloc_ctx_tensors returned NULL`，790MB 缓冲分配失败）。--prefill-chunk 512 可正常分配并走完 feed（decode 图在 Tmax=2766 可 bind），chunked prefill 是长 prompt 任务的 pilot 路径；resident prefill 不可靠。

## Step 5（2026-11-27）

- `backends/`：vulkan / cuda / cpu 三个 dumb driver（load / prefill / prepare /
  decode_step / set_steer / reset / unprepare / close），不 import core；运行循环
  在 llm-info-geometry 的 `jobs/run_gated.py`（core.forward.ForwardRunner）。
- Golden gate（590，abc390_b，none，--no-prefill）重跑通过，数值与 Step 4 完全一致。
- 一致性检查（同任务三后端）：vulkan / cuda / cpu 均 PASS 3/3、257 tokens，
  生成文本字节完全相同。
- Dispatcher（Step 5h）进行中：`dispatch/` + `F:\Dev\dispatch-queue.db`。

HEAD: b03ef7a
