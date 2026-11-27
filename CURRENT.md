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
| 一次性脚本 | probes/archive/ | 2026-11-27 |

## 运行时输入（本地存在，不入库）

`gated-steer-vectors.npz`、`gated-steer-vectors.json`、`step3-prefill-raw-abc390_b.npz`（副本）、`golden_prompt_ids.json`、`step3-prompts.json`——均已在 `.gitignore` 中。

## KNOWN ISSUES

- 31 个顶层后端 `.py` 文件仍硬编码 `F:\` / `O:\` 路径（不含 `config.py` 本身与 `cuda-*` 脚本；`probes/` 下另有 11 个）——Step 4 经 `config.py` 改道，push 之前做。
- `step3-gated-decode-vk.py:112`：`BASE_DIR = Path(r"F:\Dev\llm-info-geometry")`，硬编码。
- `gated-steer-vectors.json` 内嵌旧路径 `F:\Dev\rx590-py-explore\gated-steer-vectors.npz`，已过期。

## Step 2 golden gate

- 部分通过：`--no-prefill` 版（仅解码）全部数值与新位置一致；完整 gate（含 prefill 计算）因 590 prefill-bind OOM（堆碎片）三次失败，待主机重启后重跑——不要声称已全绿。

HEAD: cf1c6c6
