# archive/ — python-torch-vulkan 根目录历史脚本归档（Phase 5，Step 6 T4）

归档日期：2026-11-28。归档方式：`git mv`（历史可追踪：`git log --follow archive/<batch>/<file>`）。
设计依据：REFACTOR-STEP6-DESIGN-2026-11-27.md §3.4 / §6 决定 6 / 附录 A（Phase 0 盘点）。

**历史快照，不随 config 走。** 这里的脚本保持搬家时的原样，不改代码，盘符路径（F:/O:）原样保留。
冻结即冻结：live 代码已不再加载它们（Phase 4 搬走了 full-model-vk.py 并删了 `_load_fm`）。
复现方法（二选一）：

- `git show <commit>:<原路径>`（例如 `git show cf1c6c6:step3-gated-decode-vk.py`）；
- 直接运行归档副本：`python archive/<batch>/<file>`（部分脚本依赖当时的 backends/ 或外部文件，见各表“备注”与下文“config.py 说明”）。

归档前状态包含在 2026-11-27 的 bundle 里（`python-torch-vulkan-20261127-172233.tar.gz` + 同名 .bundle）以及 git 历史中。
findings 文档不改写（它们引用的是历史，历史由 git 保留）。

## 不在本归档的文件

- `full-model-vk.py`：不在本归档，Phase 4 已 `git mv` 到 `backends/ggml_model.py`（设计 §3.2）。
- `config.py`：不在本归档，未追踪的本地配置（gitignored），Phase 5 直接删除；模板 `config.example.py` 留在根目录。
- `config.example.py`：模板，留在根目录（被追踪，不归档）。

## config.py 说明

全仓唯一真正引用 `config.py` 的脚本是 `step3-gated-decode-vk.py:110`（`import config`；:112 `sys.path.insert(0, str(config.LLM_INFO_GEOMETRY_DIR))`；:126 `BASE_DIR = config.LLM_INFO_GEOMETRY_DIR`）。
`config.py` 已在 Phase 5 删除，重跑该脚本需按 `config.example.py` 在 PTV 根目录重建一份 `config.py`（填入 `LLM_INFO_GEOMETRY_DIR` 等路径）。
另注意该脚本还从 llm 仓 `core/` import output / scoring / strategy / tasks / vectors——core/ 已随 Phase 1–4 演进，重跑可能需要当时的 core/（`git show <commit>:core/...`）。

## archive/2026-11-step2-vk/（22 个）—— Step 2：Vulkan 整模型 bring-up（layer / mlp / ops / RoPE / GDN / 权重常驻）

| 文件 | 最后提交 | 日期 | 备注 |
|---|---|---|---|
| `_la_gdn_probe.py` | cf1c6c6 | 2026-11-27 | DeltaNet（GDN）probe。 |
| `attention-rope-vk.py` | cf1c6c6 | 2026-11-27 | Vulkan attention / RoPE probe。 |
| `custom_op_mm_vk.py` | cf1c6c6 | 2026-11-27 | Vulkan 自定义 matmul op。 |
| `fp16_probe_vk.py` | cf1c6c6 | 2026-11-27 | Vulkan FP16 probe。 |
| `layer-forward-vk.py` | cf1c6c6 | 2026-11-27 | Vulkan 单层前向。 |
| `layer0-gdn-vk.py` | cf1c6c6 | 2026-11-27 | Vulkan L0 GDN。 |
| `m10-backward-expand.py` | cf1c6c6 | 2026-11-27 | m10 反向扩展。 |
| `m10b-backward-complete-fix1.py` | cf1c6c6 | 2026-11-27 | m10b 反向修复版。 |
| `m10b-backward-complete.py` | cf1c6c6 | 2026-11-27 | 反向传播完整版；core/backward.py:18,34 溯源引用。 |
| `m10b-cpu-probe.py` | cf1c6c6 | 2026-11-27 | m10b CPU probe。 |
| `m10b-outprod-probe.py` | cf1c6c6 | 2026-11-27 | m10b 外积 probe。 |
| `m10b-toponly-probe.py` | cf1c6c6 | 2026-11-27 | m10b top-only probe。 |
| `mlp-resident-vk.py` | cf1c6c6 | 2026-11-27 | Vulkan MLP 常驻。 |
| `openai-template-baseline.py` | cf1c6c6 | 2026-11-27 | OpenAI 模板 baseline。 |
| `ops_linear_norm_glu_vk.py` | cf1c6c6 | 2026-11-27 | Vulkan linear / norm / GLU ops。 |
| `probe_590.py` | cf1c6c6 | 2026-11-27 | RX 590 probe。 |
| `probe_torch_privateuse1.py` | c55e912 | 2026-11-27 | torch PrivateUse1 probe。 |
| `probe_torch_privateuse1_b.py` | c55e912 | 2026-11-27 | torch PrivateUse1 probe（续）。 |
| `rx590-08b-screen.py` | cf1c6c6 | 2026-11-27 | RX 590 0.8B screen 脚本。 |
| `templated-edit-test.py` | cf1c6c6 | 2026-11-27 | 模板编辑测试。 |
| `weight-check.py` | cf1c6c6 | 2026-11-27 | 权重检查。 |
| `weight_residency_vk.py` | cf1c6c6 | 2026-11-27 | Vulkan 权重常驻。 |

## archive/2026-11-step3-decode/（18 个）—— Step 3：门控解码 / golden 解码 / diag336 与配套 probe

| 文件 | 最后提交 | 日期 | 备注 |
|---|---|---|---|
| `_diag336.py` | cf1c6c6 | 2026-11-27 | T=336 diag（读 rx590-py-explore 下的 .npz）。 |
| `_patch_step3_edited.py` | cf1c6c6 | 2026-11-27 | Step 3 edited 补丁。 |
| `analyze_s2s.py` | c55e912 | 2026-11-27 | s2s 分析。 |
| `compare_step3.py` | cf1c6c6 | 2026-11-27 | Step 3 对比脚本。 |
| `cuda-compare.py` | cf1c6c6 | 2026-11-27 | CUDA vs Vulkan 对比（读 full-model-prefill-336.npz）。 |
| `cuda-full-model.py` | cf1c6c6 | 2026-11-27 | CUDA 整模型脚本。 |
| `cuda-preflight.py` | cf1c6c6 | 2026-11-27 | CUDA pre-flight。 |
| `diag336_follow.py` | cf1c6c6 | 2026-11-27 | diag336 后续。 |
| `diag336_full.py` | c55e912 | 2026-11-27 | T=336 diag（读 golden_prompt_ids.json）。 |
| `patch_cont_fix.py` | cf1c6c6 | 2026-11-27 | continuation fix 补丁。 |
| `probe_s2s.py` | cf1c6c6 | 2026-11-27 | s2s probe。 |
| `probe_s2s2.py` | c55e912 | 2026-11-27 | s2s probe（续）。 |
| `probe_step2.py` | cf1c6c6 | 2026-11-27 | Step 2 pre-flight：写 golden_prompt_ids.json（git-ignored）。 |
| `shoulder2shoulder-vk.py` | cf1c6c6 | 2026-11-27 | Vulkan shoulder-to-shoulder 对比。 |
| `step3-edited-decode-vk.py` | cf1c6c6 | 2026-11-27 | Step 3 edited 解码脚本。 |
| `step3-gated-decode-vk.py` | f905a0f | 2026-11-27 | Step 3 门控解码主脚本；live 代码多处 verbatim 引用其 run_task / build_prompts（注释溯源，非加载）。重跑条件见下文“config.py 说明”。 |
| `step3-golden-decode-vk.py` | cf1c6c6 | 2026-11-27 | Step 3 golden 解码脚本。 |
| `step3-prep.py` | cf1c6c6 | 2026-11-27 | Step 3 prompt 预处理（验 raw ids == golden_prompt_ids.json 336）。 |

## 根目录剩余

归档后 PTV 根目录只剩 `config.example.py` 一个 .py 文件（模板，共归档 40 个），其余为 README / 文档 / 包目录（backends/、dispatch/）/ probes/ / scaffolding/ / archive/。
