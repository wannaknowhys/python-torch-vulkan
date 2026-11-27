1: # torch-Vulkan 转发 ggml DLL（RX 590 / Qwen3.5-0.8B）— 进度追踪 / PROGRESS
2: 
3: > **此文件是持续追踪的唯一进度入口。** 以后每完成一步就更新这里（状态、实测数字、下一步、待决策），不要另起新文件当进度。旧结论文件（README.md、segment-env-and-probes.md、各步骤 md）保留原文不动，只在这里汇总状态。
4: > 最后更新：2026-11-27（EST，Step 1 第 0 层 GDN 真实权重完成，ALL_PASS，见 §11；M9 完成；linear_attention 摸底完成，见 §10；N466 BP run 已完成、P100 空闲快照见 §2）。
5: 
6: ## 0. 项目目标（一句话）
7: 
8: 给 torch 造一个 Vulkan 接口，前向全部转发到 ggml Vulkan DLL（RX 590），再在 DLL 里补反向算子，让 Qwen3.5-0.8B 的前向/反向跑在 RX 590 上；torch 的 autograd 引擎/图/链式法则复用，只补 kernel。
9: 
10: - 模型：Qwen3.5-0.8B，24 层 / hidden 1024 / intermediate 3584 / vocab 248320，`rms_norm_eps=1e-06`，`attention_bias=false`（真实线性层**没有 bias**）。
11: - 主机：Windows 10，5950X + 128GB，Tesla P100 16GB（CUDA）+ RX 590 8GB（Vulkan0，Polaris，驱动 25.8.1，Vulkan 1.4.357）。
12: - 工作文件夹：仓库根目录（原 rx590-py-explore）。约束：不改 StreamMoE / llm-info-geometry / llama.cpp 现有代码；不装系统盘的东西。
13: 
14: ## 1. 里程碑总表
15: 
16: | # | 里程碑 | 日期 | Verdict | 关键数字（实测） | 文件 |
17: |---|---|---|---|---|---|
18: | M0 | P100 盘点 + 590 现状 + 最小切口 | 2026-11-26 | ✅ 完成 | P100 venv：torch 2.14.1+cu126 / transformers 5.24.0.dev0 / accelerate 1.16.0 / numpy 2.4.6；无 scipy/sklearn/datasets/onnxruntime/torch-directml/llama_cpp。主线只依赖 numpy+torch；Fisher-Rao/DMD 前向 only，只有 BP-Jacobian 需要 `torch.autograd.grad`。推荐最小切口 (c) subprocess hidden-dump + numpy 后处理（见 §5 决策 D1：后被用户方向超越） | [README.md](README.md)（308 行，25.8 KiB） |
19: | M1 | StreamMoE 2G/4G 环境变量 | 2026-11-26 | ✅ 已确认，闭环 | 变量 `GGML_VK_FORCE_MAX_BUFFER_SIZE`（上游，字节），StreamMoE 宏 `STMOE_VK_FORCE_MAX` 在参数解析时 `_putenv_s`。引入 commit `2df6fca`（2026-09-03，`patches/route-b/common/stmoe_routeb_args.frag` +30/−2，floor 3GB）。不设：单段上限驱动 `maxBufferSize` = 2 GiB（2147483648）；设：上限=设定值，但单张量天花板仍是 `maxStorageBufferRange` = **4 GiB−1**（4294967295），“4G”准确说是 4 GiB−1。只管单段、可反复申请（`vram_alloc_group()`，`route_b_inject.cpp:102-128`，失败减半重试，多段拼池）。换算 `N = max(pool_MB+256, 3072) MB`；最后一次 Vulkan 池参数胜出；仅 Vulkan，CUDA/RAM 不受影响。2048 MB 池成功是抬 cap 后过的；3G–7G OOM 是真 OOM（当时只剩 ~2.5 GB 空闲），与 cap 无关 | [segment-env-and-probes.md](segment-env-and-probes.md) §1 |
20: | M2 | 三项探针：DLL 导出 / ggml 反向 / torch PrivateUse1 | 2026-11-26 | ✅ 完成，部分可行 | DLL：`ggml.dll` 仅 16 导出（无图 API）；**图 API 全在 `ggml-base.dll`（679 导出）**，含 `ggml_backend_graph_compute`、`ggml_build_forward/backward_expand`；`ggml-vulkan.dll` 仅 8 导出（插件入口）；`llama.dll` 261 导出（高层 API）。ctypes 须同时 load `ggml-base.dll` + `ggml-vulkan.dll`。ggml 反向：MUL_MAT/MUL_MAT_ID、RMS_NORM_BACK（仅 F32）、ROPE_BACK、SILU_BACK（F32）、SWIGLU、SOFT_MAX_BACK、GET_ROWS_BACK 有；**`FLASH_ATTN_BACK` 全文件 0 命中**，`ggml_compute_backward`（`ggml.c:6651`）switch 里没有 `FLASH_ATTN_EXT` / `MUL_MAT_ID`（default abort）——整图 `ggml_build_backward_expand` 会在 attention 处 abort，退路是分解式 attention。torch：`custom_op` / `register_autograd` / `register_fake` 全 True，最小 `probe_vk::add_one` 前向+反向通过；`torch.register_privateuse1_backend` **不存在**，`torch.empty(device="privateuseone")` 报 `ModuleNotFoundError`——完整设备须走 C++ 扩展（`torch.utils.cpp_extension` 可用） | [segment-env-and-probes.md](segment-env-and-probes.md) §2，`probe_torch_privateuse1.py` |
21: | M3 | 参考源码清单（反向算子） | 2026-11-26 | ✅ 完成 | 四处均无“Vulkan 上 transformer 全套反向”。能抄：ggml.c 反向公式、ExecuTorch/PyTorch Vulkan 前向 GLSL 与运行时组织、torch-directml 的 PrivateUse1 骨架思路。纠正：真实仓库是 **`microsoft/DirectML`**（maintenance mode），`microsoft/torch-directml` 在 GitHub API 上 404；其 `PyTorch/` 目录只有样例（含完整 Transformer 训练样例），插件 C++ 源码未在公开树定位到（从 PyPI 轮子或 fork 找回）。PyTorch 原生 Vulkan（`aten/src/ATen/native/vulkan/`）还在 main 但已冻结，前向 only，无 RMSNorm/RoPE/SDPA/反向。ExecuTorch Vulkan（`backends/vulkan/`）是活的，前向有 SDPA/RoPE/RMSNorm/coopmat GEMM，但推理专用，`adamw_step` 只是优化器步进原语，不是通用反向 | [segment-env-and-probes.md](segment-env-and-probes.md) §3（380 行） |
22: | M4 | custom_op 转发 mm 到 ggml Vulkan | 2026-11-26 | ✅ 跑通，`ALL_PASS=True` | `probe_vk::mm` 前向+反向都在 RX 590 上，无 CPU fallback。F32 max_abs_diff 1.9e-06（8×16@16×32）~ 4.96e-05（256×256），容差 1e-4；反向 grad_a 2.86e-06、grad_b 9.54e-07。调用链：`ggml_backend_vk_init(0)` → `ggml_init(no_alloc=true)` → `ggml_new_tensor_2d` → `ggml_mul_mat` → `ggml_build_forward_expand` → `ggml_backend_alloc_ctx_tensors` → `tensor_set/get` → `ggml_backend_graph_compute`。`ggml_mul_mat(A,B)=A @ B.T`，torch `X@W` 映射为 A=`W.T`、B=`X`；cgraph 全程 opaque，无需手写 struct 布局。**慢**：256³ 5.28 ms vs CPU 0.45 ms，首调用 2.1 s shader 编译，奇数尺寸 504 ms——每调用建图+pipeline 开销占主导，只证明“能跑对”未证明“跑得快”。设备自报 `fp16:0 | bf16:0 | matrix cores:none` | [custom-op-mm.md](custom-op-mm.md)（7.8 KiB），`custom_op_mm_vk.py`（14.3 KiB）+ `custom_op_mm_output.txt` |
23: | M5 | FP16 探针 + 权重常驻 | 2026-11-26 | ✅ 跑通，`ALL_PASS=True` | FP16 **不是拒绝、不是 host 上转，是 FP16 存储 + shader 内 F32 累加**（`device->fp16=0`，但 `supports_op` MUL_MAT 允许 F16 src0 且不查 `device->fp16`；`fp16==false` 选 `.f32acc` pipeline；`ggml_mul_mat` 输出恒为 F32）。F32×F16（llama.cpp 实际组合）256³ max_abs 4.578e-05，5.70 ms；F16×F16 5.341e-05，1.80 ms。权重常驻（单 backend/ctx/graph/buffer，权重只 HtoD 一次，中位数 10 次，warmup 3 次）：F32 256³ **0.85 ms** vs 重建基线 1.71 ms（**2.02x**），512³ **1.82 ms** vs 3.91 ms（**2.15x**），F16 权重 256³ 0.75 ms vs 1.40 ms（1.88x）。分阶段 256³：set 0.09 + compute 0.40 + get 0.35 ms，**传输占 52–62%，kernel 不再是瓶颈**；256³ 仍慢于 CPU（0.45 ms），交叉点在 512 附近。显存与张量字节精确吻合，无 1 GiB 块取整；0.8B F16 权重约 1.6 GB，在 7368 MiB 空闲内够用。注意：F32 512³ 首调用 9.918e-05 贴着 1e-4 容差线，误差随 K 增大 | [fp16-weight-residency.md](fp16-weight-residency.md)（8.6 KiB），`fp16_probe_vk.py` + `weight_residency_vk.py` |
24: | M6 | 补齐 linear / RMSNorm / SiLU / SwiGLU / 全 MLP | 2026-11-26 | ✅ 跑通，`ALL_PASS=True`（F32 主路径） | 前向（torch CPU 对照）：linear 1024→3584 max_abs 2.4e-07 / 8.6e-07 / 1.0e-06（seq 8/32/128）；RMSNorm（含 weight）9.5e-07 / 1.4e-06 / 1.4e-06；SiLU 4.8e-07；SwiGLU 2.4e-07；**全 MLP 一张图 7.0e-08 / 3.6e-07**（seq 8/32）。反向（直接调 ggml `*_BACK` 节点，非整图 expand）：linear grad_X 7.6e-06 / grad_W 5.7e-06，RMSNorm grad_x 7.2e-07，SiLU grad_x 4.8e-07，SwiGLU grad_gate 3.6e-07 / grad_up 7.2e-07。耗时中位数（seq 32）：linear 前向每次重建 42.05 ms / **常驻 2.32 ms（11–20x）**，RMSNorm 1.15 ms，SiLU 1.51 ms，SwiGLU split 1.95 ms，**全 MLP 每次重建 106.23 ms**（42 MB 权重上传占主导，常驻版未做）。**F16 硬限制**：RMSNorm F16 在子进程里 abort（`ggml-vulkan.cpp:16534` assert “rms_norm only supports f32”；RMS_NORM-only F16 报 `Missing op: RMS_NORM for f16`），RMSNorm 与反向一律 F32；SiLU F16 前向通过（1.95e-03）。单张量 SwiGLU 正确 concat 是 `[gate, up]`（`ops.cpp:3219-3224`、`vec.cpp:417`），不是 ggml.h 注释说的 `[up, gate]`（第一版写反，三档全败 max_abs 1.64–1.93，已修正并证实） | [ops-linear-norm-glu.md](ops-linear-norm-glu.md)（9.4 KiB），`ops_linear_norm_glu_vk.py`（41.9 KiB）+ `ops_output.txt` |
25: | M7 | MLP 权重常驻版（一张图） | 2026-11-26 | ✅ 跑通，`ALL_PASS=True` | F32 常驻中位数 seq 8/32/128 = **2.12 / 4.34 / 8.17 ms**（warmup 3 + timed 10），max_abs 8.7e-08 / 4.2e-07 / 4.6e-07（tol 2e-3）；同进程重建基线 74.95 / 76.88 / 81.47 ms，提速 35.4x / 17.7x / 10.0x（vs M6 的 106.23 ms 则为 24.5x @seq32）；换输入重跑 X0 输出与首次完全相同（diff 0.0）；F16 权重常驻 seq32 max_abs 4.2e-07（tol 1e-2，子进程探针，独立 seed-1234 复核 4.1e-07 通过） | [mlp-resident.md](mlp-resident.md)，`mlp-resident-vk.py` + `mlp-resident-output.txt` |
26: | M8 | 分解式 attention 前向 + RoPE | 2026-11-26 | ✅ 跑通，`ALL_PASS=True` | RoPE 单独 seq 8/32/128 max_abs ≤2.4e-06（tol 1e-5），尾部 64..255 直通 diff 0.0；常驻全 attention 中位数 **2.49 / 3.52 / 6.40 ms**（warmup 3 + timed 10），max_abs 1.9e-05 / 1.7e-05 / 1.4e-05（tol 2e-3）；重建基线 40.52 / 42.41 / 45.64 ms，提速 16.3x / 12.0x / 7.1x；换输入重跑 X0 diff 0.0；两种 causal mask 都通（host 0/-inf 主路径 + diag_mask_inf 子进程探针 1.3e-05）。RoPE 结论：rotate-half（NEOX），rotary_dim 64，theta 1e7——三份参考印证，无岔路 | [attention-rope.md](attention-rope.md)，`attention-rope-vk.py` + `attention-rope-output.txt` |
27: | M9 | 0.8B 整层前向（第 3 层，真实权重） | 2026-11-26 | ✅ 跑通，`ALL_PASS=True` | 常驻整层 seq 8/32/128 max_abs 2.39e-04 / 5.07e-04 / 7.22e-04（tol 2e-3，torch CPU F32 参考）；真实 token embedding 输入 4.01e-04 / 5.26e-04；换输入重跑 diff 0.0；中位数 4.58 / 7.16 / 54.44 ms（seq 128 主流程数，隔离重测 12.62 ms——第二张并存大图慢 4.3x，见 §3-14）；重建基线 178.78 / 171.51 / 176.10 ms；BF16 诊断：Vulkan F32 离 BF16 模型 1.08e-02（本底，BF16 参考与 F32 参考之间也是 1.04e-02）。三处真实层结构全中：q_proj 4096 per-head chunk、QK-norm（RoPE 前）、仅 6 层 full_attention | [layer-forward.md](layer-forward.md)，`layer-forward-vk.py` + `layer-forward-output.txt` |
28: | M10 | 整图 `ggml_build_backward_expand` 子进程探针 | — | ⏳ 待做，下一步 ④ | 只测了 `*_BACK` 节点本身，整图 expand 未测；它在不支持的算子上会 `GGML_ABORT` 杀死进程，必须放子进程里探 | — |
29: | M11 | PrivateUse1 设备（C++ 扩展） | — | ⏳ 待做，最后 | 重命名 + 分配器 + 分发表 + `torch.vulkan` 设备模块；不要倒过来先做设备注册 | — |
| M12 | linear_attention 摸底 | 2026-11-26 | ✅ 完成，见 §10 | Gated DeltaNet；融合算子探针全过（GDN 输出 1.5e-08 @T=128）；反向缺口：GDN/SSM_CONV 不在 backward switch 里 | [linear-attention-scope.md](linear-attention-scope.md) |
| M13 | 第 0 层 GDN 真实权重前向（融合 (a) 路） | 2026-11-27 | ✅ 跑通，`ALL_PASS=True` | 常驻 seq 8/32/128 max_abs 4.08e-06 / 1.42e-05 / 7.39e-06（tol 2e-03，torch CPU F32 参考）；真实 embedding 输入 1.75e-05 / 1.85e-05；中位数 3.21 / 8.42 / 13.23 ms；28 节点，F32 权重 82.2 MiB；重建探针 T=8 一次通过 4.08e-06 | [layer0-gdn.md](layer0-gdn.md) |
30: 
31: ## 2. 当前状态（2026-11-26 晚）
32: 
33: - **做到哪一步**：Step 1 完成（M13）。第 0 层 GDN 真实权重常驻前向 ALL_PASS，seq 8/32/128 中位数 3.21 / 8.42 / 13.23 ms，max_abs 4.08e-06 / 1.42e-05 / 7.39e-06。M9 完成（第 3 层整层，见上）。第 3 层整层前向常驻版 seq 8/32/128 中位数 4.58 / 7.16 / 54.44 ms（主流程；seq 128 隔离重测 12.62 ms，慢速档见 §3-14）；max_abs 2.39e-04 / 5.07e-04 / 7.22e-04（tol 2e-3）。M8 的三处已全部核实并补齐：q_proj 4096 per-head chunk + sigmoid(gate)、QK-norm（RoPE 前）、仅 6 层 full_attention（做第 3 层，第 0 层 linear_attention 未碰）。RMSNorm 权重是零中心化的 (1+w)，transformers 为准。
34: - **下一步**：Step 2——一整张图包含全部 24 层 + embedding + 最终 norm + lm_head（用户已拍板，优先试单张整图，不要默认退回轮换），先跑 prefill 前向（黄金题 prompt）；动手前先估算节点数/图内存/权重显存（F32 全常驻约 3.5 GB vs F16 权重约 1.65 GB 的取舍，见 §11 §6）与 seq 128 激活显存，并实测单张大图是否也进 M9 的慢速档。→ Step 3 黄金题 abc390_b 贪心生成 → M10 整图 backward_expand 子进程探针 → M11 PrivateUse1 设备。
35: - **P100 状态快照**（本次评估时实测 `nvidia-smi`）：Tesla P100-PCIE-16GB，**9 MiB / 16384 MiB，0%**——N466 BP run 已于 2026-11-26 22:43 EST 完成，P100 空闲。**注意这是快照，跑任何东西之前要重测 `nvidia-smi`，不要假设一直空闲。**
36: - **0.8B 完整 rollout 评估**：见 §6，结论是**现在不跑完整 100 题，先跑 5 题 pilot**（等用户拍板，不直接跑）。
37: 
38: ## 3. 关键约束与硬限制清单（不要再踩）
39: 
40: 1. **F16 RMSNorm 是硬限制，不是 bug**：前向/反向一律 F32。`supports_op` 对 RMS_NORM 无条件返回 true，但 F16 真跑会在融合检查处 abort——**supports_op 为真不等于 F16 能用**，新算子 F16 都要先在子进程里试跑。
41: 2. **FLASH_ATTN_BACK 缺失**：`ggml_compute_backward` switch 里没有 `FLASH_ATTN_EXT` / `MUL_MAT_ID`；整图 backward_expand 会在 attention 处 abort。attention 一律用分解式（MUL_MAT + SOFT_MAX + MUL_MAT(V)），不要碰 FLASH_ATTN。
42: 3. **ggml.h 注释不可信，以实现为准**：`rms_norm_back` / `silu_back` 参数顺序是 `(dy, x)`（ggml.h:1417 注释反了，以 ggml.c:6796/7075 为准）；单张量 SwiGLU 正确 concat 是 `[gate, up]`（ggml.h 注释说的 `[up, gate]` 是错的）。
43: 4. **`alloc_ctx_tensors` 要求 ctx 必须是 `no_alloc=true`**，否则 assert 失败。
44: 5. **`ggml_mul_mat(A,B) = A @ B.T`**：torch `X@W` 映射为 A=`W.T`、B=`X`。
45: 6. **0.8B 真实线性层没有 bias**（`attention_bias=false`）；bias 只作为通用算子测过。bias grad 目前是 CPU numpy 行求和，不是 Vulkan 算子。
46: 7. **`GGML_VK_FORCE_MAX_BUFFER_SIZE` 只管单段上限**（天花板 4 GiB−1），不管总量；多个 Vulkan 池参数时最后一次胜出；设备初始化时读一次，之后改环境变量不生效。
47: 8. **torch-directml 二进制已死，源码是参考**：最后 PyPI 0.2.5.dev240914 要求 torch==2.4.1，与主机 torch 2.14.1 不兼容；真实仓库是 `microsoft/DirectML`（`microsoft/torch-directml` 在 GitHub API 上 404），插件 C++ 源码未在公开树定位到。
48: 9. **PrivateUse1 没有 Python 注册入口**：`torch.register_privateuse1_backend` 不存在；完整设备须走 C++ 扩展。
49: 10. **4B rollout 的终止门缺陷会原样带到任何 step2 口径的 0.8B run**：config `eos_token_id` 248044（`<|endoftext|>`）与 tokenizer 248046（`<|im_end|>`）不一致，本地模型目录没有 `generation_config.json`；4B 100 题里 71 题截断，主导因素是终止门失效不是能力（findings §5）。跑 0.8B 之前要决定修不修 EOS（修了则与 4B 基线口径不一致，不修则截断率同样高）。
50: 11. **数据位置**：工作盘只留 <100 MB 的结论产物；大体积 `.npz` 已迁到归档盘（rollout-100 / step6-0.8B 的 `.npz` 在工作盘上是 0 个，在归档盘上是 100 / 36 个）。`verify_rx590.py` 的 工作盘路径已过期（见 §5 D4）。
12. **M8 发现的真实层三处差（M9 检查清单）**：q_proj 是 1024→4096 联合投影，按 head chunk 出 Q 与 gate，attention 输出进 o_proj 前乘 sigmoid(gate)；q_norm/k_norm 是每 head 256 维 RMSNorm，在 RoPE 之前；24 层里只有 6 层（3/7/11/15/19/23）是 full_attention，其余 18 层是 linear_attention。M8 的图是 attention 核心，不含这三处。**M9 已核实三处全中**（见 layer-forward.md §1）。
13. **权重必须以 (in, out) 交图**：`mm_leaf` / 常驻叶子取 W 为 (K=in, N=out)，叶子 ne=[in, out]、数据 W.T；safetensors 的 torch 权重是 (out, in)，必须先转置。反了会在常驻图里读成打乱的权重、重建路径在 `ggml_can_mul_mat`（ggml.c:3282）abort（M9 首跑教训，见 layer-forward.md §7.1）。
14. **多张并存的大常驻图，第二张起慢 ~4.3x**：seq 128 第一个大图 12.4 ms，第二个并存的 54 ms（bind 时定下，关掉别的图不恢复；关掉第一个后下一个 bind 重新占到快位）；小图（8/32）不受影响；正确性不受影响。模型层不要默认 24 张图并存，优先单图轮换权重。底层机制未查（疑似分配器/驱动放置）。
51: 
52: ## 4. 文件清单（仓库根目录，2026-11-26 快照）
53: 
54: | 文件 | 大小 | 内容 |
55: |---|---|---|
56: | `PROGRESS.md`（本文件） | — | 唯一进度入口，持续更新 |
57: | `README.md` | 25.8 KiB，308 行 | M0：P100 盘点、590 现状、最小切口候选打分、探针输出原文 |
58: | `segment-env-and-probes.md` | 39.2 KiB，380+ 行 | M1–M3 + §4 进展：环境变量、DLL/反向/PrivateUse1 探针、参考源码清单 |
59: | `custom-op-mm.md` + `custom_op_mm_vk.py` + `custom_op_mm_output.txt` | 7.8 KiB / 14.3 KiB / 1.2 KiB | M4：mm 前向+反向 |
60: | `fp16-weight-residency.md` + `fp16_probe_vk.py` + `weight_residency_vk.py` + 两个输出 txt | 8.6 KiB / 10.4 KiB / 14.1 KiB | M5：FP16 探针 + 权重常驻 |
61: | `ops-linear-norm-glu.md` + `ops_linear_norm_glu_vk.py` + `ops_output.txt` | 9.4 KiB / 41.9 KiB / 7.5 KiB | M6：linear / RMSNorm / SiLU / SwiGLU / 全 MLP |
62: | `probe_590.py` + `probe_590_output.txt` | 6.6 KiB / 3.8 KiB | M0 的探针（约 6 秒，未加载模型） |
63: | `probe_torch_privateuse1.py` + `probe_torch_privateuse1_b.py` | 1.5 KiB / 651 B | M2 的 torch 探针 |
| `layer-forward.md` + `layer-forward-vk.py` + `layer-forward-output.txt`（+ `layer-forward-output-rerun.txt`） | 19.1 KiB / 46.2 KiB | M9：第 3 层整层前向，真实权重，ALL_PASS |
| `_m9_debug.py` + `_m9_debug_out.txt` | — | M9 调试：逐段对照（12 段全过） |
| `_m9_half.py` / `_m9_full128.py` / `_m9_order.py` / `_m9_place.py` / `_m9_place2.py` + 各输出 txt | — | M9 seq-128 慢速档调查：半图 / 隔离 / 顺序 / 放置探针 |
64: 
65: ## 5. 待用户决策清单
66: 
67: | # | 决策 | 状态 | 说明 |
68: |---|---|---|---|
69: | D1 | 最小切口 (c) 是否开工？（1-prompt 复验 + MC 数据 233+233 的 numpy cross_edmd/DMD 对比，约 10 分钟） | ⏳ 悬而未决，但已被用户方向超越 | README §7 的原推荐。实际情况：用户随后指示走 (e) ctypes / torch-Vulkan 转发路线，(c) 从未执行。建议：(c)-2 的 numpy 对比仍有独立价值（590 的 K 与 P100 的 K 的相对差异是 J 工作的下一步输入），但不再是前置条件；由用户决定是否还做 |
70: | D2 | 给 590 建独立 venv？ | ⏳ 未决 | 继续复用 llm-info-geometry 的 `.venv`（零成本，与 P100 主线共用）vs 用 `uv` 新建隔离 env（干净，但要决定装什么） |
71: | D3 | ctypes 做到哪一步为止？ | 🔄 进行中，范围已变 | 原选项：只到“backend_init + 加载 + 1 次 decode 取 logits”vs 做到“cb_eval 取 l_out 完整替代 hidden-dump”。实际情况：主线已改为 ggml 图 API 的 custom_op 路线（M4–M6），llama.dll 的 `cb_eval` 取 `l_out` 是一条平行/备选路线，不再是主线必经步骤。待用户确认：cb_eval 路线是否还投 |
72: | D4 | `verify_rx590.py` 的工作盘路径过期，是否顺手改成归档盘？ | ⏳ 未决 | 一行改动。实测：工作盘上 `wikitext_prefill` 0 个文件，70 个 `missing` 后 `FileNotFoundError: wt_000.npz`；数据在归档盘上是 233 个，没丢 |
73: | D5 | 0.8B coding benchmark 完整 rollout 跑不跑？ | ⏳ 待拍板，**建议见 §6** | 建议：**不跑完整 100 题，先跑 5 题 pilot**（约 5–8 分钟生成时间），再决定是否扩到 20 题分层对照；完整 100 题只在某个下游分析明确需要 0.8B 的 n=100 通过率分层时才跑（目前没有这样的分析） |
74: | D6 | F16 RMSNorm：接受 F32，还是自己写 F16 shader？ | ⏳ 未决（默认接受 F32） | 当前路线：RMSNorm 处激活上转 F32，其余 linear 走 F16 权重 + F32 激活。写 F16 shader 是额外工作，收益只是 RMSNorm 这一小算子的带宽 |
75: 
76: ## 6. 待决策：0.8B coding benchmark 完整 rollout（评估，2026-11-26，未执行）
77: 
78: ### 6.1 脚本口径（已读 `step2-rollout-100-tasks.py` 全文）
79: 
80: - 题源：LiveCodeBench code_generation_lite v6（`test6.jsonl`，175 题），只取 AtCoder stdin/stdout 题（112 题），按难度分层抽 100 题：**easy 26 + medium 26 + hard 48**（`livecodebench/tasks-100.json`，文件顺序=赛时顺序，确定性选取）。LeetCode 函数式题（63 题）不在本批。
81: - 生成：**裸 prompt（不套 chat template）**，贪心（`do_sample=False`），`max_new_tokens=2048`，`output_scores=True` + `output_hidden_states=True`。评分：公开测试 stdin/stdout，子进程跑，10 秒/用例，先按行 strip 精确比，不过再按 token 做 float 容差比（1e-6）；只用公开测试计分。
82: - 采集：每步 Top-256 概率+索引+`p_rest`，采样层残差流（4B 是 8 层 `[3,7,11,15,19,23,27,31]`），拉回 Fisher-Rao 速度（logits 差分，零额外算力）。每题单独存 `.txt`（生成文本原文）+ `.npz`（残差流、Top-256、生成文本、代码、通过情况）+ `summary.json`（每题用时、token 数、tok/s、Pass/Fail、拉回速度、是否截断）。**断点续跑**：`summary.json` 里已有的题直接跳过，可分块跑（`--start/--end`）。
83: - 4B 已跑完的结果（`runs/rollout-100/summary.json` 实测）：100 题，**总生成时间 9070.7 s（151.2 分钟），平均 90.7 s/题**；总 token 172,033，平均 1720 token/题；tok/s 均值 19.34。**通过 30/100：easy 23/26，medium 7/26，hard 0/48；截断 71/100**（findings §5：headline 数字主要反映终止门失效，不是能力；29 道完成题里只有 3 道真正失败）。
84: 
85: ### 6.2 改到 0.8B 需要改哪几处
86: 
87: | 处 | 4B 现状（`step2-rollout-100-tasks.py`） | 改到 0.8B |
88: |---|---|---|
89: | 模型路径（:58 `MODEL_ID`） | `models/Qwen3.5-4B` | `models/Qwen3.5-0.8B`（已在，单文件 `model.safetensors` 1,746,942,600 字节，目录总计 1,769,981,862 字节 ≈ 1.65 GiB） |
90: | 采样层（:56 `SAMPLED_LAYERS`） | `[3,7,11,15,19,23,27,31]`（32 层，8 层） | 24 层等价，例如 `[3,7,11,15,19,23]`（6 层，与 step6/step7 同口径）；残差形状注释 `(步数, 8, 2560)` 须同步改成 `(步数, 6, 1024)`；`step_states[l+1]` 索引在 24 层下仍合法（hidden_states 长度 25） |
91: | 输出目录（:60 `OUT_DIR`） | `runs/rollout-100` | **必须换新目录**，例如 `runs/rollout-100-08b`——不要复用 `rollout-100`，否则会与 4B 结果混在一起，且断点续跑逻辑会把 4B 的题当成已跑过而跳过 |
92: | 其余 | 贪心、max 2048、裸 prompt、题源、评分、Top-256 | 不用改。加载方式同款（FP16、`device_map="cuda"`、`sdpa`）；显存：4B 加载后 7.83 GiB，0.8B FP16 权重约 1.7 GB，总计约 2–3 GiB，P100 16 GB 绰绰有余 |
93: | 脚本本身 | 硬编码 4B 的 `MODEL_ID` / `SAMPLED_LAYERS` / `OUT_DIR`，没有 `--model` 参数 | 建议：**不要直接改原脚本**，复制一份改名（例如 `step2-rollout-100-tasks-08b.py`）再改三处，保留 4B 原脚本可复现；或者给原脚本加参数（改动更大，须用户同意） |
94: 
95: ### 6.3 耗时预估（两种算法，给出依据，不编数字）
96: 
97: - **算法 A（直接用 0.8B 已有实测速率）**：0.8B 在 step6-raw30（见下）上平均 **51.3 s/题**，100 题 ≈ 5130 s ≈ **86 分钟**生成时间。
98: - **算法 B（按 4B 时间 × tok/s 比缩放）**：4B 总 9070.7 s × (19.34 / 27.83) ≈ 6300 s ≈ **105 分钟**。
99: - **诚实范围：约 85–120 分钟生成时间，另加模型加载 + Top-256 计算 + `.npz` 落盘的墙钟开销**（`summary.json` 的 `seconds` 字段只是生成 `dt`，不是整题墙钟）。两种算法都有系统偏差：算法 A 的 step6 用了 BudgetForcer（`stop_after_code=16`，可能提前停）且采样层少（6 层 vs 8 层）、hook 方式不同（逐层 hook vs `output_hidden_states`），不能直接等同 step2 口径；算法 B 假设两模型每题 token 数相同，但实测 0.8B 平均 1387 token/题 vs 4B 1720 token/题，且 step2 口径下 0.8B 没有 BudgetForcer、token 数可能回升。**无法准确预估，需先跑 5 题 pilot 测速才能收窄**（pilot 本身约 5–8 分钟生成时间）。
100: 
101: ### 6.4 关键事实：0.8B 的 36 题 run 已经存在
102: 
103: `runs/step6-Qwen3.5-0.8B-raw30/summary.json`（实测，不是 30 题）：
104: 
105: - **36 题（12 easy / 12 medium / 12 hard，distinct task_id 36 个），总 1848.4 s（30.8 分钟），平均 51.3 s/题**；总 token 49,943，平均 1387 token/题；tok/s 均值 27.83、中位数 28.06。
106: - **通过 8/36（22%）：easy 7/12，medium 1/12，hard 0/12；截断 19/36（53%）**。`.npz` 在工作盘上 0 个，在归档盘上 36 个。
107: - **口径差异（不能直接当 step2 基线用）**：step6 用的是 BudgetForcer（`stop_after_code=16`，见 `step6-scaling-probe.py:130-138`），采样层 6 层 `[3,7,11,15,19,23]`，summary 行没有 `tok_per_s` / `p_rest` / Top-256 字段（只有 `pullback_mean/median/max`、`closed/close_step`）。step2 口径是 plain greedy + 8 层 + Top-256。
108: - **一个待核实的出入**：step6 文件头注释写的是“balanced 30-task subset（10 easy, 10 medium, 10 hard）”，`main()` 里也是 `select_balanced_tasks(10)`，但磁盘上的 summary.json 是 **36 行（12/12/12）**——磁盘上的 run 与当前脚本文字不符，可能是某次以 12/难度跑过。复用 step6 的 36 题结论时要注明这一点；若要以它为 0.8B 基线，先核实是哪次运行产出的。
109: 
110: ### 6.5 必要性判断（分两种目的，不要混在一起）
111: 
112: **(a) 如果目的是“拿 0.8B 的 benchmark 分数”：没有必要。**
113: 
114: - 预期分数很低且信息量小：按 step6 的分难度通过率外推到 100 题口径（easy 58% × 26 ≈ 15，medium 8% × 26 ≈ 2，hard 0% × 48 ≈ 0），**约 17/100 上下，置信区间很宽**（分母小，外推本身就不可靠）。hard 题 48 道里 0.8B 预期全灭，这 48 道跑下来主要产出的是 48 个 2048-token 截断。
115: - headline 数字不代表能力：4B 的 30/100 已经证明，截断是主导因素（71/100 截断，29 道完成题里只有 3 道真正失败）；0.8B 的截断率只会更高（step6 是 53%，step2 口径下可能更高），再跑一个 100 题的 headline 分数，对几何主线（Fisher-Rao / J / DMD）几乎没有增量信息——这些分析用的是每步分布与残差流，不是 pass 率；pass/fail 分层在 4B（n=100）和 0.8B（n=36）上都已经有了。
116: - scaling 点已经有了：step6 当初设计的目的就是 0.8B→2B→4B 的 scaling 对照，36 题已经给出了这个点；为一个更精确的 0.8B headline 分数再花 1.5–2 小时，回报很低。
117: 
118: **(b) 如果目的是“给 Vulkan 版 0.8B 做 P100 对照基线”：有必要，但不一定非要完整 100 题。**
119: 
120: - 基线本身是必需的：Vulkan 前向要证明与 torch-P100 **整模型等价**，没有同口径的 P100 对照，590 跑出来的结果无法判断是对是错。等价是逐 token 的性质——生成文本、每步 Top-256 分布、采样层残差都要能逐项对上。
121: - 但 step6 的 36 题**不能直接当这个基线**：口径不同（BudgetForcer vs plain greedy、6 层 vs 8 层、无 Top-256、无逐项对照字段），拿它去对 Vulkan 版会出现“口径差异”与“实现差异”混在一起、分不清是谁的错。
122: - 完整 100 题对“等价性”这个目的来说是过度的：5 题 pilot 就能以很高置信度区分“完全一致”与“系统性偏离”（token 级对照，5 题 × ~1400 token ≈ 7000 个 token 位置）；扩到 20 题分层对照（例如 easy/medium/hard 各取若干，约 20–30 分钟）已经足够估计 token 一致率与通过率一致性。完整 100 题只在以下两种情况才需要：① 要发表一个 0.8B 的 benchmark 数；② 某个下游分析明确需要 0.8B 的 n=100 pass/fail 分层（目前没有这样的分析，J/DMD 用的是 wikitext 与已有 coding 轨迹）。
123: 
124: ### 6.6 结论与建议（等用户拍板，不直接跑）
125: 
126: - **建议：不跑完整 100 题。先跑 5 题 pilot**（step2 口径，0.8B，复制脚本改三处，新输出目录 `runs/rollout-100-08b`，`--start 0 --end 5`，约 5–8 分钟生成时间 + 加载/落盘开销）。pilot 要验证三件事：① 脚本在 0.8B 上干净跑通（采样层、显存、残差形状）；② 实测每题秒数与 tok/s，把 100 题预估从 85–120 分钟收窄；③ 与 step6-36 重叠题的输出做 sanity 对照（同一模型、不同终止口径，预期文本不完全相同，但通过/截断模式应可解释）。
127: - **pilot 之后**：如果 pilot 是为 Vulkan 等价性服务，扩到 **20 题分层对照**（约 20–30 分钟）即可；完整 100 题暂缓，除非用户明确指定某个需要 n=100 的下游分析。
128: - **先决条件**：① 用户拍板（跑什么规模、用什么输出目录、EOS 修不修）；② 跑前重测 `nvidia-smi` 确认 P100 空闲（本次快照是 9 MiB / 0%，但那是快照）；③ 脚本复制改名、不动原脚本；④ 输出目录全新，绝不复用 `runs/rollout-100`。
129: - **执行方**：等用户拍板后由主 agent / subagent 用 `.venv` 在 P100 上跑，不在本任务里跑。
130: 
131: ## 7. 风险与未核实清单
132: 
133: - 整图 `ggml_build_backward_expand` 未测（只测了 `*_BACK` 节点本身）；bias grad 是 CPU 行求和，未接入 ggml 图；MLP 常驻版、分解式 attention 前向、0.8B 整层前向已做（M6/M8/M9）。
- seq-128 慢速档机制未查：第二张并存大图慢 4.3x 的底层原因（分配器/驱动放置？）未定位；模型层图组织（单图轮换权重 vs 多图并存）待定。
134: - ExecuTorch `coopmat_mm.glsl` 在 RX 590 Polaris 上是否可用未查；PyTorch 原生 Vulkan 在新版 torch 里的构建开关未核实；torch-directml 插件 C++ 源码未在公开树定位到。
135: - step6 文档与磁盘不符：注释/代码写 30 题（10/难度），磁盘 summary 是 36 题（12/难度）——复用前需核实是哪次运行产出的。
136: - 0.8B 100 题耗时预估是 85–120 分钟（±30%），须经 5 题 pilot 校准。
137: - J_decode 已冻结（D1=d 三块分开存、D2=b、D4 skip_first=16），N466 BP run 已完成（rel_fro 0.347→0.244），P100 空闲——J_decode 生成+筛选现在可以排期，但与本项目（torch-Vulkan）是两条并行线，不要混在一起排。
138: 
139: ## 8. 更新 2026-11-26：黄金测试题已定（D5）
140: 
141: - 黄金题：abc390_b（Geometric Sequence，easy），历史通过 3/3，8.7 秒，257 个新 token，未截断，close_step=3。完整测试包见 golden-task-1.md；**不重跑 P100，用历史记录当基线**（用户纠正）。
142: - D5 状态：黄金题已定；完整 100 题仍不跑；5 题 pilot 的建议不变，但 1 题黄金测试优先于 5 题 pilot——Vulkan 整层前向跑通后先跑这一题。
143: - 30 vs 36 出入已解决：原始 30 题（每难度前 10 题）+ 两次 topup（+abc392_a、abc394_d → 32；+abc392_b、abc395_c、abc391_f、abc391_e → 36），36 行同协议、无重复 task_id。§7 里“复用前需核实”那一条已闭环。
144: 

## 9. 调试指引（用户补充，2026-11-26）：拼装出 bug 时先对参考，不改算子

万一拼装有 bug，参考这三条通路（按优先级）：
1. **CUDA 那边的连接通路**——P100 上 transformers 跑 Qwen 的那套：AutoModelForCausalLM 的 Qwen 模型代码里 embedding→各层→norm→lm_head 是怎么连的，层内残差、RMSNorm 位置、QKV/O、gate/up/down 的顺序与形状，以它为准。
2. **llama.cpp 里 Qwen 具体的模型代码（C++）**——llama.cpp 的 Qwen 实现是另一份独立的连接通路对照，重点看 attention / RoPE / MLP 的接法。
3. **Hugging Face 那边的 Python 推理引擎**——transformers 的 Qwen Python 实现，同样是连接通路的参考。

原则：出 bug 先对这三份参考找接法差异，不要先改算子本身；三份参考互相印证，仍对不上的地方再停下来报岔路。

## 10. Linear attention 摸底（2026-11-26，M12）

- 算法：Gated DeltaNet（`Qwen3_5GatedDeltaNet`，modeling_qwen3_5.py :500；chunk_size=64 / 递推双实现）。18 层 linear_attention，第 0 层权重 14 个 key（`in_proj_qkv` (6144,1024)、`in_proj_z` (2048,1024)、`in_proj_a/b` (16,1024)、`conv1d` (6144,1,4)、`A_log`/`dt_bias` (16,)、`norm` (128,)、`out_proj` (1024,2048)），attention 部分 10,543,264 元素（full 层的 1.44×）。无 RoPE / q_norm / softmax / mask；QK 用 L2-norm + q×1/√128；门控是 RMSNormGated（norm 权重不用 +1）。
- 前向路已探通：ggml 融合算子 `ggml_gated_delta_net`（S_v=128 命中 Vulkan d128 档）+ `ggml_ssm_conv` + `ggml_l2_norm` 在 RX 590 上 `supports_op=True`，小探针（`_la_gdn_probe.py`，随机张量，未加载模型）对 torch 递推参考：GDN T=8 输出 3.7e-09 / T=128 输出 1.5e-08（compute 1.95 ms），SSM_CONV 7.5e-09，L2_NORM 6.0e-08，全过。陷阱：ggml state 的 ne0 是 v 维、ne1 是 k 维（与 torch 转置，探针证实）；GDN 内部自带 1/√S 缩放，不要重复缩放。
- 反向缺口：`ggml_compute_backward`（ggml.c :6651）的 case 列表里没有 GATED_DELTA_NET / SSM_CONV / L2_NORM / CUMSUM / SOLVE_TRI，default 是 `GGML_ABORT("unsupported ggml op for backward pass")`——融合路径与 chunkwise 分解路径都走不通整图 backward_expand。唯一可能走通的是逐 token 递推分解（只用有 case 的基础算子，llama.cpp `build_delta_net_autoregressive`），待 M10 子进程探针实证。
- 推荐顺序：(a) 融合算子做第 0 层真实权重前向 → (b2) 逐 token 递推图做 decode + 反向探针 → (b) chunkwise 只当 fallback。估计：线性层 prefill 约 3.1–3.7 GFLOP/层（seq 128）、约 10–20 ms/层；decode 约 0.5 GFLOP/token 全模型。没有更简单的等价实现（不能跳层、不能用 full_attention 图代替）；备选退路是 18 层先放 torch CPU（不推荐当主线）。
- 详见 `linear-attention-scope.md`（算法、权重表、三份参考对照、三种路径评估、推荐顺序、待核实清单）。

## 11. Step 1：第 0 层 GDN 真实权重前向（融合 (a) 路，2026-11-27）

用户已拍板岔路选 (a) 路，并加方向修正：一整张图包含所有层，先跑通全部前向。本步是整图前的最后未验证部分——18 层线性注意力里唯一没用真实权重跑过的部分。

- **Verdict：ALL_PASS=True。** 详见 [layer0-gdn.md](layer0-gdn.md)。
- **关键数字**：常驻 seq 8/32/128 max_abs 4.08e-06 / 1.42e-05 / 7.39e-06（tol 2e-03）；真实 embedding 输入 1.75e-05 / 1.85e-05；中位数 3.21 / 8.42 / 13.23 ms；重建基线 205 / 184 / 223 ms；28 节点；F32 权重 82.2 MiB；bind 约 210 ms。
- **接法**：transformers 为准 + llama.cpp `build_layer_attn_linear` / `build_conv_state` / `build_delta_net_fused` 照抄；qkv reshape→transpose→concat 前补 3→ssm_conv→silu；view_4d nb1=512、nb2=24576，Q/K/V 偏移 0/8192/16384；GDN K=1，输出 view 取前段；门控 norm 权重原样无 +1；q 不预缩放（GDN 内部自带 1/√128）。新节点（concat/view_4d/reshape_4d/ssm_conv/GDN/l2_norm/softplus/cont_2d）经子进程重建探针一次通过（T=8，4.08e-06），无接法 bug。
- **实测值**：`A_log` / `linear_attn.norm.weight` 在 safetensors 里是 **FP32**（其余权重 BF16）；`ssm_a = -exp(A_log)` 首值 -1.294，第 9 head 仅 -0.00137。
- **慢速档**：本步三档先后 bind、先 close 再建下一档，seq 128 的 13.23 ms 是快档，未复现 M9 的慢速档（那是多张大图并存时出现的）。Step 2 单张整图预期同样不在慢速档里，届时实测验证。
- **Step 2 前要算的数**：全模型约 700 节点（18×28 + 6×31 + embedding/norm/lm_head 约 10 个）；F32 权重全常驻约 3.5 GB vs F16 权重约 1.65 GB（M5/M7 的 F16 权重模式已验证通过，两条路都通，Step 2 开工前定）；seq 128 激活显存另算。
- **未做（留给 Step 3）**：decode 形态——T=1 时 GDN 新 state 与 conv 历史写回叶子（llama.cpp 用 `ggml_cpy` 写回 recurrent cache）；本步 prefill 初态为 0、state 段丢弃。

## 12. Step 2：单张整图前向（2026-11-26 19:56 EST，重跑）

- **Verdict：ALL_PASS=False。** 30 项检查里 29 项通过，唯一失败是 T=336 全量 logits max_abs 1.379e-02 > 预注册容差 1e-2（超 38%，max_rel 9.134e-03）。详见 [full-model.md](full-model.md)。**Step 3 未启动，等用户定岔路（见末尾）。**
- **Bug 修法（上一任崩溃点）**：`full-model-vk.py:1203`，torch 张量 `argsort()[::-1]` 负步长切片报 `ValueError`；改为 `argsort(descending=True)[:5]`，只改一行，文件 59,801 → 59,810 字节。grep 确认无第二处：其余两处 `[::-1]` 都是 numpy（1120 行 `np.argsort`、1202 行 vk 侧 numpy）。重跑后三档 `top5_overlap=5/5`。
- **关键数字**：F32 全常驻 752,393,024 参数 = 2.803 GiB（`weight_MiB=2871.2`），节点数 **651**，bind 4316 / 4542 / 4765 ms，alloc 172 / 206 / 442 ms；显存 T=8 7367→4427、T=32 7294→4206、T=336 7294→1636 MiB。F16 未选：只在 MLP/linear mul_mat 上验证过，GDN 投影 / ssm_conv / get_rows(F16) / lm_head(F16) 未验证，约 700 节点一次引入会混淆误差来源；F16 仍是 F32 bind OOM 时的文档化 fallback（本次未启用）。
- **三档对照（torch CPU F32 参考，tol 1e-2）**：hidden 8.059e-04 / 1.355e-03 / 3.205e-03 全过；logits 2.211e-03 / 4.773e-03 / **1.379e-02（仅 T=336 失败）**；Top-1 末位 198 / 220 / 271 全一致，全位置一致率 1.0000，Top-5 5/5；采样层 L3–L23 8.96e-05 ~ 3.21e-03 全过；swap 重跑 diff 精确 0.0 三档。误差随 T 系统性增长，采样层误差比 hidden 小一个量级，累积主要在深层/lm_head。
- **时延（中位数）**：T=8 58.27 ms（set 0.21 / compute 51.54 / get 6.20）；T=32 130.68 ms（0.20 / 132.82 / 18.35；一次 209.19 ms 离群 max）；T=336 536.59 ms（0.23 / 349.43 / 169.48，get 占 32% 是 334 MB logits DtoH，预期内）。torch CPU 参考 385 / 724 / 3504 ms。
- **慢速档结论：单张整图不在慢速档。** compute 对 M9 单层×24（12.62 ms×24 = 302.9 ms）：T=336 compute 349.43 ms 是 1.15 倍，T=8/T=32 分别是 0.47 / 0.77 倍；远非慢速档的 4.3 倍（约 1300 ms 量级）。M9 慢速档是多张大图并存的组织方式问题，本步单图已证实不在其中。
- **失败项复核（只读 `.npz`，未重跑模型）**：`full-model-prefill-336.npz` 19,275,620 字节，10 个 key 核对无误；末位 Top-256 idx 重叠 256/256，probs 最大差 1.95e-04，Top-1 均为 271（概率差 1.6e-05），Top-1/Top-2 间隔 0.316（约误差的 23 倍）。结论：超差是全量 logits 绝对误差单项，argmax 未翻转，贪心功能门全过。最大误差的位置/token 未定位（全量 logits 未落盘），记为开放问题。
- **岔路（等用户定，Step 3 停在这里）**：(a) 接受为有条件通过，继续 Step 3（贪心只依赖 argmax；风险是长链累积，Step 3 逐 token 对照本身就是检验）；(b) 先补诊断跑定位最大误差位置/token；(c) 查长序列累积误差来源（先对三份参考，不改算子）；(d) 轮换 fallback **不适用**——本项失败与单图/轮换无关，轮换解决的是显存/慢速档，两项单图都已通过，不要为此悄悄轮换。
- **文件**：`full-model-vk.py`（59,810 字节）、`full-model-output.txt`（9,072 字节，末行 `ALL_PASS=False`，退出码 1）、`full-model-prefill-336.npz`（19,275,620 字节）、`full-model.md`、`_diag336.py`（只读复核脚本）。

## 13. 诊断 (b)：T=336 logits 最大误差定位（2026-11-27，用户选 (b)）

- **结论：系统性偏差，不是孤立点；不是 lm_head，不是接法错误。** 详见 diag-336.md。诊断完停下，等用户定 Step 3，未放宽容差。
- **定位**：最大误差 1.3788e-02 在 pos 327、token 443（' N'），ref +14.5268（该行 rank 17）、vk +14.5130；次大 1.2340e-02（pos 327，tok 45，rank 147）；>0.01 仅 6 / 83,435,520 个元素，>0.005 共 6,424 个，前 30 名全 ≥8.6e-03（后段约 9e-03 的平台）。
- **随位置系统性增长**：pos_max median 1.95e-03（0–32 档）→ 5.22e-03（320–336 档）；三档 max 2.211e-03（T=8）→ 4.773e-03（T=32）→ 1.379e-02（T=336），平滑无断崖。同一 token 在其余位置基本正常（tok 443 其余位置中位数 −2.37e-04、>0.005 仅 1.2%）——误差是位置特异的，不是 token 特异的。
- **lm_head 隔离**：torch 从 VK 最终 hidden 重算 logits vs vk_logits 只差 4.01e-05（T=336），vs ref_logits 则为全量误差 1.379e-02；从 ref hidden 重算 vs ref logits 精确 0.0。误差 100% 在最终 hidden 之前，lm_head 核本身基本精确。
- **机制**：err = dHf · E_tok（逐项核对到 1e-6）；pos 327 的 dHf_rms 2.453e-03（中位数 1.332e-03 的 1.8 倍）× cos −0.263 × |E_443| 0.669 = −1.379e-02。最终-norm hidden RMS 随位置增长约 2.4 倍（6.65e-04 → 1.60e-03），与逐位置 logits max 相关系数 0.895；采样层在最差位置都很小（L3–L23 ≤6.39e-04），是 24 层累积的弥散误差。接法错误的反证不成立（T=8 仅 2.2e-03，采样层全 ≤1.75e-03）。
- **建议（只建议，不执行）**：推荐 (a) 接受为有条件通过，继续 Step 3——贪心只依赖 argmax，Top-1 全位置一致 1.0000，末位 Top-1/Top-2 间隔 0.316 是误差的 23 倍，最差 token 概率权重约 Top-1 的 0.08%；风险是 decode 延到约 593 token 后误差外推约 8e-03，Step 3 的逐 token 对照本身就是检验手段，若前几十 token 内出现分歧再回头做 (c)。(c) 查累积来源只在 (a) 被证伪或用户要求坐实 1e-2 容差时才需要。(d) 轮换仍不适用。
- **文件**：`diag336_full.py`、`diag-336-output.txt`（DIAG_DONE）、`diag336_follow.py`、`diag-336-follow-output.txt`（FOLLOW_DONE；跟进脚本两次加载报错只改了脚本本身：safetensors 键名、`BF16→numpy` 须经 torch 中转）、`diag-336-full-logits.npz`（670,239,280 字节，全量 vk/ref logits + hidden）、`diag-336.md`。

## 14. CUDA 三方对照：P100 前向 vs CPU vs Vulkan（2026-11-27，用户授权 P100 运行）

- **Verdict：Vulkan 显著更差，不是同量级。** 详见 [cuda-vs-cpu-vk.md](cuda-vs-cpu-vk.md)。**Step 3 仍未启动，等用户定岔路（见末尾）。**
- **方法**：`cuda-full-model.py` 导入 `full-model-vk.py`（一字未改），复用同一份 torch 参考代码、同一权重（BF16→F32）、同一 token 序列（`default_rng(1234)` T=8 先抽、T=32 再抽、T=336 黄金题），只把设备换成 P100 CUDA；TF32 显式关闭（matmul/cudnn 均为 False），F32 是真 FP32。P100 跑前快照空闲（9 MiB / 0%），Step 2 期间占卡的 J_decode（PID 56108）已不在，无并跑。Vulkan 侧未重跑，复用 `diag-336-full-logits.npz`。
- **地基校验**：新鲜算的 CPU T=336 与 diag npz 的 ref hidden/logits 对比 max_abs **精确 0.0**——本轮 harness 与 Step 2 的 CPU 参考逐 bit 一致。
- **关键数字（T=336，tol 1e-2）**：CUDA-vs-CPU hidden 8.345e-06 / logits **8.214e-05**（全过）；VK-vs-CPU hidden 3.205e-03 / logits **1.379e-02**（复核与 Step 2 一致）；VK-vs-CUDA hidden 3.201e-03 / logits 1.377e-02（三角闭合，CUDA≈CPU）。倍数：hidden max_abs **384.1x**、hidden rms 188.5x、logits max_abs **167.9x**、logits rms 170.8x、logits mean_abs 167.3x。T=8/32：CUDA-vs-CPU logits 3.147e-05 / 4.041e-05，VK 上报值 2.211e-03 / 4.773e-03（约 70 倍 / 118 倍）。
- **增长模式不同**：CUDA-vs-CPU 随 T 基本平坦（logits 3.1e-05→4.0e-05→8.2e-05；逐位置分箱 2.67e-05→3.15e-05；dHf RMS 全程 ~7e-06）；VK 随 T/随位置/随深度累积（logits 2.2e-03→4.8e-03→1.38e-02；dHf RMS 6.65e-04→1.60e-03，2.4 倍）。CUDA-vs-CPU 最大误差 8.2e-05 且前 6 名全在 pos 44，阈值 >0.002 的元素为 0。
- **定位**：VK-vs-CUDA 最大误差与 VK-vs-CPU 同一位置/token（pos 327、tok 443，1.3769e-02；前 6 名逐项对应）。lm_head 隔离：CUDA 重算 vs 自身 logits 3.242e-05、vs ref 8.106e-05，VK 复核 4.005e-05（诊断值 4.01e-05）——lm_head 不是嫌疑对象，三方都不是。采样层：VK 在每一层都比 CUDA 大 88–384 倍（L3 379x → L23 384x），两方都随深度累积约 7 倍；注意采样层全是 full 层，18 个 GDN 层无采样点。
- **结论**：“1.38e-02 是平台间 F32 求和顺序的普遍水平”**已被证伪**——CUDA 同样换了求和顺序只能做到 8e-05。诊断的解释（24 层累积 + F32 求和顺序）作为全部解释不成立；它可能仍是机制的一部分，但缺一个约两个量级的额外误差源。
- **岔路更新（等用户定）**：(a) 有条件通过暂缓——其前提（超差只是普遍跨平台噪声）已不成立；**先查 (c)**（逐层定位：24 层都要，GDN 层另测；单算子探针：mul_mat / rms_norm / rope / softmax / GDN 融合算子；任何解释必须同时解释“为什么 CUDA 只有 8e-05”）。功能门仍全过（Top-1 全位置一致 1.0000，Top-5 5/5，末位 Top-1/Top-2 logit 间隔 0.8745；full-model.md §5 的 0.316 是同一事实的概率单位），所以 (a) 并非不能做，只是理由降级为“功能上暂时够用”——若用户仍选 (a)，Step 3 的逐 token 对照就是检验手段。
- **文件**：`cuda-full-model.py`、`cuda-full-model-output.txt`（末行 `CUDA_DONE`，退出码 0）、`cuda-prefill.npz`（432,805,692 字节）、`cuda-compare.py`、`cuda-compare-output.txt`（末行 `COMPARE_DONE`，退出码 0）、`cuda-preflight.py`（`PREFLIGHT_OK`）、`cuda-vs-cpu-vk.md`。


## 15. (c) 逐层定位：误差源已定位到 full 层 attention S 矩阵乘法的 FP16 转换（2026-11-27）

- **Verdict：误差源找到。** 详见 [layerwise-diag.md](layerwise-diag.md)。**未修模型、未做 Step 3、未放宽容差；下一步是修法（§6）+ 同口径验证，等用户定。**
- **方法**：`shoulder2shoulder-vk.py` 同一进程内 torch CPU F32 + ggml Vulkan DLL 肩并肩跑 Qwen3.5-0.8B（T=336 黄金题），内存中逐层、逐张量比对（中间张量用 `ggml_cont` 额外输出取回）；方法验证：多输出 sink vs 单输出重建精确 0.0、整图复现 vs diag npz 全 0.0、链式单层图 vs 整图采样层全 0.0。另注：`probe_s2s.py` 与主脚本须共用同一份 `full-model-vk.py` 模块对象（`fm = ps.fm`），否则 `GgmlInitParams` 类冲突、`ggml_init` 报 `ArgumentError`（命中一次，已修）。
- **Phase 0 权重审计（用户补充点）：无问题。** `weight-check.py` 独立原始解码 safetensors 字节，四项逐 key 对比全是精确 0.0：dtype 普查（488 keys，320 text，F32 36 = 18×A_log + 18×norm，F16 0）、torch `.float()` vs 原始解码、load_all_weights vs 原始解码、torch 侧 vs ALL、VK 叶子取回 vs ALL（含 embed 叶子）。torch 与 Vulkan 消费同一份 bit-identical F32 权重。
- **逐层曲线（24 层全采）**：新误差只在 full 层注入——隔离误差 GDN 层 1.2e-06–5.7e-05，full 层 2.0e-04–1.49e-03（最大 L23 1.49e-03，其次 L3 4.56e-04、L19 4.16e-04）；GDN 层透传 + 轻微放大（深层约 1.2–1.6 倍/层），最大单步累积跳变在 L21（+7.74e-04，GDN 放大事件）；累积 2.6e-05 → L3 4.5e-04 → L15 4.7e-04 → L16–L21 加速至 3.08e-03 → L23 3.205e-03。修正 (b) 旧结论：额外误差不是“每层都有”。
- **层内逐张量（L23/L3 全表，6 层 full 层关键张量）**：第一个超差算子是 **S = mul_mat(Kp, Qp)**——输入 rope 误差 ~1e-04 → S 原始误差 **0.24–0.31**（L3 2.72e-01、L7 2.43e-01、L11 2.92e-01、L15 3.03e-01、L19 2.66e-01、L23 3.07e-01），相对 rms 误差 7.089e-04，随位置平坦；下游 softmax 1.0–1.4e-03 → PV 最高 5.5e-02（L15）→ RMSNorm（post）放大 4–21 倍/层 → MLP → 层 out。RoPE 是次级跳变（1.17e-04，随位置增长，corr 0.682），GDN 递推本身衰减（gdn 输出 ≤4.5e-05）。
- **决定性探针（`probe_s2s2.py`，L23 真实值）**：连续叶输入 S 4.27e-04；permute view 输入 S **3.07e-01**（只差输入是否连续）；`cont(permute)` 后 S **4.27e-04**；完整图路径 3.07e-01；rope 单独 1.17e-04。单算子探针其余全部干净：线性 matmul ~1e-05、rmsnorm 5.7e-06、softmax 3.6e-07、mm_pv 7.2e-06、K-scaling（K=256→3584：2.7e-07→3.7e-06）。
- **源码核对（只读，`llama.cpp/ggml/src/ggml-vulkan\ggml-vulkan.cpp`）**：`ggml_vk_mul_mat_q_f16`（:9165）对非 dim01-contiguous 的 F32 输入先转 FP16 再乘（:9206–9252）；`Qp`/`Kp` 为 permute view（`nb1=8192` vs 稠密 1024），双双被转 FP16。S 是模型里**唯一**两个输入都是非连续 view 的 matmul——其余 matmul 全部连续走 F32 路径。这解释了为什么 CUDA 只有 8e-05（cuBLAS 无此路径），“求和顺序”作为全部解释至此彻底出局。
- **修法建议（未执行）**：S 之前对 `Qp`、`Kp` 做 `ggml_cont`（与现有 `v_cont` 同一做法），探针 D 已证实误差回落 700 倍；修后重跑同一口径（隔离 + 累积 + 整图）验证，预期整图回到 ~1e-04 尺度，不可直接宣称通过。RoPE 的 1.2e-04 是次级效应，修后若有残余再查。
- **文件**：`shoulder2shoulder-vk.py`、`shoulder2shoulder-output.txt`（`SHOULDER_DONE`，60,895 ms）、`shoulder2shoulder.npz`（224,379,564 字节）、`probe_s2s.py`、`probe_s2s-output.txt`、`probe_s2s2.py`、`probe_s2s2-output.txt`（`PROBE_S2S2_DONE`）、`analyze_s2s.py`、`analyze_s2s-output.txt`、`weight-check.py`、`weight-check-output.txt`、`layerwise-diag.md`。


## 16. 修法：S 之前对 Qp、Kp 做 ggml_cont — 验证通过，Step 2 全尺寸达标（2026-11-27）

- **Verdict：PASS。** 详见 [fix-cont.md](fix-cont.md)。用户 2026-11-27 04:38 选定修法；只改 S 之前两行 `ggml_cont`，未改权重/RoPE/GDN/其他算子；**未开始 Step 3，等用户定。**
- **修法**：`full-model-vk.py:419-423`（`layer_graph_nodes` 共享建图，整图 + 肩并肩同走这一处）、`layer-forward-vk.py:515-519`、`attention-rope-vk.py:352-356`，各一处，5 行插入（注释 + `Qp = b.ggml_cont(ctx, Qp)` + `Kp = b.ggml_cont(ctx, Kp)`），与现有 `v_cont` 同一写法。`patch_cont_fix.py` 记录并断言每文件恰好 1 处。
- **验证（同口径，torch CPU F32 ref，default_rng(1234)，T=8/32/336）**：两路独立验证数字完全一致——肩并肩 `fix-s2s-output2.txt`（`SHOULDER_DONE`，61.7 s）与整图重跑 `fix-full-model-output.txt`（`ALL_PASS=True`），T=336 hidden/logits 均为 3.395e-04 / 2.135e-03；肩并肩 npz 交叉核对 `whole_hidden_max=[0.00033951]`、`whole_logits_max=[0.00213528]`。
- **整图修前 → 修后（max_abs，tol 1e-2）**：T8 hidden 8.06e-04 → 1.726e-04，logits 2.21e-03 → 1.352e-03；T32 hidden 1.36e-03 → 7.365e-04，logits 4.77e-03 → 1.927e-03；**T336 hidden 3.21e-03 → 3.395e-04（9.4x），logits 1.38e-02 → 2.135e-03（6.5x）——T336 logits 回到 tol 内，余量 4.7x**（修前超 38%）。Top-1 全位置一致 1.0000、Top-5 5/5（三个尺寸全过），采样层 L3–L23 全过，swap 重跑差值 0.0，末位 Top-1 不变 198/220/271。时延 T336 中位 560.29 ms（修前 536.59 ms，+4.4%，两次 cont 拷贝 ×6 层约 +24 ms 计算，可忽略）。
- **逐层隔离（T=336）**：full 层 iso 2.0e-04–1.49e-03 → **1.7e-06–1.29e-05（约 100x）**，L23 1.49e-03 → 1.287e-05（116x）；GDN 层 iso 不变（1.2e-06–5.7e-05，最差 L10 5.734e-05）；累积链 L23 3.205e-03 → 3.395e-04；最大累积跳变改在 L23（+8.488e-05），隔离最差改在 L10（GDN）——最差层不再是 full 层；链式单层图 vs 整图采样层全 0.0。
- **残余误差**：T336 hidden 3.395e-04 / rms 1.306e-05，logits 2.135e-03 / rms 1.095e-04；仍约 26x CUDA（logits 8.214e-05）、41x CUDA（hidden 8.345e-06），但在 tol 内。残余主因改由 GDN 层累积 + RMSNorm 放大（§15 结论不变）；(c) 预测“整图回到 ~1e-04 尺度”只在 hidden 上成立（3.4e-04），logits 2.1e-03 比期望高一个量级——修法兑现了“S 误差消失、每 full 层 ~100x”，没让 Vulkan 追平 CUDA。RoPE 次级 1.17e-04 修后未单独重测（P3 探针改以最差层 GDN L10 为目标，无修后 full 层 mm_scores 探针；单 full 层 iso ≤1.3e-05 已框住 RoPE+S 合计贡献）。P3 的 `conv: 1.122e+01` 是探针伪影（同层图内 conv 误差 1.1e-05、gdn_fused 2.4e-08，P3 conv 探针用了零 conv 历史的错位参考），不是模型误差。
- **运行事故（已记录）**：每次 `Start-Process` 后台启动都会在 MCP 客户端侧耗时 ~40–46 s（45 s 断开），服务端疑似重放启动命令，每次多出一个 `system python (python.exe)` 的同脚本副本进程，与 venv 主进程争 GPU/共写同一输出文件。第一次肩并肩尝试因此在 P2 L21 处中断、无 `SHOULDER_DONE`、无 npz 写出；杀掉副本后干净重跑通过。教训：启动后立即查 `Win32_Process`，先杀 `system Python` 副本再等结果。修前产物已备份为 `*-pre-fix.*`（肩并肩 npz/输出、整图 npz/输出）。
- **文件**：`fix-cont.md`、`fix-s2s-output2.txt`、`fix-full-model-output.txt`（`ALL_PASS=True`）、`patch_cont_fix.py`、`shoulder2shoulder.npz`（修后 347,509,438 字节——比修前 224,379,564 字节大是因为最差层改成 GDN L10/L14，其逐张量转储更宽，不是损坏）、`full-model-prefill-336.npz`（修后 19,275,620 字节）。

## 17. Step 3：黄金题 abc390_b 贪心解码 — 590 三版对照全部逐 token 复现基线（2026-11-27）

- **Verdict：PASS。** 详见 [step3-golden.md](step3-golden.md)。T=1 解码图一次建成、一次通过；三版（raw / Qwen 模板 / OpenAI 风格）全部逐 token 复现各自基线，无分歧。
- **解码图（新文件 `step3-golden-decode-vk.py`，`full-model-vk.py` 一字未改）**：单张常驻图 M=1，669 节点。Full 层每层 K/V 缓存叶 `[256, Tmax, 2]` + 当前 token K/V 以 concat 拼成 S/PV 最后一行（stale 缓存列 mask `-inf` 盖住）；每步后 host 把当前 K（rope 后）/V 写回缓存列。GDN 层每层独立 conv 历史叶 `[3, 6144]` + state 叶 `[128, 128, 16]`，每步后 host 写回（新 conv 历史 = conv_input 最后 3 行；新 state = fused GDN 输出 flat offset `2048*M` 处的 state 段 memcpy）。S 前 Qp/Kp 照样 `ggml_cont`。
- **验证（每版先 prefill 再逐 token 喂 prompt 对照）**：四次运行 Top-1 一致率全部 **1.0000、0 翻转**，logits max_abs max 1.101e-04（raw）/ 1.459e-04（Qwen）/ 1.385e-04（OpenAI 390）/ 1.116e-04（OpenAI 388）。
- **三版 abc390_b**：raw 257 token **3/3 PASS**，think close_step=3，与历史逐 token 全同（first_div=None，Top-256 overlap 均值 255.6/256，文本逐字相同）；Qwen 模板 823 token FAIL 1/3，think 全程缺席（closed=False），与 P100 基线文本逐字相同；OpenAI 风格 416 token FAIL 1/3，think 回来了但为空（`<think>\n</think>`，close_step=2，3 token），与 P100 基线逐 token 全同（first_div=None）。附带 abc388_b OpenAI 版：382 token FAIL 0/2，同样逐 token 全同。
- **第三版结论**：OpenAI 风格模板让 think 块回来了（两题 closed=True、close_step=2），但通过率没有比 Qwen 模板高（abc390_b 都是 1/3，abc388_b 都是 0/2）——两版失败原因逐字相同，都是生成代码 `a[i+1]/a[i] != a[i+1]/a[i]` 自比较恒假。
- **更正 golden-task-1.md §5.4**：历史 257 token 的终止实际是 EOS（末位 token 248044，历史 npz 与 590 run 一致），不是 BudgetForcer 的 code+16（forcer 停表点本该在 272）。
- **耗时**：590 中位 ~82 ms/步（~12.2 token/s）；total：raw 64.8 s、Qwen 115.8 s、OpenAI 390 78.4 s、OpenAI 388 83.8 s。解码 bind ~3.7 s。P100 OpenAI 基线是本任务新跑的（空闲时，baseline only，未抢卡）；Qwen 模板 P100 基线复用另一 agent 已完成的 run，未重复跑。
- **文件**：`step3-golden.md`、`step3-golden-decode-vk.py`、`compare_step3.py`、`openai-template-baseline.py` + `runs/openai-template-baseline/`、每版 `step3-{raw,qwen,openai}-abc390_b.{txt,npz}` + `-summary.json` / `-validation.json`、`step3-openai-abc388_b.{txt,npz}`、prefill 对照 `step3-prefill-*.npz`。

## 19. M10：整图 ggml_build_backward_expand 探针 — 整图在 L23 gate sigmoid 处 abort（2026-11-27）

- **Verdict：整图反向 expand 不通；第一 abort 点是 UNARY SIGMOID，不是 attention。** 详见 [m10-backward-expand.md](m10-backward-expand.md)。14 个探针各自独立子进程（abort 只杀子进程），5 PASS / 9 ABORT。整图 T=8（真权重，651 节点，292 param 叶，loss=sum(logits)）：`ggml_compute_backward: unsupported unary op for backward pass: SIGMOID` / `ggml.c:7096: fatal error`，rc=3221226505；从 loss 倒着走，lm_head/final norm/L23 MLP/o_proj 全有反向，第一个撞上的是 L23 的 `gate_sigmoid`。单 full 层最小复现同一 abort；单 GDN 层 abort 在 `GATED_DELTA_NET`（ggml.c:7127）。
- **更正此前假设**：`GGML_OP_SOFT_MAX_EXT` 在此 ggml 里根本不存在（ggml.h 只有 SOFT_MAX :531）；`ggml_soft_max_ext()` 建的是 `GGML_OP_SOFT_MAX`，反向 case 有（ggml.c:6983，经 `ggml_soft_max_ext_back`）。`full-softmax` 前缀 PASS（fwd 24 / bwd 54）是实测证据——scores/softmax/PV 整条 attention 通路反向全通。旧 FLASH_ATTN_EXT 是老版 fused attention 的 op，本图没用。
- **Blocker 清单**：full 层唯一 blocker 是 SIGMOID（每层 1 处，gate）；GDN 层 4 个（倒序撞上顺序）：GATED_DELTA_NET、L2_NORM（q/k 各 1）、SSM_CONV、SIGMOID（beta）；MUL_MAT_ID 反向 abort 已确认但图里没用，不管。干净的：mul_mat、rms_norm、RoPE、soft_max、GLU（SWIGLU）、UNARY SILU/SOFTPLUS、CONT/RESHAPE/VIEW/PERMUTE/TRANSPOSE、GET_ROWS、SUM（前缀 full-scores fwd 23/bwd 52、gdn-qkv fwd 6/bwd 12 均 PASS）。
- **绕过方向（先易后难）**：(1) SIGMOID 前向分解 `1/(1+exp(-x))`（EXP/DIV/ADD/NEG 反向全有），改两处建图即可让 6 个 full 层全通，GDN 的 beta 也通——下一步最便宜的动作；(2) L2_NORM 前向分解 `x*rsqrt(sum(x^2)+eps)` 或手写 VJP；(3) SSM_CONV 拆成 4 抽头移位相加或手写转置卷积 VJP；(4) GATED_DELTA_NET 是硬骨头：手写 VJP / 前向分解递推 / ggml 前向 + torch 重算 GDN 段反向三选一。SIGMOID 修掉后整图下一站是 L22 的 GDN。
- **附带：干净子图的反向在 Vulkan 上真能跑**（mlp-mini）：expand fwd 11 → bwd 28 节点，forward/backward compute status 均为 0，forward max_abs 5.96e-07、grad(Wd) max_abs 1.43e-06（torch autograd 为 ref，tol 1e-4）。小注：bwd 图 28 节点里 `supports_op` 判 3 个 false 但 compute 仍为 0（偏保守，以 compute status 为准）；loss grad 须手动置 1（expand 只建图，grad_acc 未初始化）。
- **方法坑（第一轮 13 个图探针全灭的原因）**：`ggml_set_param` / `ggml_set_loss` 必须在 `ggml_build_forward_expand` 之前调——建图时才按 PARAM flag 把叶分进 `nodes`，事后补 flag 不重新分类，expand 以 `ggml.c:7267` “no trainable parameters found” abort。修后第二轮 14/14 按预期分流。API 是 3 参数版 `ggml_build_backward_expand(ctx, cgraph, grad_accs)`（ggml.h:2811），用法抄 `test-backend-ops.cpp:1702-1703,1773-1774`。T=32 没跑（T 只改形状不改算子清单）。未跑 P100，未动 J_decode，`full-model-vk.py` 未改。
- **文件**：`m10-backward-expand.py`（`--probe` / `--run-all`）、`m10-output-<probe>.txt`（14 个）、`m10-backward-expand-output.json`、`m10-backward-expand.md`。


## 20. M10b：ggml 反向补齐 + Vulkan–CPU 肩并肩逐张量比对（2026-11-27）

- **Verdict：反向 op 全部补齐，整图 expand + backward compute 在 T=8/T=32 跑通；前向、hidden grad、1-D grad、dcore（迭代后）达标，2-D 权重 grad 未达 1e-3 相对目标（中位 ~1e-02，最差 1.6e-01），实测照实报、不硬凑。** 详见 [m10b-backward-complete.md](m10b-backward-complete.md)。`full-model-vk.py` 未改；未改 StreamMoE / llm-info-geometry / llama.cpp；未跑 P100；未动 J_decode；CUDA 未拉（§8 原因）。
- **补法（前向分解，ggml 源码未动）**：SIGMOID = `1/(1+exp(-x))`（NEG/EXP/ADD/DIV）；L2_NORM = `x/sqrt(sum(x^2)+eps^2)`（ggml 原定义是 `x/max(||x||,eps)`，eps 是 norm 下限不是加在平方和里——`||x||>>eps` 时两者相对差 ~1e-12）；SSM_CONV = 4 个 `view_2d` 抽头 × 广播 MUL + ADD，再 transpose + `ggml_cont` 落到连续 `[6144, M]`（`GGML_OP_CONCAT` 无反向，`conv_in` 用 `ggml_acc` 拼；`view_2d` 的 nb0 固定为 4 字节，不继承 src）；GDN 走路线 (a) ggml 融合前向 + torch 重算 GDN 段做 VJP（(b) 前向分解递推、(c) 手写 VJP 均因成本/风险否决，见报告 §2）。两阶段：A 跑 ggml 反向图（GDN 换成 param core 叶）读 `dL/dcore` → torch VJP 得五路 cotangent → B 加 dot 损失项 `sum(x·cotangent)` 再跑 ggml 反向图得真权重 grad。
- **单层/单元全 PASS**：sig-unit sigmoid_dec 1.192e-07；decomp-unit l2 4.470e-08、sigmoid 5.960e-08、ssm_conv 0.0；sig-full 前向 1.860e-05，grad 绝对 ~1.2e-04–2.4e-04（相对 ~1e-05），grad(B_in) 相对 7e-06；gdn-hybrid 前向 3.529e-05，dcore 相对 5.918e-05，九个权重 grad 相对 6.5e-06–8.9e-05（最差 Az），grad(B_in) 相对 1.7e-05。
- **整图 T=8**：前向 hidden 1.484e-04、logits 6.974e-04；反向图 828 fwd + 2050 bwd 节点（带 dot 4984），compute status 0。Phase A 的 dcore 只对最顶层 GDN 层 L22 正确（相对 9e-04），L21 及以下全错——结构性原因：core 是叶，grad 穿不过 GDN 递推回 pre-core，phase A 的 `dL/dH_in` 缺整条 pre-core 贡献。**迭代闭环**（每轮 dot 前沿向下推，前沿 `[2,3,4,6,10,13,17,18,…]`，it=8 收敛到 18/18）：终轮 hidden grad 全对（最差相对 8.05e-04，L6）、1-D grad 全对（final_norm 5.07e-04，dt/ssm ~4e-04）、dcore 18 层全对；**2-D 权重 grad 中位 ~1e-02，最差 L8.Wqkv 1.604e-01**。
- **整图 T=32**：前向 hidden 3.753e-04、logits 7.432e-04；前沿收敛到 17/18——**L18 的 dcore 在 it=3 后冻结在相对 1.5e-02 不再改善**（其余 17 层 1.4e-03–8.4e-03），未决小项；hidden grad borderline（最差相对 1.21e-03，L4，中层 L2–L9 略超 1e-3）；1-D grad 全对；2-D 权重 grad 最差 L14.Wqkv 1.286e-01（Wqkv 中位 3.14e-02）。
- **显存**：首次 alloc OOM——失败的分配恰好是 1,017,118,720 B（`[248320,1024]` embed grad + 同尺寸 lm_head out_prod，~2 GiB）。embed 叶不标 param（`dL/dHf` 仍经 lm_head src1 流通，hidden 与逐层权重 grad 不受影响；embed grad 本身不在交付集内）。修后 T=8 分配完余 2834 MiB，T=32 余 1326 MiB；T=336 未试（余量已薄）。
- **权重 grad ~1e-02 的隔离（三路皆洗清反向核）**：(1) 单 matmul out_prod 探针：dW 相对 ~1e-06（cotangent rms 1/1e2/1e4，T=8/32 全过）；(2) 单 full 层 L23 + final norm + lm_head（真 loss 结构）：全部 grad 相对 ≤7.5e-04；(3) CPU 后端对照**跑不起来**：同一 dot 图在 ggml CPU 上 abort（`binary-ops.cpp:59`，CPU 要求二元 op src0 沿 dim0 连续，而分解图里 `l2norm_dec` 的 `mul(view_4d, inv)` 与 dot 的 `mul(v_view, dv)` 正是跨步视图作 src0；Vulkan 接受、CPU 拒绝——分解的可移植性 caveat，改图需包 `ggml_cont`，未做）。现存解释（假说未证实）：24 层 F32 前向误差放大——权重 grad `dW=dY@X^T` 把大 `dY~1e+04` 乘以前向激活误差，H-grad `dX=W^T@dY` 乘的是小权重故不受影响；决定性检验（torch 在 ggml 自身激活上反向）未跑。
- **探针 bug 教训（已修，均记入报告 §4）**：sig-full 的 torch `Wq` 须按 head 交错拆 `[Qh,Gh]×8`（曾拼成整块导致前向 2.088e+01）；gdn dot 规格须点 `"beta"` 不是 `"b4"`（否则跳过 sigmoid 导数）；v 须从连续 `conv_silu` 切片、不能直读跨步 `v_view`（只 t=0 对）；torch 二次 backward 会污染 `x_t.grad`（须在第一次 backward 后快照）；`conv` 原节点读回全零是读回伪影（以 `conv_silu` 为准）。supports-scan 的 "unsupported on Vulkan"（整图 157）是 M10 已知的假阳性，以 compute status 为准。
- **文件**：`m10b-backward-complete.py`（106,483 B，探针 sig-unit / decomp-unit / sig-full / gdn-hybrid / full-a / full-b / full-iter，T=8/T=32）、`m10b-backward-complete.md`、`m10b-output-<probe>.json` + `m10b-run-<probe>.txt`、`m10b-full-a-T8.npz`（4.57 GB）/ `m10b-full-a-T32.npz`（4.64 GB）、隔离探针 `m10b-outprod-probe.py` / `m10b-toponly-probe.py` / `m10b-cpu-probe.py`、分析脚本 `an_fulla.py` / `an_fulla2.py` / `an_iter.py` / `an_iter32.py`。

---

## Staging 说明（公开版，2026-11-27）

- 本文件是 2026-11-26/27 的工作日志原文，只做了公开化处理：机器路径改成相对路径 / `config.py` 引用，内部链接改成相对链接。
- §4 文件清单是 **2026-11-26 的快照**：不含之后新增的 M12/M13/Step 3 文件，也不含输出 `.txt` / `.npz`（输出不进仓库）；以仓库实际文件为准。`README.md` 已为公开版重写，不再是 §4 里说的 M0 文档。
- 权重编辑探索的相关文件不在本仓库；Step 3 的 Qwen 模板 P100 基线输出也未随仓库发布，见 `step3-golden.md`。PROGRESS.md 的 §18（编辑权重版小节）也在公开版中删去。
