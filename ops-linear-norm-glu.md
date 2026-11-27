# 0.8B 算子补齐：linear / RMSNorm / SiLU / SwiGLU / 全 MLP（前向+反向）

日期：2026-11-26 · 主机：Windows 10, RX 590 8GB (Vulkan0) + P100 16GB
脚本：`ops_linear_norm_glu_vk.py`（42,863 字节）· 真实输出：`ops_output.txt`
结论先行：**ALL_PASS=True（F32 主路径全通）。linear、RMSNorm、SiLU、SwiGLU（三种形式）、整层 MLP 前向全通；linear / RMSNorm / SiLU / SwiGLU 反向全通（直接调 ggml 的 `*_BACK` 节点）。F16 只有两处不行：RMSNorm 前向/反向一律 F32，SiLU 前向 F16 可用。**

## 0. 前置事实（config 与源码，已核实）

- 0.8B config：`rms_norm_eps = 1e-06`，hidden 1024，intermediate 3584，`attention_bias = false`——**真实 Qwen 线性层没有 bias**；bias 在这里是作为通用 linear+bias 算子测的。
- `ggml_rms_norm` 本身**不含 weight**（ggml-cpu/ops.cpp:3791：`y = x / sqrt(mean(x^2)+eps)`）；weight 是另一次 `ggml_mul`，Vulkan 会把 RMS_NORM+MUL 融合（ggml-vulkan.cpp:16529, :17276）。
- `ggml_rms_norm_back(ctx, a, b, eps)` 与 `ggml_silu_back(ctx, a, b)` 的参数顺序都是 **(dy, x)**：ggml.c:6796 调 `rms_norm_back(ctx, grad, src0, eps)`，ggml.c:7075 调 `silu_back(ctx, grad, src0)`，ggml-cpu/ops.cpp:3902 也写明 src0 是 forward 输出的梯度。**ggml.h:1417 的注释 "a - x, b - dy" 是反的，以实现为准。**
- GLU 反向只支持 split 形式（ggml.c:7106-7116）：`grad_gate = silu_back(mul(grad, up), gate)`，`grad_up = mul(silu(gate), grad)`；单张量 swiglu 反向会 assert src1。单张量前向的半区顺序在 §3 另说。
- `supports_op`（ggml-vulkan.cpp:18051+）：UNARY/SILU 与 GLU 允许 F32|F16（输入输出同类型）；ADD/MUL 允许 F32|F16 混合；RMS_NORM 无条件返回 true（:18380）；SILU_BACK / RMS_NORM_BACK 要求 src0 为 F32 且连续（:18397-18399）。

## 1. 前向验证（F32，torch CPU 对照）

| 算子 | 形状 | max_abs_diff | 容差 | variant |
|---|---|---|---|---|
| linear 1024→3584 | seq 8 / 32 / 128 | 2.4e-07 / 8.6e-07 / 1.0e-06 | 2e-03 | bias-1d（广播通过） |
| linear 3584→1024 | seq 32 | 2.7e-06 | 2e-03 | bias-1d |
| linear F16 权重 + F32 激活 | 32×1024→3584 | 7.7e-07 | 1e-02 | bias-1d |
| linear 常驻 | 32×1024→3584 | 1.0e-06 | 2e-03 | resident bias-1d |
| RMSNorm（含 weight） | seq 8 / 32 / 128 ×1024 | 9.5e-07 / 1.4e-06 / 1.4e-06 | 1e-05 | weight-1d（广播通过） |
| RMSNorm（不含 weight） | seq 8 / 32 / 128 ×1024 | 4.8e-07 / 4.8e-07 / 4.8e-07 | 1e-05 | norm-only |
| SiLU | seq 8 / 32 / 128 ×3584 | 4.8e-07（全档相同量级） | 1e-05 | — |
| SwiGLU 分解式 silu(gate)*up | seq 8 / 32 / 128 ×3584 | 2.4e-07 | 1e-05 | — |
| SwiGLU split | seq 8 / 32 / 128 ×3584 | 2.4e-07 | 1e-05 | `ggml_swiglu_split(gate, up)` |
| SwiGLU 单张量 | seq 8 / 32 / 128 ×3584 | 2.4e-07 | 1e-05 | concat **[gate, up]**，见 §3 |
| 全 MLP 一张图 | seq 8 / 32 ×1024 | 7.0e-08 / 3.6e-07 | 2e-03 | gate/up/down 三个 mm + split |

- bias 与 RMSNorm weight 都是 **1D 广播通过**：`ggml_add` / `ggml_mul` 的 1D 形式直接可用，不需要展开成 (M,N)（展开版已写好当退路，本次没触发）。
- linear 的误差比预期小得多（1e-06 量级而非 1e-03）：因为测试输入按 0.1 / 0.05 缩放过，输出量级小；容差 2e-03 是按 K=3584 的 F32 求和误差上限留的，不是实测值。

## 2. 反向验证（F32，torch autograd 对照）

| 反向 | 形状 | max_abs_diff | 容差 | 做法 |
|---|---|---|---|---|
| linear grad_X | 32×128×64 | 7.6e-06 | 1e-04 | ggml mm：`G @ W.T` |
| linear grad_W | 32×128×64 | 5.7e-06 | 1e-04 | ggml mm：`X.T @ G` |
| linear grad_bias | (64,) | 1.9e-06 | 1e-05 | **numpy 行求和（CPU），已标注，不是 Vulkan 算子** |
| RMSNorm grad_x | 32×1024 | 7.2e-07 | 1e-04 | `ggml_rms_norm_back(dy, x, eps)` |
| SiLU grad_x | 32×3584 | 4.8e-07 | 1e-04 | `ggml_silu_back(dy, x)` |
| SwiGLU grad_gate | 32×3584 | 3.6e-07 | 1e-04 | `silu_back(G*up, gate)`（ggml.c:7111 公式） |
| SwiGLU grad_up | 32×3584 | 7.2e-07 | 1e-04 | `silu(gate) * G`（ggml.c:7114 公式） |

- 反向没有用 `ggml_build_backward_expand` 整图调用：它在不支持的算子上会 `GGML_ABORT` 杀死整个进程。这里测的是 `ggml_compute_backward` 实际发出的 `*_BACK` 节点本身（同一批 kernel、同一套 Vulkan 分发），整图 expand 是下一步要单独探的事。
- F16 反向的 `supports_op` 探针（只问不跑）：RMSNorm_BACK 与 SiLU_BACK 在 F16 下均为 **False**，符合 ggml-vulkan.cpp:18397-18399 的 F32 要求。

## 3. 单张量 SwiGLU 半区顺序：第一次跑错了，是我的错，不是 kernel 的错

- 第一版按 ggml.h:1281-1283 的注释 "expects gate in second half" 写成 concat `[up, gate]`，三档 seq 全败，max_abs 1.64 / 1.66 / 1.93。
- 查实现：ggml-cpu/ops.cpp:3219-3224，`swapped=False` 时 `src0_p` = 前一半、`src1_p` = 后一半；ggml_vec_swiglu_f32（vec.cpp:417）算的是 `y = silu(x) * g`，x=src0_p，g=src1_p。**所以 silu 的输入（gate）在前一半，乘数（up）在后一半，正确 concat 是 `[gate, up]`。**
- 证实：修正后三档全过（2.4e-07）；旧顺序 `[up, gate]` 的输出与 `silu(up)*gate` 对照也是 2.4e-07——旧输出正好就是交换后的结果，kernel 本身是对的。
- 教训：ggml.h 里 "gate" 这个词在不同地方指的东西不一样（有的地方指 silu 输入，有的地方指乘数）；以后以 ops.cpp/vec.cpp 的实现为准，不以注释为准。RMSNorm_BACK 的参数注释也是同样的问题（见 §0）。

## 4. F16：RMSNorm 不行，SiLU 行

F16 尝试全部隔离在子进程里跑（`OPS_PROBE` 环境变量，子进程 abort 只杀子进程，主流程继续）。结果：

| 探针 | 结果 | 证据 |
|---|---|---|
| RMSNorm+weight F16 | **abort，returncode 3221226505** | ggml-vulkan.cpp:16534 `GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32) failed`（融合检查处，注释 "rms_norm only supports f32"） |
| RMSNorm-only F16 | **abort，returncode 3221226505** | ggml-vulkan.cpp:12033 `Error: Missing op: RMS_NORM for f16 and f16 to f16`，fatal error |
| SiLU F16 | **通过**，32×3584 max_abs 1.950e-03（tol 1e-02） | supports_op=True |

- 注意：`supports_op` 对 RMS_NORM 无条件返回 true，但 F16 真跑起来会在融合检查或 kernel 选择处 abort——**supports_op 为真不等于 F16 能用**，以后 F16 新算子都要先在子进程里试跑，不能只信 supports_op。
- 结论：0.8B 前向里 RMSNorm 必须走 F32（激活在 RMSNorm 处上转 F32，或全程 F32）；权重 F16 + 激活 F32 的 linear 不受影响；SiLU 可以吃 F16。

## 5. 耗时（中位数，seq 32，warmup 3 + timed 10）

| 算子 | 中位数 | 说明 |
|---|---|---|
| linear 前向 32×1024→3584 | **42.05 ms** | 每次重建：14MB 权重 HtoD + 建图，权重上传占大头 |
| linear 常驻 | **2.32 ms** | 权重+bias 常驻，每调用只传激活；三轮实测常驻中位数 2.37 / 2.28 / 2.32 ms，稳定 |
| linear 每次重建（对照） | 25.68 / 26.15 / 45.36 / 47.90 ms（三轮） | 基线波动大（权重上传 + 建图 + pipeline 状态），诚实提速 11–20x，不要只报最好的一次 |
| RMSNorm 前向 32×1024 | 1.15 ms | 每次重建 |
| SiLU 前向 32×3584 | 1.51 ms | 每次重建 |
| SwiGLU split 前向 32×3584 | 1.95 ms | 每次重建 |
| 全 MLP 前向 32×1024 | 106.23 ms | 每次重建：3 个大 mm 的权重上传（约 42MB）占主导；常驻版 MLP 是下一步 |
| RMSNorm 反向 32×1024 | 1.24 ms | 每次重建 |
| SiLU 反向 32×3584 | 1.76 ms | 每次重建 |

- 除 linear/MLP 外，其余算子每次重建的中位数都在 1–2ms 量级——小算子的瓶颈是每调用建图 + pipeline 开销，不是 kernel。
- 全 MLP 每次重建 106ms 主要是权重上传；下一步把 gate/up/down 三个权重都常驻在一张图里，预期能降到 10ms 以内（待实测，不要先下结论）。

## 6. 卡住的点与未做的事（诚实记录）

1. **F16 RMSNorm 是硬限制，不是 bug**：两条路都 abort（融合 assert + Missing op fatal）。退路：RMSNorm 处用 F32（激活上转），或自己写一个 F16 RMSNorm shader。0.8B 前向不受影响，因为 linear 的 F16 权重 + F32 激活路径是通的。
2. **单张量 SwiGLU 半区顺序**：第一次跑错已修正并证实（§3），脚本与本 md 都已按 `[gate, up]` 更正。
3. **整图 `ggml_build_backward_expand` 没测**：反向测的是 `*_BACK` 节点本身，整图 expand 仍待单独探（它会在不支持的算子上 abort，必须放子进程）。
4. **bias grad 是 CPU 行求和**：ggml 没有现成的 bias-grad 归约算子调用，本次用 numpy 顶的；整层反向时要么保留这个 CPU 小归约，要么在 ggml 图里用 `ggml_sum_rows` 之类补一个。
5. **MLP 常驻版没做**：本次全 MLP 是每次重建（106ms）；gate/up/down 常驻在一张图里是下一步。

## 7. 下一步是否具备条件：具备

- 前向：linear / RMSNorm / SiLU / SwiGLU / 全 MLP 全通；反向：同范围全通（F32）。
- 按顺序：① MLP 权重常驻版（gate/up/down 一张图）→ ② 分解式 attention 前向（MUL_MAT + SOFT_MAX + MUL_MAT(V)）→ ③ 0.8B 整层前向（RMSNorm→QKV→RoPE→attention→O→RMSNorm→MLP）→ ④ 整图 backward_expand 子进程探针 → ⑤ 最后 PrivateUse1 设备。
- 约束备忘：RMSNorm 与反向一律 F32；attention 仍用分解式，不要碰 FLASH_ATTN。
