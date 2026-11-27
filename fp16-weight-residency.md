# FP16 探针 + 权重常驻 / FP16 probe + weight residency

日期：2026-11-26 · 主机：Windows 10, RX 590 8GB (Vulkan0) + P100 16GB
脚本：`fp16_probe_vk.py`（10,677 字节）· `weight_residency_vk.py`（14,405 字节）
真实输出：`fp16_probe_output.txt` · `weight_residency_output.txt`
结论先行：**两项都跑通，ALL_PASS=True。FP16 不是拒绝、不是 host 上转，是 FP16 存储 + shader 内 F32 累加；权重常驻后 256³ 中位数 0.85ms（同进程重建基线 1.71ms，提速 2.0x），512³ 中位数 1.82ms（基线 3.91ms，提速 2.15x）。**

## 1. FP16 结论：跑通，F32 累加器（shader 内）

### 1.1 源码证据（vendored `StreamMoE/third_party/llama.cpp`）

| 证据 | 位置 | 内容 |
|---|---|---|
| `device->fp16` 的判定 | ggml-vulkan.cpp:6443, :6667 | `fp16 = !GGML_VK_DISABLE_F16 && VK_KHR_16bit_storage && VK_KHR_shader_float16_int8 && vk12 shaderFloat16`。590 自报 `fp16: 0`（:7333 日志行），所以其中至少一项为 false |
| `supports_op` 对 MUL_MAT | ggml-vulkan.cpp:18127-18191 | `GGML_TYPE_F16` 明确列在允许的 src0 类型里，**全程不查 `device->fp16`** |
| pipeline 选择器 | ggml-vulkan.cpp:7693-7706 | `fp16==true` → `.f16acc` pipeline；`fp16==false` → `.f32acc` pipeline |
| pipeline 创建 else 分支 | ggml-vulkan.cpp:5030-5057 | `fp16==false` 时仍创建 F16 pipeline，但用 `*_fp32_len/_fp32_data` shader（F32 计算 shader，读 F16 存储） |
| 输出 dtype | ggml.c:3286 | `ggml_mul_mat` 的结果**恒为 F32**，与输入类型无关 |
| 类型枚举 | ggml.h:390-391 | `GGML_TYPE_F32 = 0`，`GGML_TYPE_F16 = 1` |

三选一的预判（跑之前）：不是“拒绝”，不是“host 上转 F32”，而是“shader 内 F32 累加”。实测证实了第三种。

### 1.2 实测（`fp16_probe_vk.py`，`GGML_VK_VISIBLE_DEVICES=0`）

参考基准：F32 matmul of the F16-cast inputs（FP16 舍入误差算在参考里，不算在误差里）。容差 max_abs < 1e-2。

| 变体 | 尺寸 | max_abs_diff | max_rel_diff | supports_op | vk 耗时 |
|---|---|---|---|---|---|
| B: F32 x F16（激活 F32，权重 F16，llama.cpp 实际用的组合） | 8x16@16x32 | 9.537e-07 | 5.364e-07 | True | 552.06 ms（首调用，shader 编译） |
| A: F16 x F16 | 8x16@16x32 | 9.537e-07 | 5.826e-07 | True | 600.41 ms（首调用） |
| C: F16 x F32 | 8x16@16x32 | 1.907e-06 | 9.537e-07 | True | 439.56 ms（首调用） |
| B: F32 x F16 | 64x128@128x64 | 1.335e-05 | 6.469e-06 | True | 45.90 ms |
| A: F16 x F16 | 64x128@128x64 | 1.526e-05 | 5.275e-06 | True | 48.25 ms |
| C: F16 x F32 | 64x128@128x64 | 1.526e-05 | 7.510e-06 | True | 42.15 ms |
| B: F32 x F16 | 256x256@256x256 | 4.578e-05 | 1.866e-05 | True | 5.70 ms |
| A: F16 x F16 | 256x256@256x256 | 5.341e-05 | 1.627e-05 | True | 1.80 ms |
| C: F16 x F32 | 256x256@256x256 | 4.768e-05 | 1.906e-05 | True | 2.31 ms |

`ALL_PASS=True`。注意：误差量级与 F32 版同（256³ F32 是 4.96e-05），因为参考已含 FP16 舍入，剩余误差只是 F32 累加的不同求和顺序。三种组合耗时无系统性差异，FP16 没有走“慢路”——256³ 的 F16xF16（1.80ms）反而比同轮 F32xF16（5.70ms）快，但那是单次调用的 pipeline 缓存状态差异，不要当作 FP16 更快的结论；干净的中位数对比见 §2。

**对 0.8B 前向的含义：** 不需要先在 FP32 下跑。权重 F16 常驻 + 激活 F32 的混合路径（变体 B，llama.cpp 本身就是这么用的）直接可用；激活也可以 F16。显存按 F16 算：0.8B 权重约 1.6GB（F32 则约 3.2GB）。反向的 matmul 同理（同 kernel），但 RMSNorm_BACK 等仍只支持 F32（见 segment-env-and-probes.md §2b），那是下一步要单独处理的事。

## 2. 权重常驻 + 复用：提速约 2x，瓶颈移到传输

### 2.1 做法（`weight_residency_vk.py`）

一个 backend、一个 ggml ctx（no_alloc）、一张图、一个 buffer，只建一次。权重张量 A 只 `tensor_set` 一次，常驻 Vulkan buffer；每次调用只做：`tensor_set` B（激活 HtoD）→ `graph_compute` → `tensor_get` C（DtoH）。不重建 ctx、不重分配、不重建图。每个尺寸先跑 3 次 warmup，再跑 10 次取中位数；同进程内另测“每次重建”的基线（与 custom_op_mm_vk.py 相同的 `mm_once`）作对照。

### 2.2 实测

| 用例 | 常驻中位数 | 常驻均值/最小/最大 | 重建基线中位数 | 提速 | 首调用正确性 |
|---|---|---|---|---|---|
| F32 256x256@256x256 | **0.85 ms** | 0.87 / 0.74 / 1.32 ms | 1.71 ms | **2.02x** | max_abs 4.387e-05，tol 1e-4，通过 |
| F32 512x512@512x512 | **1.82 ms** | 1.81 / 1.69 / 1.91 ms | 3.91 ms | **2.15x** | max_abs 9.918e-05，tol 1e-4，通过（贴线，误差随 K 增大而增大，见注意点） |
| F16 权重 256x256@256x256（激活 F32） | **0.75 ms** | 0.75 / 0.69 / 0.86 ms | 1.40 ms | **1.88x** | max_abs 4.578e-05，tol 1e-2，通过 |

分阶段中位数（256³ F32）：set（HtoD）0.09ms + compute 0.40ms + get（DtoH）0.35ms = 0.85ms。512³ F32：set 0.37ms + compute 0.62ms + get 0.75ms = 1.82ms。

### 2.3 瓶颈分析（实测数字说的）

- **重建开销确实被消掉了。** 256³ 从 1.71ms → 0.85ms，512³ 从 3.91ms → 1.82ms，约 2x。注意：同进程基线 1.71ms 比上一步单次报告的 5.28ms 低，是因为 pipeline 已编译缓存；诚实的对照是同进程中位数 2.0x，不是拿 5.28ms 算出的 6.2x。
- **剩下的瓶颈是传输，不是 kernel。** 256³ 总时间里 set+get 占 0.44ms（52%），compute 只占 0.40ms；512³ 里 set+get 占 1.12ms（62%），compute 0.62ms。再想快，要减少 DtoH/HtoD（例如多层融合在一张图里、激活常驻、批量合并），而不是优化 matmul kernel 本身。
- **与 CPU 的位置：** 上一步 CPU 256³ 是 0.45ms，常驻 Vulkan 0.85ms 仍比 CPU 慢约 1.9x；但 512³ 常驻 1.82ms，按 CPU 256³ 的速率外推约 3.6ms（未在本次实测，属外推），交叉点在 512 附近。也就是说小矩阵上这条路仍不占优，大矩阵才开始赢——与“每调用开销占主导”的判断一致。

### 2.4 显存占用（实测，与张量字节数完全吻合）

| 用例 | 权重字节 | 激活+输出字节 | device free 变化 |
|---|---|---|---|
| F32 256³ | 262,144（256KB） | 262,144 + 262,144 | 0.8 MiB（= 768KB，与三张量之和一致） |
| F32 512³ | 1,048,576（1MB） | 1,048,576 + 1,048,576 | 3.0 MiB（= 3MB，一致） |
| F16 权重 256³ | 131,072（128KB） | 262,144 + 262,144 | 0.6 MiB（= 640KB，一致） |

脚本里原先写了“ggml 按 1GiB 块子分配，delta 可能为 0/按块取整”，实测没有出现：delta 与张量字节和精确吻合。按此推算，0.8B 全层权重 F16 常驻约 1.6GB，加上每层激活/输出的周转，在 7368 MiB 空闲内是够的（整层前向的精确账要等 linear/norm 补齐后才算得出来）。

## 3. 卡住的点：没有阻塞性卡点；如实记录

1. F32 512³ 首调用正确性 9.918e-05，贴着 1e-4 容差线。误差随 K 增大而增大是 F32 求和顺序的预期行为，不是方向错误，但 1024 维以上可能要放宽容差或改 F32 累加的判定口径——下次测大尺寸时注意。
2. FP16 的“快”是假象：单次调用耗时波动大（首调用 440-600ms 是 shader 编译，256³ 各变体 1.8-5.7ms 是 pipeline 缓存状态差异），不要拿单次数字比 FP16/F32 的速度；要比速度用 §2 的中位数方法。
3. 本次只验证了 mm。linear（mm+bias）、RMSNorm、SiLU/SwiGLU、分解式 attention 都还没做；反向的 matmul 已通（上一步），但 RMSNorm_BACK 等的 F32-only 限制还在。

## 4. 下一步是否具备条件

具备。FP16 可用（F16 存储 + F32 累加，无需 host 上转），权重常驻已验证（2x 提速，显存账清晰）。按顺序：

1. 补齐 `linear`（mm + bias）、RMSNorm、SiLU/SwiGLU（前向先行，反向用 ggml 已有的 `*_BACK`，注意仅 F32）。
2. 分解式 attention 前向（MUL_MAT + SOFT_MAX + MUL_MAT(V)）。
3. 再谈 0.8B 整层前向；最后才是 PrivateUse1 设备（C++ 扩展，本次未做）。

## 5. 进展（2026-11-26 追加）：下一批算子已补齐，见 ops-linear-norm-glu.md

linear / RMSNorm / SiLU / SwiGLU / 全 MLP 前向全通（F32，ALL_PASS=True），反向同范围全通（直接调 ggml *_BACK 节点）。F16：RMSNorm 前向/反向都不行（融合处 assert，ggml-vulkan.cpp:16534，"rms_norm only supports f32"），SiLU F16 可用。单张量 SwiGLU 半区顺序第一次写反了（[up, gate]），已修正为 [gate, up] 并证实。下一步：MLP 权重常驻版 → 分解式 attention 前向 → 0.8B 整层前向。
