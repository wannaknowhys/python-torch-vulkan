# torch custom_op 转发 mm 到 ggml Vulkan DLL — 最小验证

日期：2026-11-26 · 主机：Windows 10, RX 590 8GB (Vulkan0) + P100 16GB
脚本：`custom_op_mm_vk.py`（14,622 字节）· 真实输出：`custom_op_mm_output.txt`（1,268 字节）
结论先行：**跑通了。`ALL_PASS=True`，前向与反向都在 RX 590 的 Vulkan 上跑，无 CPU fallback。**

## 1. ggml 调用链（已核实，非推测）

头文件（vendored，`StreamMoE/third_party/llama.cpp`，与 llama.cpp 同 commit f280b2698）：

| 步骤 | API | 位置 |
|---|---|---|
| 选设备 | `GGML_VK_VISIBLE_DEVICES`（实例初始化时解析，仿 CUDA_VISIBLE_DEVICES） | ggml-vulkan.cpp:7443-7456 |
| 建后端 | `ggml_backend_vk_init(dev_num)`，`ggml_backend_vk_get_device_count/description/memory` | ggml-vulkan.h:14-21 |
| 建上下文 | `ggml_init({mem_size, NULL, no_alloc=true})` | ggml.h:665-670, 811 |
| 建张量 | `ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1)` | ggml.h:835 |
| 建算子 | `ggml_mul_mat(ctx, a, b)` | ggml.h:1428-1431 |
| 建图 | `ggml_new_graph(ctx)` + `ggml_build_forward_expand(graph, out)` | ggml.h:2817, 2801 |
| 分配 | `ggml_backend_alloc_ctx_tensors(ctx, backend)` | ggml-alloc.h:82 |
| 拷入/拷出 | `ggml_backend_tensor_set/get(tensor, data, offset, size)` | ggml-backend.h:92-93 |
| 执行 | `ggml_backend_graph_compute(backend, graph)`，`GGML_STATUS_SUCCESS == 0` | ggml-backend.h:104, ggml.h:358-361 |
| 判定 | `ggml_backend_supports_op(backend, tensor)` | ggml-backend.h:108 |

两个关键点（都是读源码确认的，不是试出来的）：

1. **不需要手写 struct 布局。** `ggml_cgraph` 在头文件里只有前向声明（ggml.h:386），
   `ggml_tensor` 虽然布局公开（ggml.h:673-705），但全程只用 opaque 指针 +
   `ggml_nelements/nbytes` 类 API 即可。版本耦合点只剩：函数签名、枚举值
   （`GGML_TYPE_F32 == 0`）、`ggml_init_params` 三字段顺序。
2. **`alloc_ctx_tensors` 要求 ctx 必须是 `no_alloc=true`**（ggml-alloc.c:1170 有
   `GGML_ASSERT(ggml_get_no_alloc(ctx) == true)`）。`no_alloc=false` 的 ctx
   在这里会直接 assert 失败——这是本验证里最容易踩的坑。

符号实测（llvm-readobj，`llama.cpp/build\bin\`）：`ggml-base.dll` 有
`ggml_init/free/new_tensor_2d/mul_mat/new_graph/build_forward_expand/
backend_alloc_ctx_tensors/backend_tensor_set/get/backend_graph_compute/
backend_supports_op/backend_free`；`ggml-vulkan.dll` 有 `ggml_backend_vk_init/
vk_buffer_type/vk_get_device_count/description/memory/is_vk/reg`（仅 8 个导出，
全是插件入口）。`ggml_backend_load_all` 不需要——直接调 `ggml_backend_vk_init`
即可。加载顺序：`ggml-base.dll` → `ggml.dll` → `ggml-vulkan.dll`
（`os.add_dll_directory` 先行）。

## 2. 方向换算（ggml_mul_mat，ggml.h:1425-1431）

`ggml_mul_mat(A, B)`：A ne=[k, n]（行存数据为 (n, k)），B ne=[k, m]（行存为 (m, k)），
结果 ne=[n, m]（行存为 (m, n)），且 `C[j,i] = sum_k A[j,k] * B[i,k]`，
即 `A_rowmajor @ B_rowmajor.T`。

torch `Y = X (M,K) @ W (K,N)` 的映射：A_ggml 数据 = `W.T` contiguous (N,K)，
B_ggml 数据 = `X` (M,K)，结果 buffer 按行存 (M,N) 直接读就是 Y，无需再转置。
反向复用同一个 helper：`grad_X = G @ W.T`，`grad_W = X.T @ G`。

## 3. custom_op 定义

- `probe_vk::mm`：`torch.library.custom_op(..., mutates_args=())`，forward 只做
  numpy + ctypes（不调任何 torch 算子），输入限定 CPU F32 2D contiguous。
- `register_fake`：形状推断，返回 `empty((M, N))`。
- `register_autograd`：`setup_context` 存 a、b；backward 里两个 grad 都走同一个
  ggml mm helper。ggml 反向一旦抛错才回退 CPU torch mm，并置
  `BACKWARD_FALLBACK_CPU=True` + 打印 `[warn]`——本次实测**没有触发回退**。
- 每调用一次就 HtoD/DtoH 各拷一次（正确性优先）；权重常驻 VRAM 是下一步优化，
  不在本步做。FP16 不在本步做。

## 4. 验证结果（实测，非估计）

运行：`llm-info-geometry/.venv/Scripts/python.exe custom_op_mm_vk.py`，
torch 2.14.1+cu126，numpy 2.4.6。设备证据（ggml_vulkan 自报 + 程序自查）：

```
ggml_vulkan: Found 1 Vulkan devices:
ggml_vulkan: 0 = Radeon RX 590 Series (AMD proprietary driver) | uma: 0 | fp16: 0 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 0 | matrix cores: none
vk_device_count=1, vk_device_0=Radeon RX 590 Series, free 7368 MiB / total 8192 MiB, backend_is_vk=True
cuda_available=True, cuda_device_count=1 (Tesla P100-PCIE-16GB, 全程未调用任何 torch.cuda 算子，输入全是 CPU 张量)
```

| 用例 | max_abs_diff | max_rel_diff | supports_op | vk 耗时 | CPU 耗时 |
|---|---|---|---|---|---|
| 8x16 @ 16x32 | 1.907e-06 | 6.998e-07 | True | 2137.78 ms（首调用，含 shader 编译） | 0.09 ms |
| 64x128 @ 128x64 | 1.144e-05 | 5.662e-06 | True | 84.44 ms | 0.07 ms |
| 7x13 @ 13x11（奇数尺寸） | 9.537e-07 | 3.576e-07 | True | 504.84 ms | 0.03 ms |
| 256x256 @ 256x256 | 4.959e-05 | 2.033e-05 | True | 5.28 ms | 0.45 ms |
| 反向 grad_a / grad_b | 2.861e-06 / 9.537e-07 | — | — | via ggml-Vulkan | — |

判定：F32 容差 1e-4（max_abs），全部通过，`ALL_PASS=True`。
误差随 K 增大而增大（256 维 4.96e-05），符合 F32 不同求和顺序的预期，
不是方向错误（方向错的话误差会是 O(1) 量级）。

## 5. 如实记录的三个注意点

1. **小矩阵上 Vulkan 比 CPU 慢得多。** 256³ 也要 5.28 ms vs CPU 0.45 ms；
   首调用 2.1 s、奇数尺寸 504 ms 说明每调用一次的建图 + pipeline 查找/编译
   开销占主导，计算本身不是瓶颈。当前形态只证明了“能跑对”，没证明“跑得快”。
   要快必须：权重常驻 VRAM、复用 graph/buffer、批量合并调用。
2. **设备自报 `fp16: 0 | bf16: 0 | matrix cores: none`。** 这张卡的 Vulkan
   后端报告无 FP16/BF16、无矩阵核。FP16 下一步必须先探：是 ggml 内部上转 F32、
   还是直接 `supports_op == false`、还是静默走慢路。不要假设 FP16 能直接用。
3. **反向的 matmul 通了，不等于 attention 反向通了。** 反向的两个 matmul
   用的就是前向同一个 `ggml_mul_mat` kernel，所以通是预期的；`FLASH_ATTN_BACK`
   缺失的结论（segment-env-and-probes.md §2b）不受影响，分解式 attention
   仍是下一步的退路。

## 6. 下一步（按顺序）

1. FP16 探针：同一脚本改 GGML_TYPE_F16 跑一遍，记录 `supports_op`、误差与耗时。
2. 权重常驻：一次建图复用 + buffer 常驻，消除每调用一次的建图/分配/编译开销，
   再测 256³ 与更大尺寸的耗时曲线。
3. 补齐 `linear`（mm + bias）、RMSNorm、SiLU/SwiGLU（前向先行，反向用 ggml
   已有的 `*_BACK`，注意仅 F32）。
4. 分解式 attention 前向（MUL_MAT + SOFT_MAX + MUL_MAT(V)），再谈 0.8B 整层。
5. 最后才是 PrivateUse1 设备（C++ 扩展），本次不做。

## 7. 进展（2026-11-26 追加）：FP16 探针 + 权重常驻已完成

- FP16：跑通，`ALL_PASS=True`。`supports_op=True`，F32xF16 / F16xF16 / F16xF32 三种组合 256³ 误差 4.6e-05~5.3e-05，与 F32 同量级。源码结论：不是拒绝、不是 host 上转，是 FP16 存储 + shader 内 F32 累加（ggml-vulkan.cpp:7693-7706 选 `.f32acc` pipeline，:5030-5057 用 `_fp32` shader 建 F16 pipeline）。
- 权重常驻：256³ 中位数 0.85ms（同进程重建基线 1.71ms，2.02x），512³ 中位数 1.82ms（基线 3.91ms，2.15x）；F16 权重 256³ 中位数 0.75ms。瓶颈已移到传输：256³ 里 set+get 占 52%，compute 只占 0.40ms。显存 delta 与张量字节和精确吻合。
- 详见 `fp16-weight-residency.md`（脚本 `fp16_probe_vk.py`、`weight_residency_vk.py`，输出 `fp16_probe_output.txt`、`weight_residency_output.txt`）。

