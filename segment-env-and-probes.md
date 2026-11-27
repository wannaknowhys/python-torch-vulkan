# StreamMoE 2G/4G 环境变量 + torch-Vulkan 转发可能性探针

日期：2026-11-26 · 主机：Windows 10, RX 590 8GB (Vulkan0) + P100 16GB
方法：只读 git 历史与现代码 + 只读 DLL 导出表 + 只读 torch 探针；没有改 StreamMoE 任何文件，没有跑大模型、没有跑 StreamMoE 二进制做大分配。
落盘：`segment-env-and-probes.md`（本文件）

---

## 任务 1 — 2G/4G 环境变量：结论先行

**变量名（上游 ggml-vulkan 的）：`GGML_VK_FORCE_MAX_BUFFER_SIZE`，单位字节。**
StreamMoE 里没有另起一个同名环境变量，它是把这个上游变量在参数解析时用 `_putenv_s` 写进去，宏名叫 `STMOE_VK_FORCE_MAX`。

**用户回忆基本正确，但 "4G" 需要修正两点：**

1. 不设时，单段（单个 VkBuffer / 单个张量）上限是驱动报的 **2 GiB = 2147483648 字节**，不是 StreamMoE 自己定的 2G。
2. 设了之后，单段上限变成你设的值，但实际天花板是 **4 GiB − 1 = 4294967295 字节**，即驱动的 `maxStorageBufferRange`。设 `4294967295` 就是"不超过 4G 的一整段"；设得比它大也没用，非 BDA / 非 64-bit 索引的算子仍会被 `supports_op` 挡掉。
3. 这个变量只管**单段上限**，不管总量。**可以反复申请**：每段各自不超过上限，总量只受显存堆空闲限制。StreamMoE 的池子就是这么做的（见 §1.4）。

### 1.1 引入 commit

- `2df6fca1700f92218129449d94f472125eee5f72`
- 作者：wannaknowhys，日期：2026-09-03 02:23:27 -0500
- 标题：`route-b args: lift ggml-vulkan maxBufferSize cap at arg-parse time via GGML_VK_FORCE_MAX_BUFFER_SIZE (STMOE_VK_FORCE_MAX, floor 3GB so a small pool never shrinks the driver default) - RX590-class drivers report a conservative Maintenance4 maxBufferSize that would reject device-pool buffers before any real allocation`
- 改动：只改 1 个文件，`patches/route-b/common/stmoe_routeb_args.frag`，+30/−2。

Diff 关键行（`git show 2df6fca`）：

```c
#define STMOE_VK_FORCE_MAX(mb) do { \
        size_t _mb = (size_t)(mb) + 256u; \
        if (_mb < 3072u) _mb = 3072u; \
        char _buf[32]; ::snprintf(_buf, sizeof _buf, "%zu", _mb * 1024ull * 1024ull); \
        ::_putenv_s("GGML_VK_FORCE_MAX_BUFFER_SIZE", _buf); \
    } while (0)
```

调用点（当前代码，`patches/route-b/common/stmoe_routeb_args.frag`）：

- `:40` `--moe-vram-pool`（MB）→ `STMOE_VK_FORCE_MAX(value)`
- `:55` `--moe-draft-vram-pool`（MB）→ 同上
- `:121-127` `--moe-expert-pools` 逗号列表 → 只有 `Vulkan` 前缀 token 才调；`RAM:`/`CPU:` 不调（当前版注释在 `:121-123` 明确写了只对 Vulkan 生效；`2df6fca` 原版是对非 RAM/CPU 都调，后来收窄为只认 `Vulkan` 前缀）
- `:145-151` `--moe-draft-expert-pools` → 同上

### 1.2 上游读取与生效点

文件：`third_party/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp`（vendored；llama.cpp 同文件行为一致，见 §2.2 末尾核对）

```cpp
// :6372-6380
const char* GGML_VK_FORCE_MAX_BUFFER_SIZE = getenv("GGML_VK_FORCE_MAX_BUFFER_SIZE");
if (GGML_VK_FORCE_MAX_BUFFER_SIZE != nullptr) {
    device->max_buffer_size = std::stoull(GGML_VK_FORCE_MAX_BUFFER_SIZE);
} else if (maintenance4_support) {
    device->max_buffer_size = props4.maxBufferSize;
} else {
    device->max_buffer_size = device->max_memory_allocation_size;
}
```

- 读环境变量的时机是 **Vulkan 设备初始化时**（`ggml_vk_device_init` → 设备属性查询段），一生一次。StreamMoE 在参数解析时就 `_putenv_s`，早于 `llama_backend_init`，所以赶得上；进程启动后、设备初始化后再改环境变量**不生效**。
- 注意：`:6375` 的 `std::stoull` 外面**没有 try/catch**。非法值（非数字）会抛异常；StreamMoE 只传数字（MB 算出来的字节数），所以实践中安全，但不要手写字母进去。
- 姊妹变量：`:6362-6365` 还有 `GGML_VK_FORCE_MAX_ALLOCATION_SIZE`，管的是 `max_memory_allocation_size`（单次 `vkAllocateMemory` 上限），**StreamMoE 不设它**，不要混淆。
- 另有 `:6382-6390` `GGML_VK_SUBALLOCATION_BLOCK_SIZE`，默认 1 GiB（`suballocation_block_size`），同样不是本次的变量。

### 1.3 设 / 不设的精确行为

| | 不设 `GGML_VK_FORCE_MAX_BUFFER_SIZE` | 设了（值为 N 字节） |
|---|---|---|
| `max_buffer_size` | Maintenance4 下 = 驱动 `props4.maxBufferSize`；RX 590 实测 **2147483648 = 2 GiB**（见下） | = N（`std::stoull` 原样取，无钳制） |
| 单个 VkBuffer 超限 | `ggml_vk_create_buffer` `:3414-3416`：`if (size > device->max_buffer_size) throw vk::OutOfDeviceMemoryError("Requested buffer size exceeds device buffer size limit")` | 同理，超过 N 就抛 |
| 单个张量超限 | `ggml_backend_vk_device_supports_op` `:18059-18060`：张量字节数 > `max_buffer_size` → 该算子不支持（调度器会把它分流到别的后端/CPU，不是直接崩） | 同理，以 N 为界 |
| 第二重上限 | `:18064-18066`：非 BDA 且无 64-bit 索引时，张量还须 ≤ `maxStorageBufferRange`；RX 590 = **4294967295 = 4 GiB − 1** | 同样适用——所以即使把 N 设到 8G，单个张量实际仍卡在 4 GiB − 1 |
| 总量上限 | 无（本变量不管总量） | 无（本变量不管总量） |
| 适用范围 | 只影响 **ggml-vulkan 后端**（Vulkan0/RX 590） | 同左；CUDA0、RAM/CPU 池不受影响 |

驱动默认值证据（不是推测）：仓库历史里曾有一份 `VP_VULKANINFO_Radeon_RX_590_Series_2_0_279.json`，后在 `b195a68`（2026-08-29，chore: remove stray vulkaninfo json output）删掉；用 `git show b195a68^:<该文件>` 读回：

```json
"deviceName": "Radeon RX 590 Series",
"driverVersion": 8388887,
"maxStorageBufferRange": 4294967295,
"maxMemoryAllocationSize": 2147483648,
"maxBufferSize": 2147483648
```

即驱动在 Maintenance4 下报 `maxBufferSize = maxMemoryAllocationSize = 2 GiB`，`maxStorageBufferRange = 4 GiB − 1`。这就是"不设置最多 2G，设置后不超过 4G"的来源。

StreamMoE 自己的换算（`STMOE_VK_FORCE_MAX(mb)`，`stmoe_routeb_args.frag:9-14`）：

```
N_bytes = max(pool_MB + 256, 3072) * 1024 * 1024
```

- `--moe-vram-pool 2048` → N = 3072 MB = 3221225472 字节（被 3 GB floor 顶上去，不是 2048+256）。
- `--moe-vram-pool 5120` → N = 5376 MB（> 4 GiB，但这只是上限值，不代表真能分到 5 GB 单段；单张量仍受 4 GiB − 1 的 `maxStorageBufferRange` 限制）。
- 多个 Vulkan 池参数都写时，宏每次都 `_putenv_s` 覆盖，**最后一次调用的值胜出**（进程全局单值，无 per-pool 值）。
- 小池子不会因此被"缩小"：floor 3072 MB 的设计意图就是小池子也不把驱动默认值往下拉（注释 `:5-7`）。

### 1.4 能不能反复申请 / 分段是怎么做的

能。证据在 StreamMoE 自己的池分配代码，不在 ggml-vulkan：

`src/server/route_b_inject.cpp:102-128` `vram_alloc_group()`：

```cpp
// :102-105 注释：按组分配槽对齐的块；失败就减半（始终整槽倍数）重试；
// 成功的块不会缩小下一次尝试，循环一直探测设备堆，直到满或单个槽也失败。
size_t vram_alloc_group(...) {
    size_t got = 0, chunk = want_bytes;
    while (got < want_bytes) {
        const size_t ask = chunk < want_bytes - got ? chunk : want_bytes - got;
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, ask);
        if (buf) { pool->vram_buffers.push_back(buf); /* ... seg ... */ got += ask; }
        else { const size_t half = (ask / 2 / slot_size) * slot_size; if (half < slot_size) break; chunk = half; }
    }
    return got;
}
```

- 每次 `ggml_backend_buft_alloc_buffer(buft, ask)` 都是一次独立的 VkBuffer 申请，各自受 `max_buffer_size` 限制；一个组要不到整块就减半重试，多个 `vram_seg_t`（`:47-54`，`pool->vram_segs`）拼成一个池。所以 **5120 MB 池 ≠ 一个 5120 MB 的 buffer**，而是若干 ≤ 上限的段之和；总量超过单段上限是设计内的常态。
- 注册给调度器时（`:276-312`）每段各自成一个 `vram_region_t`。

### 1.5 与"2048 MB 池跑出单段 2041/2048 MB"的观测的关系

一致，不矛盾。`docs/WORK_IN_PROGRESS.md:95`（I3）：

> I3 Vulkan0 真分配：2048MB 成功；3G/4G/5G/6G/7G 全 OOM。两层限制：① RX590 驱动 maxBufferSize 偏低（ggml-vulkan.cpp:6377，需 `GGML_VK_FORCE_MAX_BUFFER_SIZE` env 绕过）② 绕过后 vkAllocateMemory 真 OOM——8GB 卡实际空闲 ~2.5GB（-ngl 2 dense + vulkan 运行时 + 系统占用）。M2+ 分段分配规避，不依赖单 buffer

即：

- 2048 MB 单池能成功，是因为 `--moe-vram-pool 2048` 已通过 `STMOE_VK_FORCE_MAX` 把上限抬到 3072 MB，越过了驱动 2 GiB 的假上限；真正决定成败的是第二层——堆里实际空闲。
- 3G 及以上全 OOM，是**真 OOM**（当时卡上只剩 ~2.5 GB 空闲），不是 cap 没抬够。不要把"设了变量就能分到 4G"理解成"卡上一定有 4G 空闲"。
- 现在的分段分配（§1.4）就是 I3 之后的选择：不再依赖单个大 buffer。

### 1.6 最小可验证说法（只写步骤，本次没有实际跑大分配）

1. 读驱动默认值（不跑模型）：`vulkaninfo --json` 或历史 JSON，确认 `maxBufferSize = 2147483648`。
2. 对照实验（各跑一次 `--moe-vram-pool 2048` 的 StreamMoE 二进制，别的参数相同）：
   - 不设变量、且绕过 `STMOE_VK_FORCE_MAX` 的版本（或直接用上游 llama-cli）：预期在 `ggml_vk_create_buffer` 抛 `Requested buffer size exceeds device buffer size limit`，或调度器把大张量分流走。
   - 设 `$env:GGML_VK_FORCE_MAX_BUFFER_SIZE='4294967295'` 再跑：预期能过 cap 检查，成败改由堆空闲决定；日志看 `route B: device pool 'Vulkan0' got X/2048 MB`。
   - 设 `$env:GGML_VK_FORCE_MAX_BUFFER_SIZE='3221225472'`（= 3072 MB，即 STMOE 对 2048 池的设定值）再跑：应与 `--moe-vram-pool 2048` 的默认行为一致。
3. 反复申请验证：`--moe-expert-pools Vulkan0:2048,Vulkan0:2048`（两个同设备池）或一次 5120 MB 池，看日志里 `vram_segs` 是否多段、每段是否 ≤ 上限、总量是否超过单段上限。注意：这会真实占显存，跑之前先确认 P100/N466 等并发任务没有占满 590 以外的资源、且接受失败回退到 RAM。

---

## 任务 2 — 可能性探针（torch-Vulkan 转发 ggml DLL）

### 2a. DLL 导出： verdict — 可行（图 API 在 ggml-base.dll，Vulkan 只是插件）

工具：`llvm-readobj --coff-exports`，对象：`llama.cpp/build\bin\*.dll`（2026-11-26 实测）。

| DLL | 大小 | 导出数 | 关键内容 |
|---|---|---|---|
| `ggml.dll` | 83,968 B | 16 | 只有 backend 注册/加载：`ggml_backend_dev_by_name`, `ggml_backend_init_best/by_name/by_type`, `ggml_backend_load/load_all`, `ggml_backend_reg_*`, `ggml_backend_register/unload`。**没有**图/张量 API，是个 shim。 |
| `ggml-base.dll` | 773,120 B | 679 | **全部图 API 都在这里**：`ggml_backend_graph_compute`, `ggml_backend_alloc_buffer`, `ggml_backend_tensor_get(_async/_2d)`, `ggml_build_forward_expand`, **`ggml_build_backward_expand`**, `ggml_mul_mat(_id)`, `ggml_rms_norm(_back)`, `ggml_rope_ext(_back)`, `ggml_flash_attn_back`, `ggml_silu(_back)`, `ggml_glu`, `ggml_soft_max_ext(_back)`, `ggml_new_tensor(_1d/_2d/_3d/_4d)`, `ggml_backend_sched_*` 全套。 |
| `ggml-vulkan.dll` | 55,550,464 B | **8** | 只有插件入口：`ggml_backend_vk_reg`, `ggml_backend_vk_init`, `ggml_backend_vk_buffer_type`, `ggml_backend_vk_host_buffer_type`, `ggml_backend_is_vk`, `ggml_backend_vk_get_device_count/description/memory`。**没有**图 API、没有张量 API。 |
| `llama.dll` | 2,898,944 B | 261 | llama 高层 API（`llama_model_load_from_file`, `llama_decode`, `llama_get_logits` 等，见上次探针）；不直接暴露 ggml backend 图 API。 |
| `ggml-cpu.dll` | 1,067,008 B | （未逐项列） | CPU 后端插件，与 vulkan 对称。 |

结论：

- **不要只 load `ggml.dll` / `ggml-vulkan.dll` 就想建图。** 正确链是：`ggml-base.dll`（图/张量/后端通用 API）+ `ggml-vulkan.dll`（经 `ggml_backend_load` / `ggml_backend_vk_reg` 注册为后端）+ 需要时 `llama.dll`（高层模型加载）。ctypes 直调必须同时带上 `ggml-base.dll`，否则连 `ggml_new_tensor` 都拿不到。
- `llama.dll` 本身不直接给逐层 hidden / 图 API；hidden-dump 走的是 `llama_context_params.cb_eval` + `ggml_backend_tensor_get`（见上次 README §3），那条路依然成立。
- `ggml_backend_tensor_get` 存在于 `ggml-base.dll`，所以"跑完图再把张量读回 host"这一步不需要改 llama.cpp。

### 2b. ggml 反向支持： verdict — 部分可行；attention 反向是缺口

范围：vendored `StreamMoE/third_party/llama.cpp\ggml/src/ggml-vulkan/ggml-vulkan.cpp`（`ggml_backend_vk_device_supports_op`，`:18051` 起；执行 switch 另见 `:15573` 起、`18372` 起）；反向展开函数 `third_party/llama.cpp/ggml/src/ggml.c:6651` `ggml_compute_backward` + `:7245` `ggml_build_backward_expand`。llama.cpp（git `f280b2698`）同文件核对一致：`FLASH_ATTN_BACK` 0 命中。

#### (i) Vulkan `supports_op` 里有反向的算子（有）

| 算子 | supports_op 证据 | 备注 |
|---|---|---|
| MUL_MAT / MUL_MAT_ID（前向） | `:18127-18192`，F32/F16/BF16/量化全列 | 反向 matmul 就是再调一次 MUL_MAT（转置），可复用前向 kernel |
| RMS_NORM | `:18380` 返回 true | |
| RMS_NORM_BACK | `:18397-18399`，要求 `src0` F32 且 contiguous | **FP16 反向不支持**，须 F32 |
| ROPE / ROPE_BACK | `:18372-18375` 返回 true | |
| UNARY（含 SILU，`:18082-18111`） | F32/F16 且输入输出同 dtype | |
| SILU_BACK | `:18397-18399` 同 RMS_NORM_BACK，F32 contiguous | |
| GLU（含 SWIGLU，`:18112-18126`） | F32/F16 | 反向在 ggml 侧展开成 `silu_back` + `mul`（`ggml.c` GLU 分支），不需独立的 GLU_BACK kernel |
| SOFT_MAX_BACK | `:18480` 有 case；执行 `:13565` 有实现 | |
| GET_ROWS_BACK / REPEAT_BACK | `:18277-18278` / `:18370-18371`，F32 | |
| ADD/SUB/MUL/DIV、CPY/CONT/DUP、RESHAPE/VIEW/PERMUTE/TRANSPOSE | `:18302-18393` 等 | 基础算子全 |

#### (ii) 缺失：FLASH_ATTN_BACK（没有，且 ggml 反向展开本身也不支持 FLASH_ATTN_EXT）

- `ggml-vulkan.cpp` 全文件搜 `FLASH_ATTN_BACK`：**0 命中**。`supports_op` 有 `GGML_OP_FLASH_ATTN_EXT` 前向（`:18193-18240`，要求 Q 为 F32、输出 F32、KV 类型匹配、coopmat2 或 subgroup shuffle/vote），但没有对应的 BACK case；执行 switch（`:15753` 附近）也只有 `FLASH_ATTN_EXT`。
- 更根本的是 ggml 自己的反向展开：`ggml_compute_backward`（`ggml.c:6651` 起）的 switch 列出的 case 有 DUP/ADD/MUL/MUL_MAT/RMS_NORM/ROPE/SOFT_MAX/UNARY/GLU 等，**没有 `GGML_OP_FLASH_ATTN_EXT`，也没有 `GGML_OP_MUL_MAT_ID`**；default 分支直接 `GGML_ABORT("%s: unsupported ggml op for backward pass: %s")`。
- `ggml_flash_attn_back` 这个**构造函数**存在（`ggml.c:5516`，`ggml-base.dll` 也导出），但 `ggml_build_backward_expand` 不会为 `FLASH_ATTN_EXT` 节点调用它——所以对整层 transformer 图直接调 `ggml_build_backward_expand` 会在 attention 处 abort，不是静默 fallback。

结论（分两层，不要混淆）：

1. **ggml 原生反向图路线**：对 0.8B 的整层图**不可直接走**。要走通必须二选一：(a) 前向不用 `FLASH_ATTN_EXT`，改走分解式 attention（`MUL_MAT(QK^T)` + `SOFT_MAX` + `MUL_MAT(V)`，这三者的反向 Vulkan 都有：MUL_MAT 复用、SOFT_MAX_BACK 有）；(b) 自己给 `FLASH_ATTN_EXT` 补一个 ggml 反向分支 + 给 Vulkan 补一个 `FLASH_ATTN_BACK` shader（工作量最大）。
2. **torch autograd 路线**：torch 的求导公式也不凭空产生 attention 反向 kernel——同样要有人提供 `FLASH_ATTN_BACK`（或分解式 attention 的反向）。但这不推翻"torch 转发 ggml DLL"的整体路线：matmul / norm / rope / silu / glu 的反向都能复用现有 Vulkan kernel，缺的只是 attention 这一块，且有 (a) 这条退路。

补充：`MUL_MAT_ID` 同样没有 ggml 反向 case——MoE 专家（`MUL_MAT_ID`）的反向在 ggml 原生路线里也是缺的；0.8B 是 dense 模型，不受影响，MoE 才需要另算。

### 2c. torch PrivateUse1 / 自定义设备： verdict — custom_op 路线已实测可行；完整 PrivateUse1 设备须走 C++ 扩展

探针：`probe_torch_privateuse1.py` + `probe_torch_privateuse1_b.py`，用 `llm-info-geometry/.venv/Scripts/python.exe` 实跑（未加载模型）。

实测输出（摘要，全文见探针脚本旁的运行记录）：

```
torch 2.14.1+cu126
cuda_available True
cuda_device_count 1
custom_op True
register_autograd True
register_fake True
_register_privateuse1_backend False
_get_privateuse1_backend_name True
_set_privateuse1_backend_name False
privateuse1_in_dir_library ['CustomOpDef', 'custom_op']
has_cpp_extension True torch.utils.cpp_extension
custom_op_forward_ok [1.6312627792358398, 1.8398401737213135, 1.325913667678833]
custom_op_backward_ok [1.0, 1.0, 1.0]
device_types privateuseone
```

第二支探针：

```
torch.register_privateuse1_backend False
torch._C names ['_get_privateuse1_backend_name', '_rename_privateuse1_backend']
torch._C._get_privateuse1_backend_name privateuseone
get_device_module privateuseone err RuntimeError Device 'privateuseone' does not have a corresponding module registered as 'torch.privateuseone'.
empty privateuseone err ModuleNotFoundError No module named 'torch.privateuseone'
```

结论：

- **Python 侧 `torch.library.custom_op` + `register_autograd` + `register_fake` 全部可用，且最小验证已通过**：`probe_vk::add_one` 前向（CPU 张量）+ 反向（grad 全 1）都正确。这就是上次说的"最小档垫片"——不需要 C++、不需要注册设备，就能先把一个算子转发出去验证。
- **完整 PrivateUse1 设备在 Python 里没有注册入口**：`torch.register_privateuse1_backend` 不存在；`torch._C` 里只有 `_get_privateuse1_backend_name` / `_rename_privateuse1_backend`（当前默认名 `privateuseone`）。`torch.empty(..., device="privateuseone")` 直接报 `ModuleNotFoundError: No module named 'torch.privateuseone'`。
- 所以正式设备档必须走 **C++ 扩展**：`torch.utils.cpp_extension` 可用（已验证 import）；扩展里要做重命名（`_rename_privateuse1_backend("vulkan")`）、注册分配器（`c10::Allocator` / `PrivateUse1` 的 `Allocator`）、注册分发表（`TORCH_LIBRARY_IMPL(aten, PrivateUse1, ...)` 覆盖 `aten::mm` 等）、并提供一个 `torch.vulkan` 设备模块（`torch.get_device_module("vulkan")` 才认）。这部分本次只查到接口形态，没有写扩展代码。
- 结合 2a/2b 的下一步顺序建议：① `custom_op` 垫片先转发一个 `mm` 到 ggml-base + vulkan 后端验证正确性 → ② 补齐 linear/norm/rope/attention（attention 先用分解式，避开 `FLASH_ATTN_BACK` 缺口）跑通 0.8B 前向 → ③ 在 DLL 侧或 torch 侧补 attention 反向 → ④ 最后再做成正式 PrivateUse1 设备。不要倒过来先做设备注册。

---

## 总 verdict

| 项 | verdict |
|---|---|
| 环境变量名 | **已确认**：`GGML_VK_FORCE_MAX_BUFFER_SIZE`（上游），StreamMoE 宏 `STMOE_VK_FORCE_MAX`，引入 commit `2df6fca`（2026-09-03） |
| 不设 / 设的行为 | **已确认**：不设 = 驱动 `maxBufferSize` 2 GiB；设 = 该值（字节），实际单张量天花板 4 GiB − 1（`maxStorageBufferRange`）；只管单段、可反复申请 |
| 2048 MB 池观测 | **已解释**：2048 成功靠抬 cap + 堆够；3G+ OOM 是真 OOM（当时空闲 ~2.5 GB），与 cap 无关 |
| DLL 导出 | **可行**：图 API 在 `ggml-base.dll`（679 导出，含 `ggml_build_backward_expand`），Vulkan 插件只有 8 个导出；须三 DLL 一起 load |
| ggml 反向 | **部分可行**：matmul/norm/rope/silu/glu/softmax 反向 Vulkan 都有；**`FLASH_ATTN_BACK` 缺失，且 ggml 原生反向展开不支持 `FLASH_ATTN_EXT`（会 abort）**——须用分解式 attention 或补 kernel |
| torch 接口 | **custom_op 可行（已实测）**；完整 PrivateUse1 设备**待验证**（须 C++ 扩展，Python 无注册入口） |

## 待用户 / 下一步

1. 环境变量部分已闭环，无需再查；如要验证 §1.6 的对照实验，跑之前确认 590 空闲（当时 N466 等任务可能占资源）。
2. torch-Vulkan 路线的下一步是 `custom_op` 转发一个 `mm`（2c 已证明接口可用，2a 已证明 DLL 入口齐全），是否开工等用户拍板。
3. 注意版本耦合：探针 b 用的是 vendored 树 + llama.cpp `f280b2698`，两处 `FLASH_ATTN_BACK` 均为 0 命中；以后 llama.cpp 升级要重查这一行。

---

## §3 参考源码清单（反向算子）/ Reference code for backward ops

**追加日期：2026-11-26。追加原因：用户纠正——“版本不支持的意思是没有 binary 开箱即用，不等于一个函数都没有价值”。此前报告里“torch-directml 是死路”的说法只对“装二进制直接用”成立，对“读源码参考”不成立，本节据此补上四处参考源码的核实结果。核实方法：a/b/c 用 GitHub API（`api.github.com/repos/.../contents/...`）+ GitHub 网页目录 + PyPI/文档核对，d 用主机上的 grep/read 核对 vendored 树；分支均为 main/master，核查日 2026-11-26。**

**先说结论：四处里没有一处能直接给你一个“Vulkan 上的 transformer 全套反向”。能直接抄的是：反向的数学公式（ggml.c）、GLSL 的写法与 buffer/pipeline 组织（PyTorch Vulkan / ExecuTorch Vulkan）、PrivateUse1 插件的骨架思路（torch-directml，见 3.1 的“未核实”说明）。缺口仍然是 attention 反向（§2b 的结论不变）。**

### 3.0 总览：二进制死，源码活

| 参考 | 二进制/开箱即用 | 源码参考价值 | 定位 |
|---|---|---|---|
| torch-directml（microsoft/DirectML） | 死：最后 PyPI 0.2.5.dev240914（2024-09-15），要求 torch==2.4.1，与主机 torch 2.14.1 不兼容；仓库 README 开头即“DirectML is in maintenance mode” | 有：PrivateUse1 插件骨架思路、transformer 训练样例、DML 算子覆盖 | 抄思路，不抄代码（HLSL/D3D12 ≠ GLSL/Vulkan；且插件 C++ 源码未在公开树里定位到，见 3.1） |
| PyTorch 原生 Vulkan（pytorch/pytorch） | 死：只是源码目录，无独立 binary；PyTorch Mobile 已弃用 | 有：GLSL 写法、Context/Allocator/Pipeline/Shader 组织、mm/layernorm/softmax 等前向算子 | 抄 GLSL 与运行时组织；无反向、无 attention、无 RMSNorm/RoPE |
| ExecuTorch Vulkan（pytorch/executorch） | 与本任务无关的 binary（推理 delegate）；不能装来跑 torch 训练 | 有，且最新：SDPA/RoPE/RMSNorm/GEMM 的 GLSL 前向、算子注册表、coopmat GEMM | 抄前向 GLSL 与算子注册；推理专用，无 autograd、无通用反向（adamw_step 只是优化器步进原语，不是反向） |
| ggml.c（vendored llama.cpp） | 不适用（这是公式，不是 binary） | 最高：反向的数学公式本身就在这里，逐个 case 可抄 | 抄公式；Vulkan kernel 仍需自己写（公式 ≠ kernel） |

### 3.1 torch-directml — 仓库名先纠正，插件源码未在公开树定位到

**仓库（已核实）：`microsoft/DirectML`，默认分支 master。`microsoft/torch-directml` 与 `microsoft/pytorch-directml-plugin` 两个名字在 2026-11-26 用 GitHub API 查均为 HTTP 404——不要再用这两个名字。**

- 仓库描述（API 返回原文）：“⚠️DirectML is in maintenance mode ⚠️ DirectML is a high-performance, hardware-accelerated DirectX 12 library for machine learning.”
- `PyTorch/` 目录（API 核实，master）：只有样例，没有插件 C++ 源码。内容：`README.md`、`audio/`、`cv/`、`diffusion/`、`llm/`、`transformer/`。其中 `transformer/attention_is_all_you_need/` 是一个完整 Transformer 训练样例——这是能抄的东西：它证明了 torch-directml 插件当年确实支持 Transformer 训练（前向+反向走 autograd，算子落到 DML 设备上）。
- `.gitmodules` 只有两个 submodule：`Python/pybind11`、`Python/gpgmm`，没有 torch-directml 插件源码。
- Releases（GitHub Releases 页核实）：最后一个预发布是 2024-08-15 的 `torch-directml-0.2.4.dev240815`，新增 `avg_pool3d`、`upsample_bicubic2d`、PrivateUse1 的 `device_count` 支持。PyPI 上最后一个是 `0.2.5.dev240914`（2024-09-15），元数据要求 `torch==2.4.1`、`torchvision==0.19.1`。
- PrivateUse1 映射（间接证据，非仓库文件）：微软博客《Transformer support for PyTorch with DirectML is here!》写明插件映射到 torch 的 `PrivateUse1` 后端，`torch_directml.device()` 是 `privateuseone:0` 的包装；issue #613 的报错栈显示 `PrivateUse1: registered at .../pytorch-directml-plugin\torch_directml\csrc/dml\dml_cpu_fallback.cpp:58 [backend fallback]`，issue #397 的栈显示 `.../torch_directml/csrc/dml/DMLTensor.cpp:30`。也就是说插件源码的构建目录叫 `pytorch-directml-plugin`，但这个目录不在 `microsoft/DirectML` 公开树的 master 上——**插件 C++ 源码的文件级路径本次未核实到，标记为未核实（见 §3.6），不要凭记忆写 `torch_directml/csrc/...` 当作公开仓库路径。**
- 哪些算子有反向（未核实到文件级）：没有公开的算子级反向清单可抄。能确认的只有两点：(1) 当年支持 GPT2/BERT 训练，说明 transformer 常用算子的反向在编译好的插件里是通的；(2) 插件对未实现算子有 CPU fallback（`dml_cpu_fallback.cpp`，见上）——这个“未实现就回 CPU”的设计本身值得抄。
- **能抄什么：** PrivateUse1 插件的骨架思路（`device()` 包装 + 后端注册 + 未实现算子回 CPU fallback）、transformer 训练样例的结构、DML 算子本身的覆盖范围（以 `DirectML.h` / Microsoft.AI.DirectML NuGet 为准）。
- **不能抄什么：** HLSL/D3D12 kernel 不能直接搬到 Vulkan GLSL；插件 C++ 源码本次没定位到，开工第一步应先从 wheel（PyPI 上仍有 0.2.5.dev240914 的轮子，内含编译好的扩展与 Python 层 `torch_directml` 包）或 fork 里找回插件源码，再谈抄哪几行。

### 3.2 PyTorch 原生实验性 Vulkan 后端 — 还在 main 里，但开发已移到 ExecuTorch

**位置（已核实，pytorch/pytorch main，2026-11-26）：`aten/src/ATen/native/vulkan/`。**

- 目录结构（GitHub API + 网页目录核实）：
  - `api/`：`Context.{cpp,h}`、`Allocator.{cpp,h}`、`Pipeline.{cpp,h}`、`Command.{cpp,h}`、`Descriptor.{cpp,h}`、`Shader.{cpp,h}`、`ShaderRegistry.{cpp,h}`、`Tensor.{cpp,h}`、`Resource.{cpp,h}`、`Runtime.{cpp,h}`、`Adapter.{cpp,h}`、`api.h`、`vk_api.h`——Vulkan 的 Context/分配器/pipeline/command/descriptor/shader 注册全套都在这里，这是抄运行时组织的第一手材料。
  - `glsl/`：`mm.glsl`、`log_softmax.glsl`、`gelu_tanh.glsl`、`glu_channel.glsl`、`batchnorm.glsl`、`binary_op_tensor.glsl`、`binary_op_scalar.glsl`、`conv2d*.glsl` 等约 100 个文件——GLSL 写法可直接参考。
  - `impl/`：`Arithmetic.{cpp,h}`、`Common.{cpp,h}`、`Packing.{cpp,h}`。
  - `ops/`：`Mm.cpp`、`Layernorm.cpp`、`NativeLayerNorm.cpp`、`Softmax.cpp`、`BinaryOp.cpp`、`UnaryOp.cpp`、`Glu.cpp`、`Convolution.cpp`、`Copy.cpp`、`Clone.cpp`、`Transpose.cpp`、`Mean.cpp`、`Var.cpp`、`Sum.cpp`、`Batchnorm.cpp`、`Gru.cpp`、`Lstm.cpp`、`Register.cpp` 等。
  - 另有 `VulkanGuardImpl.cpp`、`VulkanOpaqueTensorImpl.h`（设备 guard 与 opaque tensor）。
- 覆盖的算子：以视觉/移动端推理为主——mm、layernorm、softmax、binary/unary、conv、pool、gru/lstm。**没有 RMSNorm、没有 RoPE、没有 SDPA/attention、没有 SiLU 专属文件、没有任何反向（`_back`）文件。** 全部是前向。
- 当前状态（有证据，非猜测）：目录本身在 main 里还在（2026-11-26 核实存在），但 PyTorch Mobile 已弃用——discuss.pytorch.org 上的官方回复原话是 “PyTorch Mobile is deprecated … Vulkan support is better on ExecuTorch”；ExecuTorch 文档也写明其 Vulkan Compute Library 是 “a fork/iteration of the PyTorch Vulkan Backend”。所以：**pytorch/pytorch 里的这份当冻结参考，活的开发在 ExecuTorch（§3.3）。**
- **能抄什么：** GLSL 写法（`mm.glsl` 的 tiling、纹理/buffer 布局）、`api/` 的 Context/Allocator/Pipeline/ShaderRegistry 组织、`ops/Mm.cpp` + `Register.cpp` 的算子注册方式。
- **不能抄什么：** 没有反向可抄；没有 transformer 专用算子可抄；它的纹理（image）存储与 ggml 的 buffer 存储是两套布局，直接搬要改。

### 3.3 ExecuTorch Vulkan 后端 — 最新的、活的，但推理专用

**位置（已核实，pytorch/executorch main，2026-11-26）：`backends/vulkan/`。**

- 目录结构（GitHub API + 网页目录核实）：
  - `runtime/api/`：`Context.{cpp,h}`、`ShaderRegistry.{cpp,h}`、`api.h`。
  - `runtime/graph/ops/`：`OperatorRegistry.{cpp,h}`、`DispatchNode`、`ExecuteNode`、`PrepackNode`、`BlitNode`；`impl/`（算子实现）；`glsl/`（shader，每算子配一个 `.yaml` 描述）；`utils/`。
  - `runtime/graph/ops/impl/`（与 transformer 相关，已核实）：`SDPA.cpp`、`RotaryEmbedding.cpp`、`RmsNorm.cpp`、`NativeLayerNorm.cpp`、`Softmax.cpp`、`Embedding.cpp`、`GroupNorm.cpp`、`AdamwStep.cpp`、`FusedCe.cpp`、`BatchNorm.cpp`，以及 `gemm/`、`unary/`、`binary/`、`convolution/` 子目录。
  - `runtime/graph/ops/glsl/`（已核实）：`gemm/`（`coopmat_mm.glsl`、`linear/`、`matmul/`、`tile_utils/`）、`apply_rotary_emb_interleaved.glsl`、`native_layer_norm_buffer/texture.glsl`、`adamw_step.glsl`、`fused_ce.glsl`、`embedding_buffer/texture.glsl`、`group_norm_*.glsl`、`unary/`、`binary/`、`convolution/`。
  - `op_registry.py`（77,537 字节）：算子注册总表，是分区器（partitioner）决定哪些算子下放到 Vulkan 的依据；`partitioner/supported_ops.py`；`custom_ops_lib.py`；`_passes/`；`docs/source/backends/vulkan/vulkan-overview.md`。
- 覆盖的算子（与 transformer 相关，文档 + 代码核实）：`llama.custom_sdpa` / `llama.sdpa_with_kv_cache` / `llama.update_cache`（SDPA 前向融合算子）、`et_vk.apply_rotary_emb`（RoPE 前向）、RMSNorm / LayerNorm / Softmax / Embedding / GEMM（coopmat 矩阵乘，v1.3.1 起 linear/matmul 用 cooperative matrix dispatch）。v0.5.0 发布说明核实：“Added implementation of SDPA + KV cache updated fused operator”与“Added implementation of rotary embeddings”。
- 维护状态（有证据）：活的。v1.4.0（2026-08-07）新增 Linux/Windows 桌面 GPU 的 Vulkan 支持与 opt-in wheel；v1.3.1 的 Vulkan 项是 cooperative matrix dispatch for linear/matmul、更安全的内存分配；文档页明确写 “The Vulkan delegate is currently under active development”。
- **但是：推理专用，无 autograd，无通用反向。** `adamw_step.glsl` / `impl/AdamwStep.cpp` 的存在容易误读——它是一个优化器步进原语（给端侧训练实验用的单步更新），不是“每个算子都有反向”。SDPA、RoPE、RMSNorm 在这里都只有前向。
- **能抄什么：** SDPA 前向融合的 GLSL（`SDPA.cpp` + 对应 shader）、RoPE 前向（`RotaryEmbedding.cpp` + `apply_rotary_emb_interleaved.glsl`，注意 ExecuTorch 默认是 interleaved/Meta 的 RoPE 约定，HuggingFace/Qwen3 是 rotate-half 约定，抄时要对齐）、RMSNorm 前向（`RmsNorm.cpp`——注意 PyTorch 原生 Vulkan 里没有这个）、coopmat GEMM（`gemm/coopmat_mm.glsl`，RX 590 Polaris 是否支持 cooperative matrix 要另查，不要默认能用）、`op_registry.py` 的算子注册表写法。
- **不能抄什么：** 反向一个都没有；它的 AOT 图模式（torch.export → 分区 → 执行）与 torch eager + autograd 是两套执行模型，不能直接套进 §2c 的 custom_op 路线。

### 3.4 ggml 自身的反向数学参考 — 公式在这里，kernel 还得自己写

**位置（主机核实，vendored 树）：`StreamMoE/third_party/llama.cpp/ggml/src/ggml.c`。`ggml_compute_backward` 在 `:6651`，`ggml_build_backward_expand` 在 `:7245`。llama.cpp（`f280b2698`）同文件，§2b 已核对一致。**

`ggml_compute_backward`（:6651–:7127）的 switch 里实际有的反向分支（主机 read 核实，按行号顺序）：

| 行 | 分支 | 反向做法 |
|---|---|---|
| 6672 | DUP | 复制梯度 |
| 6677–6742 | ADD / ADD1 / ACC / SUB / MUL / DIV | 逐元算子反向 |
| 6742–6767 | SQR / SQRT / LOG / SIN / COS | 逐元反向 |
| 6767–6787 | SUM / SUM_ROWS / MEAN / REPEAT / REPEAT_BACK | 归约/重复反向 |
| 6792 | RMS_NORM | 调 `ggml_rms_norm_back` |
| 6799 | MUL_MAT | 两个 matmul：grad_A = grad @ B^T，grad_B = A^T @ grad（即 §2b 说的“反向 matmul 复用前向 kernel”） |
| 6852–6908 | SCALE / SET / CPY / CONT / RESHAPE | 视图/拷贝反向 |
| 6908–6961 | VIEW / PERMUTE / TRANSPOSE | 视图反向 |
| 6961 | GET_ROWS | 嵌入查表反向 |
| 6969–6983 | DIAG_MASK_INF / DIAG_MASK_ZERO / SOFT_MAX | SOFT_MAX 经 `ggml_soft_max_ext_back`（:6991） |
| 6995 | ROPE | 经 `ggml_rope_ext_back` / `ggml_rope_multi_back`（:7014–7016） |
| 7022–7050 | IM2COL / POOL_2D / WIN_PART / WIN_UNPART | 卷积/窗口反向 |
| 7050 | UNARY | 内层 switch：ABS / SGN / NEG / STEP / RELU / **SILU（:7073–7075，经 `ggml_silu_back`）** / EXP / EXPM1 / SOFTPLUS |
| 7100 | CROSS_ENTROPY_LOSS | 交叉熵反向 |
| 7106 | GLU | **只支持 SWIGLU**（:7108–7114，展开成 `silu_back` + `mul`，不需要独立的 GLU_BACK kernel）；其他 GLU op 直接 abort（:7118） |
| 7122–7127 | NONE / COUNT / default | `GGML_ABORT("%s: unsupported ggml op for backward pass: %s")` |

**没有的（与 §2b 一致，主机核实）：`GGML_OP_FLASH_ATTN_EXT`、`GGML_OP_MUL_MAT_ID`、`GGML_OP_FLASH_ATTN_BACK` 都不在 switch 里。** 注意区分：`ggml_flash_attn_back` 这个构造函数存在（`ggml.c:5516`，`ggml-base.dll` 也导出，见 §2a），但 `ggml_build_backward_expand` 永远不会为 `FLASH_ATTN_EXT` 节点调用它。

**与 Vulkan 后端支持的交叉核对（§2b 的结论复核一致）：** 一个反向算子要在 590 上真正跑通，需要 ggml.c 公式层和 ggml-vulkan kernel 层同时有。现状：MUL_MAT（公式 + Vulkan 前向 kernel 复用）、RMS_NORM_BACK（公式有，Vulkan 仅 F32）、ROPE_BACK（公式有，Vulkan 有）、SOFT_MAX_BACK（公式有，Vulkan 有）、SILU_BACK（公式有，Vulkan F32）、SWIGLU（公式展开，无需独立 kernel）、GET_ROWS_BACK / REPEAT_BACK（公式有，Vulkan F32）。缺的只有 attention 这一块（FLASH_ATTN_BACK 两层都没有）与 MoE 的 MUL_MAT_ID（公式层没有）。

### 3.5 对照表：0.8B 需要的反向算子 → 首选参考

| 0.8B 反向需要的 | 公式首选（ggml.c） | Vulkan kernel 首选参考 |
|---|---|---|
| 线性层 / QKV / out / MLP 的 matmul 反向 | `ggml_compute_backward` MUL_MAT（:6799） | ggml-vulkan MUL_MAT 前向 kernel 复用；另可参 ExecuTorch `gemm/coopmat_mm.glsl`、PyTorch Vulkan `ops/Mm.cpp` + `glsl/mm.glsl` 的 tiling 写法（注意 coopmat 在 Polaris 上是否可用未核实） |
| RMSNorm 反向 | RMS_NORM（:6792）→ `ggml_rms_norm_back` | ggml-vulkan RMS_NORM_BACK（仅 F32）；前向归约写法可参 ExecuTorch `impl/RmsNorm.cpp` |
| RoPE 反向 | ROPE（:6995）→ `ggml_rope_ext_back` | ggml-vulkan ROPE_BACK；前向可参 ExecuTorch `RotaryEmbedding.cpp` + `apply_rotary_emb_interleaved.glsl`（注意 RoPE 约定：ExecuTorch 默认 interleaved，Qwen3 是 rotate-half） |
| Softmax 反向 | SOFT_MAX（:6983）→ `ggml_soft_max_ext_back` | ggml-vulkan SOFT_MAX_BACK；可参 ExecuTorch `impl/Softmax.cpp`、PyTorch Vulkan `ops/Softmax.cpp` + `glsl/log_softmax.glsl` |
| SiLU 反向 | UNARY/SILU（:7073）→ `ggml_silu_back` | ggml-vulkan SILU_BACK（F32）；逐元写法可参 PyTorch Vulkan `ops/UnaryOp.cpp` |
| SwiGLU 反向 | GLU/SWIGLU（:7106–7114，展开成 silu_back + mul） | 无需独立 kernel；可参 ExecuTorch `glsl/unary/` 与 PyTorch Vulkan `glsl/glu_channel.glsl` 的逐元写法 |
| 嵌入查表反向 | GET_ROWS（:6961） | ggml-vulkan GET_ROWS_BACK（F32）；可参 ExecuTorch `impl/Embedding.cpp` |
| attention 反向 | **无**（ggml.c switch 里没有 FLASH_ATTN_EXT） | **无**（三处参考里都没有 FLASH_ATTN_BACK；ExecuTorch 的 SDPA.cpp 只有前向）→ 退路仍是 §2b 的分解式 attention（MUL_MAT + SOFT_MAX + MUL_MAT(V)）或自己补 kernel |

### 3.6 能抄 / 不能抄汇总与未核实清单

**能抄（按优先级）：**
1. ggml.c 的反向公式（§3.4 的表）——开工先照这个表列出要实现的反向算子清单。
2. ExecuTorch Vulkan 的 SDPA/RoPE/RMSNorm/GEMM 前向 GLSL（§3.3）——这是四处里最新、与 transformer 最贴合的前向参考。
3. PyTorch 原生 Vulkan 的 `api/` 运行时组织与 `glsl/mm.glsl`（§3.2）——抄“怎么组织一个 Vulkan 后端”，不抄算子全集。
4. torch-directml 的插件骨架思路与 transformer 训练样例（§3.1）——抄“PrivateUse1 + 未实现回 CPU”的设计，不抄 HLSL。

**不能抄：**
- 任何一处的 binary/安装包（torch-directml 要求 torch==2.4.1；ExecuTorch 是推理 delegate，不能当 torch 训练后端装）。
- HLSL（DirectML）直接当 GLSL（Vulkan）用；D3D12 的资源/同步模型直接当 Vulkan 用。
- ExecuTorch 的 AOT 图模式直接套进 torch eager + autograd。
- `adamw_step.glsl` 当成“ExecuTorch 有通用反向”的证据——它只是优化器步进原语。

**未核实到文件级（不要编造，留待开工时补）：**
1. torch-directml 插件 C++ 源码的文件级路径：`microsoft/torch-directml` 与 `microsoft/pytorch-directml-plugin` 在 GitHub API 上均为 404；`microsoft/DirectML` 公开树 master 上只有样例。插件源码的唯一间接证据是 issue 报错栈里的构建机路径（`pytorch-directml-plugin/torch_directml/csrc/dml/dml_cpu_fallback.cpp:58`、`DMLTensor.cpp:30`）。开工时先从 PyPI 轮子（0.2.5.dev240914，内含编译扩展与 Python 层）或 fork 里找回源码。
2. torch-directml 逐算子的反向清单：无公开清单，本节只确认了“当年支持 GPT2/BERT 训练”与“未实现算子回 CPU”两点。
3. ExecuTorch `coopmat_mm.glsl` 在 RX 590 Polaris 上的可用性：cooperative matrix 是较新的 Vulkan 扩展，Polaris 驱动是否支持未查，抄之前先核实。
4. PyTorch 原生 Vulkan 在新版 torch 里的构建开关状态：目录在 main 里存在，但本次未核实它在当前 torch 构建里是否默认编译。


## §4 进展（2026-11-26 追加）：custom_op mm 转发已跑通

- 脚本 `custom_op_mm_vk.py` + 输出 `custom_op_mm_output.txt` + 结论 `custom-op-mm.md`。
- torch `probe_vk::mm`（custom_op + fake + autograd）forward 到 ggml Vulkan DLL，
  F32 小矩阵 4 例 max_abs_diff 9.5e-07 ~ 5.0e-05（容差 1e-4，全过），
  反向 grad_a 2.861e-06、grad_b 9.537e-07，**反向走 ggml-Vulkan，无 CPU fallback**。
- 设备证据：ggml_vulkan 自报唯一设备 Radeon RX 590 Series，`backend_is_vk=True`，
  7368/8192 MiB；P100 全程未用。`ALL_PASS=True`。
- 注意：设备自报 `fp16: 0 | bf16: 0 | matrix cores: none`；小矩阵上 Vulkan
  比 CPU 慢（256³ 为 5.28 ms vs 0.45 ms，首调用 2.1 s 含 shader 编译）——
  当前只证明“能跑对”，未证明“跑得快”。下一步：FP16 探针 → 权重常驻 →
  linear/norm → 分解式 attention → 最后 PrivateUse1 设备。

