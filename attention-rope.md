# 分解式 attention 前向 + RoPE：M8

日期：2026-11-26 · 主机：Windows 10, RX 590 8GB (Vulkan0) + P100 16GB
脚本：`attention-rope-vk.py`（32,886 字节）· 真实输出：`attention-rope-output.txt`
结论先行：**ALL_PASS=True。RoPE 单独三档全过（max_abs ≤2.4e-06，容差 1e-05）；常驻版全 attention seq 8/32/128 中位数 2.49 / 3.52 / 6.40 ms，正确性三档全过（max_abs ≤1.9e-05，容差 2e-03）；同进程重建基线 40.52 / 42.41 / 45.64 ms，提速 16.3x / 12.0x / 7.1x。两种 causal mask 方式都通。没有岔路。**

## 0. 方法：先对三份参考，再下结论（PROGRESS.md §9）

本次按用户调试指引做：出结论之前先对三份参考的接法，算子本身一个字没改。

| 参考 | 读了什么（实际文件，以行为准） | 用来定什么 |
|---|---|---|
| ① transformers（CUDA 通路 / HF Python） | `.venv/.../transformers/models/qwen3_5/modeling_qwen3_5.py`：`Qwen3_5TextRotaryEmbedding`（:160-200）、`rotate_half` + `apply_rotary_pos_emb`（:659-700）、`repeat_kv` + `eager_attention_forward`（:705-750）、`Qwen3_5Attention`（:753-813）；`config.json` 的 `text_config` | RoPE 公式、partial rotary、scaling、repeat_kv 分组、mask 加法形式、Q-gate 与 QK-norm（§7） |
| ② llama.cpp Qwen 模型代码（C++） | `llama.cpp/src/models/qwen35.cpp` `build_layer_attn`（:260-320）、`src/llama-graph.cpp` `build_attn`（:2605-2680）、`ggml/src/ggml-cpu\ops.cpp` 的 rope / soft_max_ext / diag_mask / mul_mat 实现、`ggml/src/ggml-vulkan\ggml-vulkan.cpp` 的 ROPE / SOFT_MAX / DIAG_MASK 分发 | 图接法：reshape→rope→permute→mul_mat(K,Q)→soft_max_ext→cont(transpose(V))→mul_mat(V,P)→permute→cont_2d→O；V 必须先 transpose 再 cont；mask 是 host 填的 0/-inf 张量 |
| ③ ggml 头文件与实现（算子语义） | `ggml/include/ggml.h`（rope :1793-1840、soft_max_ext :1758、diag_mask :1704、mul_mat :3278 构造）、`ggml/src/ggml.c` `ggml_can_mul_mat` | n_dims/mode/theta 的参数语义、mul_mat 广播条件、softmax 的 mask 加法 |

三份参考在 M8 的所有关键点上互相印证（见 §1、§3、§4），没有对不上的地方，所以没有停下来报岔路。

## 1. RoPE 约定核实结论：rotate-half（GPT-NeoX 式），不是 interleaved

### 1.1 Qwen3.5-0.8B 的真实配置（`models/Qwen3.5-0.8B/config.json` 的 `text_config`，实测）

- `rope_theta = 10000000`（1e7），`rope_type = "default"`，`partial_rotary_factor = 0.25`，`head_dim = 256`
- `mrope_interleaved = true`，`mrope_section = [11, 11, 10]`——这是**多模态 M-RoPE**的参数，文本侧的 `recomposition_frequencies` 在纯文本输入下是恒等（见 1.2）
- 由此：rotary_dim = int(256 × 0.25) = **64**，只有每个 head 的前 64 维旋转，后 192 维原样通过

### 1.2 transformers 侧（参考 ①）：rotate_half + 部分旋转

- `compute_default_rope_parameters`：`dim = int(head_dim * partial_rotary_factor) = 64`；`inv_freq = 1 / (base ** (arange(0, 64, 2) / 64))`，即 `inv_freq[j] = 1e7^(-2j/64)`，j=0..31；`attention_scaling = 1.0`（cos/sin 不缩放）
- `forward`：`freqs = position_ids * inv_freq`；`cos/sin` 后过 `recomposition_frequencies`：纯文本时三个位置行完全相同（`position_ids.expand(3, -1, -1)`），`freq[1]/freq[2]` 向 `freq[0]` 的覆写不改变任何值；最后 `cat((freqs_thw, freqs_thw), -1)`，cos/sin 长度 64，布局为 `[c0..c31, c0..c31]`
- `rotate_half(x) = cat((-x2, x1))`，x1/x2 为前后两半；`apply_rotary_pos_emb`：只对前 64 维 `q_rot` 做 `q_rot*cos + rotate_half(q_rot)*sin`，后 192 维 `q_pass` 原样拼接回去

### 1.3 ggml 侧（参考 ②③）：`ggml_rope_ext` 的 NEOX 模式就是同一个旋转

- `ggml.h:1793`：`if (mode & GGML_ROPE_TYPE_NEOX) - GPT-NeoX style`；`GGML_ROPE_TYPE_NEOX = 2`（:251），`NORMAL = 0` 是 interleaved（GPT-J 式）
- CPU 实现（`ggml-cpu/ops.cpp:5949-6107`）：`theta_scale = powf(freq_base, -2.0f/n_dims)`——n_dims=64 时与 Qwen 的 `inv_freq` 指数完全一致；NEOX 分支调 `rotate_pairs(n_dims, n_dims/2, ...)`，即配对 `(i, i+32)`，`dst[i] = x[i]*cos - x[i+32]*sin`、`dst[i+32] = x[i]*sin + x[i+32]*cos`，与 `rotate_half` 的数学恒等；`n_dims` 之外的维由 "fill the remain channels" 循环原样复制（`GGML_ASSERT(n_dims <= ne0)`）
- `ggml_rope_cache_init`（ops.cpp:5842）：`ext_factor = 0` 时 YaRN 分支不触发，`theta = pos * theta_scale^j`，`mscale = attn_factor = 1.0`，cos/sin 无缩放
- Vulkan 分发（`ggml-vulkan.cpp:13684`、`ggml_vk_make_rope_constants` :13232）：mode / n_dims / theta_scale / freq_base 等原样进 push 常量；`supports_op(ROPE)` 只要求 `ggml_is_contiguous_rows`（:18372）
- llama.cpp 的 Qwen3.5（`qwen35.cpp:301-313`）用的是 `ggml_rope_multi`（M-RoPE，sections `[11,11,10]`），不是 `ggml_rope_ext`。文本侧等价：`ggml.h:1870` 注明 MROPE 自动用 NEOX 排序；CPU 的 `ggml_mrope_cache_init` 里三个位置角 `theta_t/theta_h/theta_w` 在纯文本下全等于 token 位置 p（`sector` 划分只决定用哪个位置值），所以旋转与 `rope_ext(NEOX, n_dims=64)` 逐元素相同。M8 主路径用 `rope_ext(NEOX)`（更小、更直接），等价性由实测对照（§5）证明，不是只凭推理

### 1.4 对照表（一句话）

| 维度 | Qwen3.5 文本 | ggml_rope_ext（M8 调用） | 是否一致 |
|---|---|---|---|
| 配对方式 | rotate-half：`(i, i+32)` | NEOX：`rotate_pairs(64, 32)` | ✅ |
| 旋转维数 | 64（256×0.25） | `n_dims=64`，其余直通 | ✅ |
| 频率 | `1e7^(-2j/64)`，j=0..31 | `theta_scale=1e7^(-2/64)`，逐对累乘 | ✅ |
| 位置 | token 序号 `pos[i2]` | `pos` 为 int32 向量，`pos[i2]`（i2 = ne2 = seq 维） | ✅ |
| cos/sin 缩放 | 1.0 | `freq_scale=1.0, ext_factor=0, attn_factor=1.0` | ✅ |
| 超出上下文 | 无（纯 prefill，pos 0..M-1） | `n_ctx_orig=262144`（= max_position_embeddings；ext_factor=0 时不影响结果） | ✅ |

**结论：没有岔路。** interleaved（`GGML_ROPE_TYPE_NORMAL`）是错的选项，已排除；`mrope_interleaved=true` 只影响视觉分支，不影响文本 RoPE；llama.cpp 的 `rope_multi` 与本步的 `rope_ext(NEOX)` 在文本下等价。

## 2. 图结构（常驻版，每 seq 一个 `ResidentAttn` 实例）

M7 常驻模式复用：单 backend/ctx/graph/buffer，权重 HtoD 一次，每调用只换输入 X。叶子：X (M,1024) F32；Wq (1024,2048)、Wk/Wv (1024,512)、Wo (2048,1024) F32；pos int32 (M,) = 0..M-1；mask F32 (M,M)（§4）。

| # | 节点 | 形状（ggml ne） | 说明 |
|---|---|---|---|
| 1–3 | `Q2/K2/V2 = mul_mat(W.T, X)` | `[2048,M] / [512,M] / [512,M]` | M6 已验证的映射 |
| 4–6 | `reshape_3d` | `[256,8,M] / [256,2,M] / [256,2,M]` | 只改解释，不搬数据（(M,2048) 的 C-order 字节与 ne=[256,8,M] 同布局） |
| 7–8 | `rope_ext(Q3/K3, pos, NULL, 64, NEOX, ...)` | 同上 | 只转 Q、K；V 不转 |
| 9–11 | `permute(0,2,1,3)` | `[256,M,8] / [256,M,2] / [256,M,2]` | 位置维换到 ne1，head 维到 ne2（rope 要求位置在 ne2，所以先 rope 后 permute） |
| 12 | `S = mul_mat(Kp, Qp)` | `[M,M,8]` | ne0=key、ne1=query；K 的 2 heads 向 Q 的 8 heads 广播（§3） |
| 13 | `P = soft_max_ext(S, mask, 1/16, 0.0)` | `[M,M,8]` | softmax 沿 ne0（key 维）逐 query/head；scale 融合在 softmax 里 |
| 14 | `Vt = cont(transpose(Vp))` | `[M,256,2]` | 必须 transpose **再 cont**：`mul_mat` 断言 `!ggml_is_transposed(a)`（llama.cpp 同款写法） |
| 15 | `O3 = mul_mat(Vt, P)` | `[256,M,8]` | `O[d,m,h] = Σ_j V[j,d,h]·P[j,m,h]` |
| 16–17 | `permute(0,2,1,3)` → `cont_2d(2048, M)` | `[2048,M]` | 合并 heads |
| 18 | `Y = mul_mat(Wo.T, O2)` | `[1024,M]` = numpy `(M,1024)` | O 投影 |

每节点都查了 `supports_op`（rope_q / rope_k / scores / softmax / v_cont / pv / out），全为 True 才跑；任一 False 会直接报错，不静默跑。

## 3. GQA 方式：ggml 原生广播，分组式（不是隔位）

- transformers（参考 ①）：`repeat_kv` = `repeat_interleave(n_rep=4)`，分组：KV head 0 → Q heads 0–3，KV head 1 → Q heads 4–7。`num_key_value_groups = 8 // 2 = 4`。
- ggml 构造侧（`ggml.c:3270` `ggml_can_mul_mat`）：允许 `t1->ne[2] % t0->ne[2] == 0`，即 src0（K，ne2=2）可广播到 src1（Q，ne2=8）；结果 ne2 取自 b（Q）= 8。
- ggml CPU 实现（`ggml-cpu/ggml-cpu.c` `mul_mat_one_chunk`）：`r2 = ne12/ne02 = 4`，`i02 = i12 / r2`——输出 head `i12` 用 src0 的 head `i12 // 4`。**是分组式，与 `repeat_interleave` 完全一致**，不是 `i12 % 2` 的隔位式。M8 之前凭印象担心过隔位，已证伪。
- Vulkan 侧：端到端对照即证据——参考实现用 `repeat_interleave`，ggml 图用原生广播（K 不复制）；若 Vulkan 的广播是隔位式，全 attention 三档必败。实测三档全过（§5），所以 Vulkan 的广播也是分组式。
- M9 可直接用原生广播，不用 host 侧复制 K/V（K/V 投影输出 512 列直接进图）。

## 4. Causal mask：两种方式都通，主路径用 llama.cpp 式

- **主路径（host mask）**：mask 是 host 填的 F32 叶子张量（M,M），`[query, key]` 处 `key > query` 为 `-inf`、其余为 0；`soft_max_ext(S, mask, 1/16, 0.0)`。语义经 CPU 实现核实（`ops.cpp:5449`）：`y = softmax(src0*scale + slope*mask)`，softmax 沿 ne0，mask 为 NULL 时跳过加法；mask 的 ne2=1 向 8 heads 广播（`i12 = i02 % ne12`）。这就是 llama.cpp 的做法：`kq_mask` 是 host 用 `fill_mask` 填的 0/-inf 张量（`llama-graph.cpp:451`），不是 `diag_mask_inf` 的输出。
- **注意一个易错点**：`diag_mask_inf(S)` 的输出是“分数 + 上三角 -inf”，**不能**把它当 mask 参数再传给 `soft_max_ext`（下三角分数会被加两次）。llama.cpp 的正确组合是“mask 张量做参数”或“diag_mask 后 NULL mask”二选一。
- **变体探针（mask-a，子进程隔离）**：`Sm = diag_mask_inf(S, 0)`（-inf 在 `i0 > i1`，即 key > query，与 CPU 实现 `:5396` 的 `i > n_past + j` 一致），再 `soft_max_ext(Sm, NULL, 1/16, 0.0)`。seq 32，returncode 0，max_abs 1.286e-05，通过。两种方式数值一致，M9 任选其一；主路径保留 host mask（与 llama.cpp 完全同款）。

## 5. 正确性（F32，torch CPU 对照，随机权重/输入，M6/M7 同口径 X×0.1、W×0.05）

### 5.1 RoPE 单独（tol 1e-05；参考实现按 §1.2 的 transformers 公式逐字复现）

| seq | Q (8 heads) max_abs | K (2 heads) max_abs | 尾部 64..255 直通 diff |
|---|---|---|---|
| 8 | 9.686e-08 | 5.215e-08 | 0.0（精确相同） |
| 32 | 6.184e-07 | 5.737e-07 | 0.0 |
| 128 | 2.429e-06 | 1.773e-06 | 0.0 |

- 误差随 seq 增大（位置角变大，cos/sin 的 F32 舍入累积），仍比容差小一个量级以上。
- 尾部直通三档都是精确 0.0：部分旋转的“不转”部分确实没被碰。

### 5.2 全 attention 常驻版（tol 2e-03）

| seq | 首次输入 max_abs | 换输入（同图）max_abs | 换回首次输入 diff |
|---|---|---|---|
| 8 | 1.898e-05 | 1.451e-05 | 0.0（精确相同） |
| 32 | 1.654e-05 | 1.286e-05 | 0.0 |
| 128 | 1.393e-05 | 1.404e-05 | 0.0 |

- 全 attention 的 max_abs（~1e-05）比 MLP（~1e-07）大两个量级，是正常的：QK^T（256 维求和）+ PV（M 维求和）+ 两次大 mm 的 F32 求和误差逐级累积；仍比容差 2e-03 小两个量级。
- 换输入重跑 X0 输出与首次逐元素完全相同（diff 0.0）——常驻图无残留状态。
- 显存：权重 20.0 MiB（F32）；`bind` 后 free 减少 20.4 / 21.6 / 27.1 MiB（seq 8/32/128）——超出权重的部分是激活 + mask + pos（mask 单 (M,M) F32：seq 128 时 64 KiB；其余为各节点激活，随 M 增长）。

## 6. 时延（中位数，warmup 3 + timed 10，每次调用换全新随机输入）

| seq | 常驻中位数 | min / max | 同进程重建基线（warmup 2 + timed 5） | 提速 |
|---|---|---|---|---|
| 8 | **2.49 ms** | 2.34 / 2.61 | 40.52 ms | **16.3x** |
| 32 | **3.52 ms** | 3.43 / 3.75 | 42.41 ms | **12.0x** |
| 128 | **6.40 ms** | 6.33 / 6.67 | 45.64 ms | **7.1x** |

时延拆分（中位数，warmup 3 + timed 10）：

| seq | set HtoD | compute | get DtoH | 三段和 | 传输占比 |
|---|---|---|---|---|---|
| 8 | 0.02 ms | 1.90 ms | 0.22 ms | 2.14 ms | 11% |
| 32 | 0.05 ms | 3.00 ms | 0.25 ms | 3.30 ms | 9% |
| 128 | 0.19 ms | 4.43 ms | 0.43 ms | 5.05 ms | 12% |

- 瓶颈是 compute（与 M7 一致：传输只占 9–12%）；重建基线三档几乎是平的（40–46 ms），固定开销是 20 MB 权重上传 + 建图。
- 三段和小于总中位数（同 M7 的口径说明：总计时含 host 侧现生成随机输入等开销；两个口径都列出，不只取小的）。

## 7. 真实层与 M8 的差：M9 必须补的三处（本次核实到，M8 没做）

M8 只做了 attention 核心（Q/K/V 投影 → RoPE → 分解 attention → O 投影）。对照 transformers 与 llama.cpp，真实 Qwen3.5 full-attention 层还多三处，**都是 M9 整层前向的待办，不是 M8 的遗漏**：

1. **q_proj 是 1024→4096 的联合投影 + chunk**：`q_proj` 输出 `8×256×2`，按 head 切成 query（2048）与 **gate（2048）**（transformers `:777` `torch.chunk(..., 2, dim=-1)`；llama.cpp `qwen35.cpp` 用 `view_3d` 偏移取 gate）。attention 输出在进 `o_proj` 之前乘 `sigmoid(gate)`（transformers `:811` `attn_output * torch.sigmoid(gate)`；config `attn_output_gate=true`）。M8 的 Wq 是 1024→2048 的纯 Q 投影，gate 没建。
2. **QK-norm**：`q_norm` / `k_norm` 是对每个 head 的 256 维做 RMSNorm（eps 1e-06），在 RoPE **之前**（transformers `:784-785`；llama.cpp `qwen35.cpp` `"Apply Q/K normalization"`，`build_norm(..., LLM_NORM_RMS, ...)`）。RMSNorm 本身在 M6 已验证（F32），但 head 维上的 norm + 它在图里的位置是 M9 的事。
3. **层类型**：config `layer_types` 里 24 层中只有 6 层是 `full_attention`（第 3/7/11/15/19/23 层，与采样层口径一致），其余 18 层是 `linear_attention`（Gated DeltaNet，另有 `linear_key_head_dim=128`、`linear_num_key_heads=16` 等参数）。M9 的“整层”指的是 full-attention 层；linear_attention 层不在 M8/M9 的 attention 图里。

## 8. 未做的事与下一步

1. **没做 F16**：本步全 F32。RoPE 的 F16 与 F16 权重 attention 按老规矩要先放子进程探（`supports_op` 为真 ≠ 能用，M6 教训），留给 M9 决定做不做。
2. **没做反向**：`ggml_rope_ext_back` 与 `ggml_soft_max_ext_back` 存在（ggml.h:1966/1776），但本步只测前向；整图 `backward_expand` 是 M10 的子进程探针。
3. **没做多层串联**：单 attention 核心常驻已验证；24 层是复用同一模式。
4. **下一步 M9**：0.8B 整层前向（RMSNorm→QKV（含 q_proj chunk + QK-norm）→RoPE→attention→sigmoid(gate)→O→RMSNorm→MLP），一整层在一张图里；RMSNorm 处 F32；§7 的三处补齐是 M9 的检查清单。M8 不阻塞 M9，具备条件。
