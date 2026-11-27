# 0.8B 第 3 层（full_attention）整层前向：M9

日期：2026-11-26 · 主机：Windows 10, RX 590 8GB (Vulkan0) + P100 16GB
脚本：`layer-forward-vk.py`（46,168 字节）· 真实输出：`layer-forward-output.txt`
结论先行：**ALL_PASS=True。真实第 3 层权重、一张常驻图，seq 8/32/128 max_abs 2.39e-04 / 5.07e-04 / 7.22e-04（容差 2e-03，torch CPU F32 参考）；真实 token embedding 输入 4.01e-04 / 5.26e-04。常驻中位数 4.58 / 7.16 / 54.44 ms——其中 seq 128 的 54.44 ms 是“第二张并存大图进慢速档”的假象，隔离重测为 12.62 ms（见 §6，模型层设计必须知道）。三处真实层结构全部核实一致，没有岔路。第 0 层是 linear_attention，未碰，留待以后单独立项。**

## 0. 方法：先对三份参考，再下结论（PROGRESS.md §9）

本次按用户调试指引做：出结论之前先对三份参考的接法，算子本身一个字没改——除了一个接法 bug（§7.1，权重布局约定错了，不是算子错了）。

| 参考 | 读了什么（实际文件，以行为准） | 用来定什么 |
|---|---|---|
| ① transformers（CUDA 通路 / HF Python） | `.venv/.../transformers/models/qwen3_5/modeling_qwen3_5.py`：`Qwen3_5Attention.forward`（:770-815）、`Qwen3_5DecoderLayer.forward`（:869-909）、`Qwen3_5RMSNorm`（:835-849）、`eager_attention_forward`（:717-739）、`apply_rotary_pos_emb`（:667-702）；`config.json` 的 `text_config` | chunk 方式、QK-norm 位置、gate 位置、RMSNorm 的 (1+w)、残差顺序、scale/mask |
| ② llama.cpp Qwen 模型代码（C++） | `llama.cpp/src/models/qwen35.cpp` `build_layer_attn`（`Qcur_full` → `view_3d` → Q-norm → K-norm → `rope_multi` → `build_attn` → `ggml_sigmoid(gate)`）、`ggml/include/ggml.h` `ggml_sigmoid`（:1161） | 图接法：联合投影的 view_3d 分法（stride 512/head、gate 偏移 256）、gate 在 attention 之后 sigmoid |
| ③ ggml 头文件与实现（算子语义） | `llama.cpp/ggml/src/ggml.c` `ggml_can_mul_mat`（:3270-3277）、`ggml_mul_mat`（:3282）；M6/M7/M8 已验证的调用链 | mul_mat 的 ne 匹配条件、(in, out) 权重布局约定（§7.1 的根因） |

三份参考在 M9 的所有关键点上互相印证，没有对不上的地方，所以没有停下来报岔路。唯一的分歧点是 RMSNorm 权重的处理：transformers 的 `Qwen3_5RMSNorm` 是零中心化的（`output * (1.0 + weight)`，:848），llama.cpp 的 `build_norm` 是把存量权重原样乘上去——两者一致当且仅当 GGUF 转换时把 +1 烘进权重；本步以 transformers 为准（任务指定），图里显式用有效权重 `(1 + w)`，torch 参考也用 `(1 + w)`。

## 1. 第 3 层真实权重：11 份，全部核对一致

来源：`llm-info-geometry/models/Qwen3.5-0.8B\model.safetensors-00001-of-00001.safetensors`（1,746,942,600 字节，本地实测在位）。`config.json` 的 `text_config.layer_types[3] == "full_attention"`（脚本 assert），`attn_output_gate == true`。P100 实测空闲（`nvidia-smi` 9 MiB / 0%），但本步没有跑 P100 模型——torch 参考全是 CPU。

| 权重（`model.language_model.layers.3.` 前缀） | 形状（torch (out, in)） | dtype | 与预期是否一致 |
|---|---|---|---|
| `input_layernorm.weight` | (1024,) | BF16 | ✅ |
| `post_attention_layernorm.weight` | (1024,) | BF16 | ✅ |
| `self_attn.q_proj.weight` | **(4096, 1024)** | BF16 | ✅ 联合投影 |
| `self_attn.k_proj.weight` | (512, 1024) | BF16 | ✅ |
| `self_attn.v_proj.weight` | (512, 1024) | BF16 | ✅ |
| `self_attn.o_proj.weight` | (1024, 2048) | BF16 | ✅ |
| `self_attn.q_norm.weight` | **(256,)** | BF16 | ✅ 每 head 256 维 |
| `self_attn.k_norm.weight` | **(256,)** | BF16 | ✅ 每 head 256 维 |
| `mlp.gate_proj.weight` | (3584, 1024) | BF16 | ✅ |
| `mlp.up_proj.weight` | (3584, 1024) | BF16 | ✅ |
| `mlp.down_proj.weight` | (1024, 3584) | BF16 | ✅ |

M8 带来的三处，逐项核实：

1. **q_proj 联合投影 + per-head chunk**：(4096, 1024) 实测在位。transformers :781-782 是 `.view(M, 8, 512)` 后 `torch.chunk(..., 2, dim=-1)`——每 head 的 512 维里前 256 是 Q、后 256 是 gate；llama.cpp 是 `view_3d(..., nb1 = elem*512, nb2 = elem*4096, offset 0)` 取 Q、offset `elem*256` 取 gate——同一个分法。**不是**前 2048 列 = Q、后 2048 列 = gate。图里不建 view，改在 host 侧把 q_proj 的行按 head 重排成两份权重（Q 行：每 head 前 256；gate 行：每 head 后 256），各走一次 `mul_mat`——行重排与 view_3d 数学恒等，且避开了 view 算子。
2. **QK-norm 在 RoPE 之前**：q_norm/k_norm 各 (256,) 实测在位；transformers :786-787 在 `apply_rotary_pos_emb`（:791）之前做，llama.cpp 注释写明顺序是 "joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention"。图里 `rms_norm(Q3) * (1+w_qn)` → `rope_ext`，同款顺序。
3. **仅 6 层 full_attention**：`layer_types` 实测 `[linear, linear, linear, full, ...]`，full 层是 3/7/11/15/19/23；第 0 层实测是 linear_attention（`in_proj_qkv` (6144, 1024)、`conv1d`、`A_log` 等 DeltaNet 权重，没有 `self_attn`）。所以 M9 做第 3 层，第 0 层不动。

权重进图前在 host 转 BF16→F32；F32 常驻权重共 **73,410,560 字节（70.0 MiB）**。RMSNorm 有效权重是 `(1 + w)` 的 F32（存量权重实测均值：input_layernorm 0.344、q_norm 0.427——是训练后的值，不是初始化 0；公式仍是 (1+w)，见 §0）。

## 2. 图结构（常驻版，每 seq 一个 `ResidentLayer` 实例）

M7/M8 常驻模式复用：单 backend/ctx/graph/buffer，权重 HtoD 一次，每调用只换输入 X。叶子：X (M,1024) F32；12 份权重叶（§1，(in, out) 约定，见 §7.1）；pos int32 (M,) = 0..M-1；mask F32 (M,M) host 填 0/-inf。RoPE 参数与 M8 相同（NEOX，n_dims=64，theta 1e7，scale 1/16）。

| # | 节点 | 形状（ggml ne） | 说明 |
|---|---|---|---|
| 1 | `Hn = rms_norm(B) * (1+w_in)` | `[1024, M]` | input_layernorm，F32（M6 已验证的 1d 权重广播） |
| 2–5 | `Q2/G2/K2/V2 = mul_mat(A, Hn)` | `[2048,M] / [2048,M] / [512,M] / [512,M]` | Q 与 gate 是拆开的两份权重（§1.1） |
| 6–8 | `reshape_3d` | `[256,8,M] / [256,2,M] / [256,2,M]` | M8 已验证的布局 |
| 9–10 | `Qn/Kn = rms_norm(Q3/K3) * (1+w)` | 同上 | **新**：3d 张量 × 1d 权重广播（子进程探针 §4） |
| 11–12 | `rope_ext(Qn/Kn, pos, NULL, 64, NEOX, ...)` | 同上 | 只转 Q、K；V 不转 |
| 13–15 | `permute(0,2,1,3)` | `[256,M,8] / [256,M,2] / [256,M,2]` | M8 已验证 |
| 16 | `S = mul_mat(Kp, Qp)` | `[M,M,8]` | GQA 分组广播（M8 已证实） |
| 17 | `P = soft_max_ext(S, mask, 1/16, 0.0)` | `[M,M,8]` | host 0/-inf mask（llama.cpp 式） |
| 18 | `Vt = cont(transpose(Vp))` | `[M,256,2]` | 必须 transpose **再 cont**（M8） |
| 19 | `O3 = mul_mat(Vt, P)` | `[256,M,8]` | |
| 20–21 | `permute(0,2,1,3)` → `cont_2d(2048, M)` | `[2048,M]` | 合并 heads |
| 22 | `Gs = sigmoid(G2)` | `[2048,M]` | **新**：`ggml_sigmoid`（子进程探针 §4） |
| 23 | `Og = mul(O2, Gs)` | `[2048,M]` | gate 在 o_proj **之前**乘 |
| 24 | `Ao_out = mul_mat(Ao, Og)` | `[1024,M]` | o_proj |
| 25 | `R1 = add(B, Ao_out)` | `[1024,M]` | 残差 1 |
| 26 | `H2 = rms_norm(R1) * (1+w_post)` | `[1024,M]` | post_attention_layernorm，F32 |
| 27–29 | `Gm/Um = mul_mat(A, H2)`；`Hm = swiglu_split(Gm, Um)` | `[3584,M]` | M7 已验证 |
| 30 | `Ym = mul_mat(Ad, Hm)` | `[1024,M]` | down_proj |
| 31 | `Y = add(R1, Ym)` | `[1024,M]` = numpy `(M,1024)` | 残差 2，层输出 |

每节点都查了 `supports_op`，全为 True 才跑；任一 False 会直接报错，不静默跑。没有 FLASH_ATTN，没有 F16（RMSNorm 与反向一律 F32 的老约束不变；本步是前向，但图里两个 RMSNorm 都在 F32 上）。

## 3. 输入：两档，都写清楚

对照基准是 **torch CPU 现算参考**（F32，transformers 数学逐字复现，同一份 F32 权重）。历史 `.npz` 不能当对照：那是整模型跑完的第 3 层残差，输入依赖 0–2 层的输出；单做第 3 层没有那个输入，所以以 torch CPU 为准——文档里写明这一点。

- **Tier A（主档）：随机输入**，`N(0, 0.1)`（M6/M7/M8 同口径），seed 777 连续流，seq 8/32/128。随机输入只测“图接得对不对”，不代表真实激活量级。
- **Tier B（真实量级档）：真实 token 的 embedding 输入**。`AutoTokenizer`（CPU，HF，本地目录，不联网）把一段固定英文 tokenize 成 **39 个 token**（`ids[:8]=[760, 3841, 13477, 37550, 33075, 888, 279, 15217]`），`embed_tokens.weight[ids]`（BF16→F32）当层输入，absmax 1.196e-01、rms 2.014e-02，跑 seq 8 与 32 两个前缀。**这不是真正的第 3 层输入**（真正的输入是 0–2 层的输出），只是一个真实量级的输入——用来验“真实权重 + 真实量级下图还对不对”。没有加载 P100 模型，没有 CUDA。

## 4. 正确性（F32，torch CPU 对照，容差 2e-03）

### 4.1 新节点子进程探针（先于常驻图，`LAYER_PROBE=`）

| 探针 | 结果 |
|---|---|
| `qnorm3d`：3d rms_norm × 1d 权重广播（M=8，2 heads） | max_abs **4.768e-07**（tol 1e-05），supports_op=True，通过。1d 广播可用，expanded-3d fallback 没启用 |
| `sigmoid`：`ggml_sigmoid`（8×2048） | max_abs **1.192e-07**（tol 1e-06），supports_op=True，通过 |

### 4.2 整层常驻版

| seq | 首次输入 max_abs | 换输入（同图）max_abs | 换回首次输入 diff | ref_absmax / ref_rms |
|---|---|---|---|---|
| 8 | **2.391e-04** | 2.409e-04 | 0.0（精确相同） | 0.880 / 0.180 |
| 32 | **5.070e-04** | 4.078e-04 | 0.0 | 1.227 / 0.167 |
| 128 | **7.223e-04** | 4.959e-04 | 0.0 | 1.161 / 0.151 |

- 三档全部通过（tol 2e-03），误差随 seq 缓慢增大（F32 求和顺序差，随 K 与 M 累积），仍比容差小 3–8 倍。max_rel 与 max_abs 数值相同（ref_absmax < 2 左右，clip 在 1.0 上）。
- 换输入重跑 X0 输出与首次逐元素完全相同（diff 0.0）——常驻图无残留状态。
- 显存：权重 70.0 MiB；`bind` 后 free 减少 71.3 / 75.1 MiB（seq 8/32）。seq 128 的 free_delta 只有 10.0 MiB——不是图变小了，是分配器复用了之前重建基线释放的块（§6 的分配器行为的一部分），净新增少，不代表图占 10 MiB。

### 4.3 Tier B：真实 token embedding 输入

| seq | max_abs | ref_absmax / ref_rms |
|---|---|---|
| 8（前缀） | **4.014e-04** | 2.282 / 0.159 |
| 32（前缀） | **5.260e-04** | 2.282 / 0.138 |

全部通过。真实权重 + 真实量级下图仍然是对的。

### 4.4 BF16 诊断（只作背景，不 gate ALL_PASS）

| 比较（seq 32，embedding 输入） | max_abs |
|---|---|
| torch BF16 参考 vs torch F32 参考 | 1.037e-02 |
| Vulkan F32 vs torch BF16 参考 | 1.077e-02 |

读法：F32 的 Vulkan 路径离真正的 BF16 模型约 1e-02——这个差距几乎全是 BF16 本身的舍入（BF16 参考与 F32 参考之间也是 1.037e-02），不是 Vulkan 的误差（Vulkan vs F32 参考只有 5.26e-04）。模型层做整模型等价性时，BF16 舍入是 1e-02 量级的本底，F32 路径的 5e-04 远小于它。

### 4.5 逐段对照（调试脚本 `_m9_debug.py`，seq 8，重建图逐节点）

| 段 | max_abs | 段 | max_abs |
|---|---|---|---|
| input_layernorm | 9.537e-07 | gate_sigmoid | 4.172e-07 |
| q_proj（Q 半） | 1.907e-06 | gated（O×sigmoid） | 5.869e-04 |
| gate_proj（gate 半） | 1.907e-06 | o_proj | 2.000e-04 |
| q_norm | 3.338e-06 | resid1 | 2.000e-04 |
| RoPE（Q） | 3.338e-06 | post_attention_layernorm | 1.657e-03 |
| attention 输出 O2 | 1.083e-03 | mlp_out | 1.092e-04 |
| | | **整层 Y** | **2.391e-04** |

（post_attention_layernorm 一段 1.657e-03 贴近容差但仍通过：它是 RMSNorm 对 R1 的放大——R1 的 2e-04 误差经归一化与 (1+w) 放大后落在输出量级 4.78 上，相对误差约 3.5e-04，是 F32 求和噪声逐级放大的正常形态，不是接法错误；整层输出回到 2.39e-04。）

## 5. 时延（中位数，warmup 3 + timed 10，每次调用换全新随机输入）

| seq | 常驻中位数 | min / max | 同进程重建基线（warmup 2 + timed 5） | 提速 |
|---|---|---|---|---|
| 8 | **4.58 ms** | 4.34 / 5.09 | 178.78 ms | **39.0x** |
| 32 | **7.16 ms** | 7.07 / 7.55 | 171.51 ms | **24.0x** |
| 128 | **54.44 ms**（主流程，见 §6）/ **12.62 ms**（隔离重测） | 53.14 / 55.78 | 176.10 ms | 3.2x / 14.0x |

时延拆分（中位数，warmup 3 + timed 10）：

| seq | set HtoD | compute | get DtoH | 三段和 | 传输占比 |
|---|---|---|---|---|---|
| 8 | 0.02 ms | 4.04 ms | 0.22 ms | 4.28 ms | 6% |
| 32 | 0.05 ms | 6.50 ms | 0.33 ms | 6.89 ms | 6% |
| 128 | 0.05 ms | 51.99 ms | 0.67 ms | 52.71 ms | 1% |

- 瓶颈是 compute（与 M7/M8 一致：传输只占 1–6%）；重建基线三档几乎是平的（171–179 ms），固定开销是 70 MB 权重上传 + 建图。
- seq 128 的主流程数 54.44 ms **不是**这张图的真实速度（§6）：同一张图隔离重测是 12.62 ms，与 attention-half（7.74 ms）+ MLP-half（8.60 ms）之和的量级一致。

## 6. seq 128 慢速档调查：第二张并存大图慢 4.3x（已定位，未查机制）

主流程里 seq 128 常驻 54.44 ms，但 M7（MLP 128：8.17 ms）+ M8（attention 128：6.40 ms）之和才 ~15 ms，值得查。四次探针（`_m9_half.py`、`_m9_full128.py`、`_m9_order.py`、`_m9_place.py`、`_m9_place2.py`，输出同名 `.txt`）：

| 探针 | 结果 |
|---|---|
| 半图（seq 128，常驻）：attention-half（图扩到 R1）7.74 ms；MLP-half（norm→MLP）8.60 ms | 两半都不慢；慢不在某一半里 |
| 隔离整层（seq 128，单实例新进程）：inst1 12.62 ms，inst2 12.64 ms，正确性 7.16e-04 | 整图本身不慢 |
| 顺序探针（同一进程 bind 8 → 32 → 128）：8：4.42 ms，32：7.04 ms，**128：54.70 ms**；关掉 8/32 再测 128：**仍 54.46 ms** | 慢跟 128 实例走，关掉别的图不恢复 |
| 放置探针（同一进程）：128-first 12.41 ms；**128-second 54.05 ms**；128-first 再测 12.28 ms；8-third 4.36 ms | 第一个大图快，第二个大图慢 |
| 放置探针 2：128a 12.51 ms → 关掉 → **128b 12.61 ms（快）**；再 bind 128c 与 128b 并存 → **128c 54.35 ms**，128b 仍 12.27 ms | 快位可复用：关掉第一个，下一个 bind 重新占到快位 |

结论（实测规律，机制未查）：**第一个并存的大常驻图快（~12.4 ms @128），第二个并存的大常驻图慢 ~4.3x（~54 ms @128），且慢速档在 bind 时就定下、之后关掉别的图也不恢复；关掉第一个后下一个 bind 能重新占到快位。** 小图（seq 8/32）从未出现慢速档。正确性在快慢两档下完全相同（max_abs 同在 7.2e-04 档）。

- 对 M9 结论的影响：没有。正确性三档全过；时延主流程数如实报 54.44 ms，隔离数 12.62 ms 也如实报，不只取小的。
- 对模型层的影响（重要）：**不要给 24 层各 bind 一张常驻图并全部留着**——第 2 张起就可能进慢速档。模型层的图组织要顺着这条规律设计：优先考虑单张常驻图、每层轮换权重（tensor_set 换权重，不重建图），或者先验证“多图并存”是否可接受；慢速档的底层机制（分配器/驱动放置）是模型层前要查的开放问题，与 M1 的段上限可能是同一片分配器行为。
- 另：主流程重跑一次复现完全相同（4.56 / 7.27 / 54.64 ms，ALL_PASS=True，见 `layer-forward-output-rerun.txt`），慢速档是确定性的，不是偶发抖动。

## 7. 调试过程：两次 bug，都是接法问题，都已修好并复测全过

### 7.1 权重布局 (in, out) 写反了（首跑失败 → 逐段对照定位 → 修）

首跑：常驻 seq 8 max_abs 0.88（≈ ref 量级，输出基本是错的），随后进程 abort（`ggml.c:3282 GGML_ASSERT(ggml_can_mul_mat(a, b))`）。按 §9 先对参考，不改算子：

- 根因：M6/M7/M8 的约定是权重以 **(in, out)** 交给 `mm_leaf` / 常驻叶子——叶子 `ne=[in, out]`、数据是 `W.T`。真实 safetensors 权重是 torch 的 **(out, in)**。首版把 (out, in) 的数组原样传进去，导致两处互补的错：常驻叶子 `ne=[1024, 2048]` 配 (1024, 2048) 数据——ne0 对上了所以能建图，但数据被打乱解释（输出全错）；重建路径 `mm_leaf` 里 `ne=[2048, 1024]` 对不上 `Hn` 的 ne0=1024——`ggml_can_mul_mat`（`ggml.c:3270-3277`：要求 `t0->ne[0]==t1->ne[0]` 且 ne[2]/ne[3] 可广播）直接 abort。
- 修复：`load_layer_weights` 里把全部投影权重转置成 (in, out) 再交图；torch 参考侧再转置回去。修完逐段对照 12 段全过（§4.5），整层与常驻版全过。
- 教训已写入脚本注释：`mm_leaf` 的 W 必须是 (in, out)；以后从 safetensors 拿权重先转置。

### 7.2 BF16 诊断里 RoPE 的 cos/sin 没跟 dtype 走

`_rope_torch` 里 cos/sin 是 F32，BF16 的 q 与之相乘会提升到 F32，导致后边 `matmul(attn, v_rep)` 报 `expected m1 and m2 to have the same dtype, but got: float != BFloat16`。修复：cos/sin 按 `q_t.dtype` cast（transformers 也是把 position embedding cast 到 hidden dtype）。只影响 BF16 诊断路径，F32 主路径不受影响。

### 7.3 一个调试脚本的坑（不影响主流程）

`_m9_debug.py` 第一版在一个 Graph 上调两次 `run()`——第二次 `alloc_ctx_tensors` 返回 NULL：一个 Graph 只许一次 alloc（M6/M7/M8 每次都是新 Graph）。改成每段建新 Graph。另外调试表里 Q2 节点的形状一度写成 (M, 4096)——图里的 Q2 只有 Q 半 (M, 2048)，取数越界 abort（`ggml-backend.cpp:349 tensor read out of bounds`）；改成 (M, 2048) 并补 gate 一段后全过。

## 8. 未做的事与下一步

1. **没做 F16 权重整层**：本步全 F32（权重 BF16→F32）。F16 权重 + F32 激活的整层是 M5/M7 验证过的路径组合，但整层图里的 F16 要按老规矩先放子进程探，留给模型层时决定。
2. **没做反向**：前向 only。整图 `backward_expand` 是 M10 的子进程探针。
3. **没做第 0 层 linear_attention**：DeltaNet 式线性注意力（conv1d、`A_log`、`in_proj_qkv` 等）是另一套算子，不在本步里硬上，单独立项。
4. **没做多层串联**：单层常驻已验证；24 层是复用同一模式，但**图组织必须先定**：§6 的慢速档规律要求模型层优先验证“单图轮换权重”或“每层一张图但只留一张活着”，不要默认 24 张图并存。
5. **下一步（模型层）**：第 3 层图复用到 6 个 full_attention 层（3/7/11/15/19/23，权重不同、结构相同）+ embedding/norm/lm_head 串联；先跑黄金题 abc390_b（PROGRESS.md §8，1 题优先于 5 题 pilot）。M9 不阻塞模型层，具备条件；慢速档的机制调查与图组织方案是模型层的前置问题。
