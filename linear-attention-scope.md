# Linear attention（Gated DeltaNet）实现范围摸底

日期：2026-11-26 · 主机：Windows 10, RX 590 8GB (Vulkan0) + P100 16GB
任务性质：只读调查 + 小探针。**没有写整层/整模型代码，没有跑 P100 模型，没有改任何现有代码。**
结论先行：**18 层 linear_attention 是 Gated DeltaNet（不是简化版 attention），前向在 RX 590 上可实现，而且最短的路已经探通了——ggml 自带的融合算子 `ggml_gated_delta_net` + `ggml_ssm_conv` 在 Vulkan 上直接可用，小探针与 torch 递推参考对到 1e-08 量级。真正的缺口在反向：这两个融合算子（以及 chunkwise 分解要用的 CUMSUM / SOLVE_TRI）都不在 `ggml_compute_backward` 的 case 列表里，整图 backward_expand 会 abort；唯一能走通整图反向的拼法是逐 token 递推分解（只用有反向 case 的基础算子）。**

## 0. 方法：先对三份参考（PROGRESS.md §9）

| 参考 | 读了什么（实际文件，以行为准） | 用来定什么 |
|---|---|---|
| ① transformers（CUDA 通路 / HF Python） | `.venv/.../transformers/models/qwen3_5/modeling_qwen3_5.py`：`Qwen3_5RMSNormGated`（:204-220）、`torch_chunk_gated_delta_rule`（:287-425）、`torch_recurrent_gated_delta_rule`（:429-493）、`Qwen3_5GatedDeltaNet`（:500-656）、`Qwen3_5DecoderLayer`（:855-909）；`models/Qwen3.5-0.8B/config.json` 的 `text_config` | 算法名、公式、权重名与形状、state/递推方式、chunkwise 与否 |
| ② llama.cpp Qwen 模型代码（C++） | `llama.cpp/src/models/qwen35.cpp`（`build_layer_attn_linear` :339、`build_qkvz` :231、`build_norm_gated` :247）、`src/models/delta-net-base.cpp`（chunking :16、autoregressive :289、fused :373、dispatch :425、`build_conv_state` :449、`build_recurrent_attn` :527）、`src/llama-context.cpp`（fused 默认开 :232-233）、`conversion\qwen.py`（`modify_tensors` 的 A_log / norm 分支） | 图接法：投影→conv→L2-norm→GDN→门控 norm→out_proj；三条 GDN 路径的取舍 |
| ③ ggml 算子与 Vulkan 后端 | `llama.cpp/ggml/include/ggml.h`（GDN 声明 :2590、SSM_CONV :2462、L2_NORM :1407、SOLVE_TRI :2569）、`ggml/src/ggml.c`（ssm_conv 构造 :5585、GDN 构造 :6292、backward switch :6651 起）、`ggml/src/ggml-cpu\ops.cpp`（ssm_conv :9562、GDN :10751）、`ggml/src/ggml-vulkan\ggml-vulkan.cpp`（pipeline :1070-1075、GDN 分发 :11677、supports_op GDN :18539 / SSM_CONV :18590 / L2 :18385 / CUMSUM :18487 / SOLVE_TRI :18494、GDN 实现 :12752） | 哪些算子现成、Vulkan 支不支持、反向有没有 case |

三份参考在所有关键点上互相印证（§4），没有对不上的地方，只发现两处实现时必须注意的陷阱（state 转置、门控 norm 不用 +1），见 §4.3。

## 1. 算法：Gated DeltaNet（门控 Delta 规则），不是普通线性注意力

- **算法名**：Gated DeltaNet。transformers 侧类名 `Qwen3_5GatedDeltaNet`（modeling :500），llama.cpp 侧注释 "Linear attention (gated delta net)"（qwen35.cpp :8），ggml 算子名 `GGML_OP_GATED_DELTA_NET`（ggml.h :572）。
- **真实配置**（`config.json` 的 `text_config`，实测）：`linear_key_head_dim=128`、`linear_value_head_dim=128`、`linear_num_key_heads=16`、`linear_num_value_heads=16`、`linear_conv_kernel_dim=4`。由此 `key_dim = 128×16 = 2048`、`value_dim = 128×16 = 2048`、`conv_dim = 2048×2 + 2048 = 6144`。`head_dim=256` / `num_attention_heads=8` / `num_key_value_heads=2` 是 full_attention 层的参数，与本层无关。
- **递推形式（每 token 一步，transformers :429-493，llama.cpp delta-net-base.cpp :289-371）**：每 head 维护一个固定大小的循环 state `S ∈ R^{128×128}`（k 维 × v 维），初值 0：
  - 衰减：`S ← S · exp(g_t)`，其中 `g_t ≤ 0` 是每 token 每 head 的 log 衰减；
  - 读旧预测：`kv_mem = S^T k_t`（`S` 与当前 key 的乘积，即旧 state 对当前 value 的预测）；
  - Delta 修正（这就是 "delta" 的含义）：`δ = (v_t − kv_mem) · β_t`，只把**预测误差**写进 state，`β_t ∈ (0,1)` 是每 token 的学习率；
  - 写 state：`S ← S + k_t ⊗ δ`（外积）；
  - 输出：`o_t = S^T q_t`（用更新后的 state 读）。
  - 另有两处归一化：q、k 先做 **L2-norm**（每 head 128 维，`l2norm` :280-283，eps 1e-6；transformers 里 `use_qk_l2norm_in_kernel=True`，llama.cpp 里是单独的 `ggml_l2_norm` 节点），q 再乘 `1/√128`（chunkwise 路径显式 `ggml_scale`，融合算子内部自带，见 §6）。
- **Chunkwise 并行形式（transformers :287-425，chunk_size=64；llama.cpp :16-287，`CS=64`）**：把序列切成 64-token 的块。块内用 QK 点积 + UT（上三角）变换把 64 步 delta 更新凝成几次 matmul（`torch.linalg.solve_triangular` / ggml `ggml_solve_tri` 解下三角系统），块间用 state 串行扫描：`S ← S·chunk_decay + K^T V_new`。两种形式数学等价（chunkwise 是递推的并行重排），transformers 在 prefill（seq>1）用 chunkwise、单 token decode 用 recurrent；llama.cpp 默认两个方向都用融合算子（见 §5）。
- **没有的东西（与 full_attention 的根本区别）**：**没有 RoPE**（`DecoderLayer.forward` 不给 linear_attn 传 position_embeddings，:855-909）、**没有 q_norm/k_norm**（取而代之的是 QK L2-norm）、**没有 softmax、没有 causal mask、没有 KV cache**（因果性由递推本身保证）、**没有 repeat_kv**（16 个 k head 对 16 个 v head，`num_k_heads == num_v_heads`，repeat 是 no-op；llama.cpp 的 `repeat_4d` 分支在相等时跳过，qwen35.cpp :441）。

## 2. 第 0 层权重表（safetensors 实测）与第 3 层对比

来源：`llm-info-geometry/models/Qwen3.5-0.8B\model.safetensors-00001-of-00001.safetensors`（1,746,942,600 字节），只读 key 与形状（`safe_open` + `get_slice().get_shape()`，未加载张量）。前缀 `model.language_model.layers.{0,3}.`。

### 2.1 第 0 层（linear_attention）：14 个 key

| 权重 | 形状（torch (out, in)） | 元素数 | 作用 |
|---|---|---|---|
| `linear_attn.in_proj_qkv.weight` | (6144, 1024) | 6,291,456 | 联合投影：Q(2048) + K(2048) + V(2048)，见 §3 |
| `linear_attn.in_proj_z.weight` | (2048, 1024) | 2,097,152 | 门控 z 投影（value_dim 维） |
| `linear_attn.in_proj_a.weight` | (16, 1024) | 16,384 | 衰减 a 投影（每 v head 1 维） |
| `linear_attn.in_proj_b.weight` | (16, 1024) | 16,384 | 学习率 b 投影（每 v head 1 维） |
| `linear_attn.conv1d.weight` | (6144, 1, 4) | 24,576 | 逐通道因果卷积，核 4，6144 通道 |
| `linear_attn.A_log` | (16,) | 16 | log 衰减基数（每 v head） |
| `linear_attn.dt_bias` | (16,) | 16 | a 的偏置 |
| `linear_attn.norm.weight` | (128,) | 128 | 门控 norm 权重（每 head_v_dim） |
| `linear_attn.out_proj.weight` | (1024, 2048) | 2,097,152 | 输出投影（value_dim → hidden） |
| `input_layernorm.weight` | (1024,) | 1,024 | 与第 3 层相同 |
| `post_attention_layernorm.weight` | (1024,) | 1,024 | 与第 3 层相同 |
| `mlp.gate_proj.weight` | (3584, 1024) | 3,670,016 | 与第 3 层相同 |
| `mlp.up_proj.weight` | (3584, 1024) | 3,670,016 | 与第 3 层相同 |
| `mlp.down_proj.weight` | (1024, 3584) | 3,670,016 | 与第 3 层相同 |

linear_attn 部分合计 **10,543,264 元素**（BF16 21,086,528 字节 ≈ 20.1 MiB；F32 42,173,056 字节 ≈ 40.2 MiB）。整层合计 21,555,360 元素（BF16 ≈ 43.1 MB；F32 ≈ 86.2 MB）。

### 2.2 第 3 层（full_attention）：11 个 key（M9 已核实，见 layer-forward.md §1）

| 权重 | 形状 | 元素数 |
|---|---|---|
| `self_attn.q_proj.weight` | (4096, 1024) | 4,194,304 |
| `self_attn.k_proj.weight` | (512, 1024) | 524,288 |
| `self_attn.v_proj.weight` | (512, 1024) | 524,288 |
| `self_attn.o_proj.weight` | (1024, 2048) | 2,097,152 |
| `self_attn.q_norm.weight` | (256,) | 256 |
| `self_attn.k_norm.weight` | (256,) | 256 |

self_attn 部分合计 **7,340,544 元素**（BF16 14,681,088 字节 ≈ 14.0 MiB；F32 29,362,176 字节 ≈ 28.0 MiB）。整层合计 18,352,640 元素，F32 73,410,560 字节——与 M9 实测的 73,410,560 字节**精确一致**，交叉验证了本节的计数方法。

### 2.3 逐项对比（只看 attention 部分，其余相同）

| 维度 | 第 0 层 linear_attention | 第 3 层 full_attention |
|---|---|---|
| 多出来的 | `in_proj_qkv`、`in_proj_z`、`in_proj_a`、`in_proj_b`、`conv1d`、`A_log`、`dt_bias`、`norm`（8 个） | — |
| 少掉的 | — | `q_proj`、`k_proj`、`v_proj`、`o_proj`、`q_norm`、`k_norm`（6 个） |
| 同名 | `input_layernorm`、`post_attention_layernorm`、MLP 三件（形状全同） | 同左 |
| 同名不同形 | 无（attention 权重全部改名；`out_proj` 虽然名字与 `o_proj` 相近，但是**不同 key**：`linear_attn.out_proj` (1024, 2048) vs `self_attn.o_proj` (1024, 2048)——形状碰巧相同，含义也都是 value_dim→hidden，但权重不同、key 不同） | 同左 |
| 注意力部分元素数 | 10,543,264（约为 full 层的 **1.44×**） | 7,340,544 |
| 全模型占比 | 18 层 linear_attn 合计 189,778,752 元素 ≈ 380 MB BF16，约占 0.8B 模型（1,746,942,600 字节 ≈ 873M 元素）的 **21.7%** | 6 层 full_attn 合计 44,043,264 元素 |

## 3. 线性注意力层的前向数据流

以 `x`（层输入，`(T, 1024)`）为起点，transformers `Qwen3_5GatedDeltaNet.forward`（:547-656）与 llama.cpp `build_layer_attn_linear`（qwen35.cpp :339-471）完全一致：

```
1. h = RMSNorm(x) * (1 + w_in)              # input_layernorm，零中心化（同 M9）
2. mixed_qkv = h @ W_qkv^T                  # (T, 6144) = [Q 2048 | K 2048 | V 2048]，连续三段切分
   z         = h @ W_z^T                    # (T, 2048)，门控
   a         = h @ W_a^T                    # (T, 16)，衰减
   b         = h @ W_b^T                    # (T, 16)，学习率
3. mixed_qkv --(转置为 (6144, T)，前补 3 个历史 token，prefill 时为 0)-->
   conv = SSM_CONV(mixed_qkv, conv1d.weight) # 逐通道因果卷积，核 4；输出 (6144, T)
   conv = SiLU(conv)                          # transformers 里 activation="silu"（:587-591）
   再切回 [Q | K | V]，各 reshape 为 (T, 16, 128)
4. g    = -exp(A_log) * softplus(a + dt_bias) # (T, 16)，每 token 每 head 的 log 衰减，≤ 0
   beta = sigmoid(b)                          # (T, 16)
5. q, k = L2-norm(q), L2-norm(k)              # 每 head 128 维，eps 1e-6；无 RoPE、无 QK-norm
   q   *= 1/sqrt(128)                         # chunkwise 路径显式做；融合算子内部做（§6）
6. core, S_new = GatedDeltaNet(q, k, v, g, beta, S0=0)
   # 递推（§1）或 chunkwise（chunk=64）；S0 在 prefill 时为 0
   # S: 每 head (128, 128)，F32，1 MiB/层；输出 core: (T, 16, 128)
7. out = RMSNormGated(core, z)               # 每 head：RMSNorm(core, w=norm.weight) * SiLU(z)
   # 注意：这里的 norm 权重是原样乘，没有 (1+w)（见 §4.3）
8. y = out @ W_out^T                          # (T, 1024)，out_proj
9. 层输出 = x + y                             # 残差 1；之后是 post_attention_layernorm + MLP + 残差 2，与 full 层完全相同
```

ggml 节点映射（照抄 llama.cpp 的接法，不改 llama.cpp 本身）：`mul_mat` ×6（qkv / z / a / b / out + 1 个在 norm 里没有）、`ggml_ssm_conv` + `ggml_silu`（conv；Vulkan 另有 conv+silu 融合变体，见 §5）、`view_4d` 切 Q/K/V、`ggml_l2_norm` ×2、`ggml_softplus` + `ggml_add`（dt_bias）+ `ggml_mul` + `ggml_exp`（gate）、`ggml_sigmoid`（beta）、`ggml_gated_delta_net`（核心，K=1）、`ggml_rms_norm` + `ggml_mul` + `ggml_silu`（门控 norm）、`ggml_add`（残差）。另有 **state 必须跨调用保存**：prefill 时 S0=0；decode 时 S（1 MiB/层）与 conv 历史（3×6144，72 KiB/层）是层的状态输入，GDN 输出里自带新 state（见 §6 的输出布局），要写回叶子（llama.cpp 是用 `ggml_cpy` 写回 recurrent cache 的，`build_recurrent_attn` :527 起；`build_conv_state` 同理）。

## 4. 三份参考对照

### 4.1 对照表

| 维度 | transformers（①，以它为准） | llama.cpp（②） | ggml / Vulkan（③） | 是否一致 |
|---|---|---|---|---|
| 算法 | Gated DeltaNet，chunk(64)/recurrent 双实现 | Gated DeltaNet，fused/chunking/autoregressive 三实现，默认 fused | `GGML_OP_GATED_DELTA_NET` 融合算子 + `GGML_OP_SSM_CONV` | ✅ |
| QKV 切分 | `torch.split(mixed_qkv, [2048, 2048, 2048])`（:600-608） | `view_4d` 偏移 0 / 2048 / 4096（qwen35.cpp :408-424） | —（view 算子） | ✅ |
| conv | `causal_conv1d_fn`，左 pad 3，SiLU（:587-591） | `build_conv_state` 前补 3 token + `ggml_ssm_conv` + `ggml_silu` | `ggml_ssm_conv`（ggml.c :5585），Vulkan F32 pipeline | ✅ |
| gate g | `-A_log.exp() * softplus(a + dt_bias)`（:616） | `softplus(alpha + ssm_dt) * ssm_a`，注释写明 `ssm_a = -A_log.exp()`（qwen35.cpp :377） | 基础算子拼 | ✅（ssm_a 映射见 §4.3） |
| beta | `sigmoid(b)`（:614） | `ggml_sigmoid(beta)`（:366-368） | `ggml_sigmoid`（M9 已验证） | ✅ |
| QK 归一化 | chunk/recurrent 内 `l2norm`（eps 1e-6）+ q `×1/√128` | `ggml_l2_norm(q/k, eps)`，q 缩放在 GDN 内 | `ggml_l2_norm`（Vulkan F32）；GDN 内置 `1/√S_v` | ✅（缩放只做一次，见 §6） |
| state | `[B, H, 128, 128]`，初值 0 | `[128, 128, 16]`，初值 0 | GDN 输出后附 K 个 state 快照 | ✅（轴顺序见 §4.3） |
| 输出门控 | `RMSNormGated(core, z)`：norm 后 `× SiLU(z)`（:204-220） | `build_norm_gated`：RMSNorm 后 `× SiLU(z)`（:247-255） | rms_norm + mul + silu | ✅ |
| 层结构 | input_norm → linear_attn → 残差 → post_norm → MLP → 残差（:855-909） | 同（qwen35.cpp :164-195） | — | ✅ |
| RoPE / q_norm / softmax / mask | 全部没有 | 全部没有 | — | ✅ |

### 4.2 权重名映射（HF safetensors → llama.cpp GGUF）

| HF（本任务直接用） | GGUF（llama.cpp） | 备注 |
|---|---|---|
| `linear_attn.in_proj_qkv.weight` | `blk.i.attn_qkv.weight`（`wqkv`） | 形状 (6144, 1024) → GGUF 记为 `{n_embd, key_dim*2+value_dim}` |
| `linear_attn.in_proj_z.weight` | `blk.i.attn_gate.weight`（`wqkv_gate`） | (2048, 1024) |
| `linear_attn.in_proj_a.weight` | `blk.i.ssm_alpha.weight` | (16, 1024) |
| `linear_attn.in_proj_b.weight` | `blk.i.ssm_beta.weight` | (16, 1024) |
| `linear_attn.conv1d.weight` | `blk.i.ssm_conv1d.weight` | HF (6144, 1, 4)；GGUF 转换时 squeeze 成 (6144, 4) |
| `linear_attn.A_log` | `blk.i.ssm_a` | **转换时取 `-exp(A_log)`**（conversion/qwen.py `modify_tensors`，实测代码行） |
| `linear_attn.dt_bias` | `blk.i.ssm_dt`（改名 `dt_proj.bias`） | 值不变 |
| `linear_attn.norm.weight` | `blk.i.ssm_norm.weight` | (128,) |
| `linear_attn.out_proj.weight` | `blk.i.ssm_out.weight` | (1024, 2048) |

### 4.3 两处陷阱（已核实，实施时不要踩）

1. **State 的轴是转置的**（探针证实，§6）：ggml GDN 的 state 张量 `ne=[128, 128, 16]` 里，**ne0 是 v 维、ne1 是 k 维**，与 torch 的 `S[h, k, v]` 转置。读/写 state 时必须把最后两轴对调；形状上 (128, 128) 对称，看不出来，只能靠数值对（探针：按原样比 max_abs 0.42–0.54，转置后比 8.9e-08 / 1.6e-07）。
2. **门控 norm 不用 (1+w)**：`Qwen3_5RMSNormGated` 是 `weight * normalized`（:217），没有 `+1`；conversion/qwen.py 也明确把 `linear_attn.norm.weight` 排除在 `+1` 之外（`not name.endswith("linear_attn.norm.weight")`）。input/post norm 仍是 `(1+w)`（M9 结论不变）。两者不要混。
3. 其余已排除的疑点（写清楚，免得以后再查）：`in_proj_a/b`、`A_log`、`dt_bias` 的行顺序在转换时有个 `_reorder_v_heads`，但 0.8B 上 `num_k_heads == num_v_heads == 16`（`num_v_per_k = 1`），重排是恒等；qkv 三段是连续切分（两份参考一致），conv 通道顺序也是 `[q|k|v]` 连续块；`A_log` 映射已由转换代码证实（`-exp`）。

## 5. 三种实现路径评估

### 路径 (a) 用现成融合算子：`ggml_gated_delta_net` + `ggml_ssm_conv`（+ `ggml_l2_norm`）

- **结论：前向能；反向不能走整图 backward_expand。**
- **依据（grep + 探针，双重证据）**：
  - ggml 有现成算子：`ggml_gated_delta_net`（ggml.h :2590，ggml.c :6292）、`ggml_ssm_conv`（ggml.h :2462，ggml.c :5585）、`ggml_l2_norm`（ggml.h :1407）。CPU 实现都在 `ggml-cpu/ops.cpp`（GDN :10751、ssm_conv :9562）。
  - Vulkan 有现成 pipeline：`pipeline_gated_delta_net[4][2]`（d16/d32/d64/d128 × 标量/KDA 两档，ggml-vulkan.cpp :5841-5844）、`pipeline_ssm_conv_f32`（:5912，另有 silu / bias+silu 融合变体）、`pipeline_l2_norm_f32`（:5511）、`pipeline_softplus`（:5666）。分发在 :11677（GDN）、:11702（SSM_CONV）。
  - `supports_op` 条件（ggml-vulkan.cpp :18539 / :18590 / :18385）：GDN 要求 **S_v ∈ {16, 32, 64, 128} 且 6 个输入全 F32、输出 F32**——0.8B 的 S_v=128 正好命中 d128 档；SSM_CONV 要求 src0 F32；L2_NORM 要求全 F32。**线性核心只能走 F32**（与 RMSNorm 的 F32 约束同类；投影权重仍可按 M5 模式走 F16 权重 + F32 激活）。
  - 小探针（§6）：GDN、SSM_CONV、L2_NORM 三个节点在 RX 590 上 `supports_op=True`，数值对到 1e-08 量级。
  - llama.cpp 默认就是这条路：`llama-context.cpp:232-233` 把 `fused_gdn_ar` / `fused_gdn_ch` 默认设 true，`build_delta_net`（delta-net-base.cpp :425-447）在 seq==1 与 seq>1 时都优先走 `build_delta_net_fused`（即一个 `ggml_gated_delta_net` 节点，K=1）。
- **规模估计**：整层约 **25 个节点**（与 M9 的 31 节点 full 层同量级）；核心是 1 个融合节点（T=128 实测 compute 1.95 ms，warm；首调用 30.76 ms 是 shader 编译）；state 叶子 1 MiB/层 + conv 历史 72 KiB/层。18 层 F32 权重常驻约 759 MB。加上 6 层 full 层 F32（约 440 MB）与 tied embedding（F32 约 1.0 GB），常驻总量约 2.2 GB，加上 state 与激活仍在 7367 MiB 空闲内，够用；但仍要按 M9 的单图轮换权重组织，不要 24 张大图并存（慢速档规律，PROGRESS.md §3-14）。
- **反向缺口**：`ggml_compute_backward`（ggml.c :6651 起）的 case 列表里**没有** `GATED_DELTA_NET`、`SSM_CONV`、`SSM_SCAN`、`L2_NORM`（已逐行列出全部 `case GGML_OP` 核实），default 是 `GGML_ABORT("... unsupported ggml op for backward pass ...")`（同文件内已核实）。所以含 GDN 节点的图做 `ggml_build_backward_expand` 会在该节点 abort——与 M2 的 FLASH_ATTN 缺失是同一类问题。反向要另想办法（见 §9）：要么手写 `*_BACK` 算子（新 Vulkan shader + CPU 实现 + backward switch 入口，GDN 反向约等于正向 chunkwise 伴随，估计 500–1000 行新代码 + 测试），要么在 torch 侧用 custom_op 写显式 backward（M4 模式：前向 Vulkan、反向 torch 公式，估计 200–400 行）。

### 路径 (b) 分解式 chunkwise：只用已有 ggml 基础算子拼（照抄 llama.cpp `build_delta_net_chunking`）

- **结论：前向能（有保留）；反向同样不能走整图 backward_expand；且没有比 (a) 好的理由。**
- **分解式**（delta-net-base.cpp :16-287，CS=64，T=128 → 2 个 chunk；transformers :287-425 是同一数学的 torch 版）：
  - `q *= 1/√128`（`ggml_scale`）；`v_b = v*β`、`k_b = k*β`（`ggml_mul`）；
  - `g_cs = cumsum(g)`（`ggml_cumsum`，Vulkan 要求 subgroup 算术 + full support，:18487——RX 590 上要实测，不保证）；
  - `decay_mask = exp(tri(sub(g_cs_j, g_cs_i)))`（`ggml_sub` / `ggml_tri` / `ggml_exp` / `ggml_repeat_4d`）；
  - `kb = mul_mat(k, k_b) * decay_mask`、`kq = mul_mat(k, q) * decay_mask`；`attn = solve_tri(I + tril(kb), -tril(kb)) + I`（`ggml_solve_tri`：Vulkan 要求 K ≤ workgroup size 且共享内存够，:18494；此处 N=64、K=128，`(64+128)*4 = 768 B`，batch_N = 32768/768 = 42 > 0，通过）；
  - 块内输出 `v_new = mul_mat(v_b^T, attn)`，块间 state 扫描（每 chunk 约 7 个节点：`v_t_p = mul_mat(k_cd, S)`、`v_t_new = v_t - v_t_p`、`v_attn = mul_mat(v_t_new, kq)`、`attn_inter = mul_mat(S, q_g_exp)`、`o_ch = attn_inter + v_attn`、`kgv = mul_mat(kg_t, v_t_new)`、`S = S * g_last + kgv`），用 `ggml_set_inplace` 把各 chunk 输出写回同一张量。
- **规模估计**：每层约 **65–75 个节点**（setup 约 25 个 + 每 chunk 约 7 个 ×2 + 外围投影/conv/norm 约 20 个），是 (a) 的约 3 倍；中间张量 `decay_mask`、`kb/kq`（每 chunk 64×64×16 head，F32 约 256 KiB/个）与 UT 系统，显存与调度开销都大于 (a)。每 token 步的图规模：chunkwise 没有“每 token 一步”的概念，是一次性处理 64-token 块；等价的逐 token 成本见 §7。
- **保留与风险**：① `ggml_set_inplace` 改写 `v` 张量（:262），与 backward 的 inplace 限制（`ggml_compute_backward` 里的 `GGML_ASSERT(!node->view_src || ...)`）有冲突风险；② `ggml_pad`（T 补齐到 64 倍数）也没有 backward case；③ 即使前向全通，**CUMSUM / SOLVE_TRI / TRI / PAD 同样不在 backward switch 里**，反向一样 abort。所以 (b) 只在 (a) 的融合 shader 出问题时当作前向 fallback，没有反向优势。

### 路径 (c) llama.cpp 已有实现：直接复用其接法（不改 llama.cpp 本身）

- **结论：能复用，而且 (a)(b) 本来就是它的两种实现；但 (c) 不是第三条独立的实现路，而是 (a)(b) 的出处与对照。**
- **依据**：`llama.cpp/src/models/qwen35.cpp` 的 `build_layer_attn_linear`（:339-471）+ `build_qkvz`（:231-245）+ `build_norm_gated`（:247-255），以及 `src/models/delta-net-base.cpp` 的三条 GDN 路径（fused :373、autoregressive :289、chunking :16）+ `build_conv_state`（:449），是一份**完整、可运行**的 Qwen3.5 线性层实现（llama.cpp 能跑 Qwen3.5 模型）。我们的 ctypes 图只要照抄它的节点连接方式（本文件 §3 就是按它写的），逐个调用同一个 ggml 构造器，就能得到同一张图——不需要改 llama.cpp 的任何代码，也不需要重新发明接法。
- **另外两个可复用的东西**：① `conversion/qwen.py` 的 `modify_tensors` 是 HF→GGUF 的权重映射权威（A_log、norm +1 例外、conv squeeze 都已核对，§4.2/§4.3）；② llama.cpp 本身（`hidden-dump` / `llama-cli` 子进程）可以当**前向验证 oracles**：对同一组输入，拿 llama.cpp 的线性层输出与我们的 Vulkan 图逐项对照（M9 对 torch 的做法的另一路对照）。但它不能替代 torch-Vulkan 实现：llama.cpp 的图没有 torch autograd，项目目标（torch 侧反向）仍要我们自己做。
- **规模估计**：复用接法的成本是读代码 + 对照（本次已做完）；若把 `build_delta_net_chunking` 逐节点翻译成 ctypes，约 60–80 行建图代码；翻译 `build_delta_net_autoregressive` 约 15–20 行（见下）。

### 路径 (b2)——补充：逐 token 递推分解（llama.cpp `build_delta_net_autoregressive`，:289-371）

- 这是 (b) 的一个子变体，单列出来是因为它在**反向**上有独特地位：每 token 只用 `ggml_exp / ggml_mul / ggml_sum_rows / ggml_sub / ggml_transpose / ggml_repeat / ggml_add / ggml_scale`——**这些算子全部在 backward switch 里有 case**（§5(a) 的反向缺口列表中没有它们）。再把 `ggml_l2_norm` 换成手动公式 `x * rsqrt(sum(x²)+eps)`（`ggml_mul / ggml_sum_rows / ggml_sqrt / ggml_div`，也全有 case）、把 `ggml_ssm_conv` 换成 4 个 tap 的移位切片求和（`ggml_view + ggml_mul + ggml_add`），则**整条线性核心可以在不写新算子的前提下走通 `ggml_build_backward_expand`**（仍需 M10 式子进程探针实证，不是只凭 case 列表断言）。
- **代价**：prefill 不能一图完成——T=128 要展开 128 步 × 约 10 节点 ≈ 1280 个节点的一张图，或 128 次单 token 图调用（state 靠叶子读写传递）。decode（T=1）则天然就是这张 10 节点小图，是生成阶段本来就要用的形态。所以 (b2) 是 **decode 与反向的主力候选**，prefill 是否用它要实测 launch 开销后再定。

## 6. 小探针（实测，随机小张量，未加载模型）

脚本：`_la_gdn_probe.py`，输出：`_la_gdn_probe_output.txt`。环境：`llm-info-geometry/.venv` 的 Python + torch（CPU 参考），DLL 来自 `llama.cpp/build\bin`，设备 RX 590（`free=7367.3 MiB`）。参考实现是 transformers `torch_recurrent_gated_delta_rule`（:429-493）的逐字数学（numpy F32），q/k 事先 L2-norm（融合算子本身不做 norm，见 §4.1）。

| 探针 | 内容 | supports_op | 结果（max_abs） | 时延 |
|---|---|---|---|---|
| P1 | `ggml_gated_delta_net`，K=1，S=128，H=16，T=8，零初态 | True | 输出 **3.725e-09**；state 转置后 **8.941e-08**（按原样比 0.4241，见 §4.3） | 3.83 ms（首调用 30.76 ms，shader 编译） |
| P1 | 同上，T=128 | True | 输出 **1.490e-08**；state 转置后 **1.639e-07** | **1.95 ms** |
| P2 | `ggml_ssm_conv`，d_conv=4，d_inner=6144，T=8（前补 3 个 0）vs torch 分组 conv1d | True | **7.451e-09** | 26.18 ms（与 P3 同图首调用，含编译） |
| P3 | `ggml_l2_norm`，eps 1e-6，(T=8, H=16, S=128) | True | **5.960e-08** | 同上图 |

- 导出检查：`ggml_gated_delta_net` / `ggml_ssm_conv` / `ggml_l2_norm` / `ggml_solve_tri` / `ggml_cumsum` 在 `ggml-base.dll` 里全部能解析（`ctypes` 取属性成功，否则会报 `AttributeError`）。
- 三个探针的误差都在 1e-07～1e-08 量级（参考输出量级约 0.02–0.14），远小于 M6–M9 用的 2e-03 容差——融合算子的数值与 torch 递推参考**基本精确一致**，不是近似。
- 另已核实（ggml-cpu `ops.cpp:10822` 与 Vulkan `ggml-vulkan.cpp:12752` 的 push 常量）：GDN 内部自带 `scale = 1/√S_v`，调用方**不要**再对 q 预缩放（chunkwise 路径才显式 scale，两条路不要混用）。
- 输出布局（ggml.c :6292-6338）：GDN 返回一张扁平 2D 张量 `ne=[S_v·H, T·n_seqs + K·S_v·n_seqs]`，前 `S_v·H·T` 个元素是输出（view 成 `[S_v, H, T]`），其后是 K 个 state 快照（slot 0 = 最终 state）。探针按此布局取数并通过。

## 7. 计算量与图规模估计（seq 128 prefill，batch 1，单层；粗估，标明方法）

| 项 | 线性层（本任务） | full 层（M9，第 3 层，供对比） |
|---|---|---|
| 投影 FLOPs | in_proj_qkv 1.61G + in_proj_z 0.54G + a/b 0.01G + out_proj 0.54G ≈ **2.69 GFLOP** | q/k/v/o ≈ 1.88 GFLOP |
| 核心 FLOPs | GDN 递推：每 token-head 3×128×128 MAC ≈ 0.40 GFLOP；chunkwise 同量级，约 0.5–1.0 GFLOP | QK^T + PV ≈ 0.13 GFLOP |
| conv | 6.3 MFLOP，可忽略 | — |
| 合计/层 | **≈ 3.1–3.7 GFLOP** | ≈ 2.0 GFLOP |
| 节点数/层 | (a) 融合 ≈ 25；(b) chunkwise ≈ 65–75；(b2) 递推展开 ≈ 1280（或 128 次 × 10 节点调用） | M9 实测 31 |
| state/层 | 递推 state 1 MiB + conv 历史 72 KiB（与 seq 无关） | KV cache 随 seq 增长（T=128 时 K/V 各 128×2×256×4B = 256 KiB） |
| 全模型 prefill（seq 128） | 18 层 × 3.4G ≈ 61 GFLOP + 6 层 × 2.0G ≈ 12 GFLOP ≈ **73 GFLOP** | — |
| decode（每 token） | 线性层 ≈ 22.6 MFLOP/层 ×18 ≈ 0.41 GFLOP；全模型约 **0.5 GFLOP/token**（投影主导） | — |

- 规模感：按 M9 隔离实测（full 层 seq 128 约 12.6 ms / 2.0 GFLOP），线性层 prefill 约 **10–20 ms/层**，18 层约 **0.2–0.4 s**；decode 每 token 的图以 1-token (b2) 小图计，另有 launch 开销，待实测。这都是**估计**，不是实测，实施时以单层实测（照 M9 的方法）为准。
- 交叉点：full 层的 attention 是 O(T²)，线性层核心是 O(T)；T≈300–500 以上线性层在 FLOPs 上反超 full 层（T=1024 时 full 层 attention 约 8.6 GFLOP，线性核心约 3.2 GFLOP）。黄金题 prefill 约 257 token，两者接近，线性层略贵但无 KV 增长。

## 8. 有没有更简单的等价实现？

**没有可以退化的等价实现。** 逐项核查过：

- **不能跳过这 18 层**：它们占模型 21.7% 的参数（§2.3），每层都有独立权重；跳过等于换模型，黄金题的输出会对不上。
- **不能用 full_attention 的图代替**：权重名、形状、算子（RoPE/softmax/mask vs 递推/conv/门控）全都不一样，没有可复用的子图，只有外围（input/post norm、MLP、残差）相同。
- **不能把递推约化成 attention**：Delta 规则的 state 更新（`S += k⊗(v − S^T k)·β`）不是 softmax attention 的特例；chunkwise 是同一递推的并行写法，不是近似。
- **真正的简化只存在于使用模式上，不是算法上**：① prefill 时初态与 conv 历史都是 0，不用加载旧 state；② decode（T=1）时 chunkwise 退化成 10 节点的小递推图（b2），比 prefill 的 chunkwise 简单得多；③ 线性层没有 KV cache，decode 的 state 固定 1 MiB/层，内存上比 full 层简单。但这些都不减少算法本身的工作量。
- **一条备选退路（不是等价实现）**：如果 Vulkan 侧一时做不出来，18 层线性层可以先放 torch CPU 上跑（transformers 的 chunk/recurrent 实现直接可用），6 层 full 层留在 Vulkan 上，层间只传 `(T, 1024)` 的 F32 激活（每边界约 0.5–1 MB）。代价是整模型不再是纯 Vulkan、前向/反向跨设备，且 CPU 上 chunkwise 的速度未经实测（估计每层数十 ms）。这只是 fallback，不推荐当主线。

## 9. 推荐顺序与待核实清单

**推荐顺序**：

1. **(a) 融合算子做前向**（最先）：按 §3 建一张约 25 节点的图，用第 0 层真实权重跑单层前向，对 torch CPU 参考（照 M9 的方法：随机输入 + 真实 embedding 输入，容差 2e-03）。预期一次通过——探针已证明核心算子数值精确，剩余风险只在接法（§4.3 的两处陷阱 + conv 通道顺序）。
2. **(b2) 逐 token 递推图做 decode + 反向探针**（其次）：先做 T=1 的小图（生成阶段本来就要），再在子进程里探 `ggml_build_backward_expand` 是否如预测那样走通（M10 的探针应覆盖它；预测：(a) 的图在 GDN 节点 abort，(b2) 的图能走通——若预测错了，以实测为准）。
3. **(b) chunkwise 分解**（最后，只当 fallback）：仅在 (a) 在真实权重上出问题（例如 T=257 非 64 倍数、或 BF16 量级下的数值问题）时启用；不要先投。
4. **反向方案决策**（在 1–2 之后）：若 (b2) 走通整图反向，prefill 可用 (a) 前向 + (b2) 反向的混合组织（前向图与反向图不必是同一张图，M4 的 custom_op 模式就是前向 Vulkan、反向另写）；若 (b2) 也走不通，再评估手写 `GDN_BACK`（大）或 torch 侧显式 backward（中）。

**待核实清单**（实施时逐项打勾，不要凭印象）：

- [ ] T=257（黄金题长度，非 64 倍数）下融合 GDN 的行为（chunkwise 要 pad，融合不应该要，实测确认）。
- [ ] `ggml_add` 对 dt_bias (16,) 向 alpha (T, 16) 的广播是否如预期（或改用展开后的叶子）。
- [ ] conv 通道顺序 `[q|k|v]` 与 qkv 切分的对应关系，用第 0 层真实权重对 torch 验证（两份参考一致，但第一次实测仍要验）。
- [ ] state 转置约定（§4.3-1）在真实层上的复核：decode 两步后 state 与 torch 递推逐项对。
- [ ] CUMSUM 在 RX 590 上的 `supports_op`（只影响路径 (b)，若不走 (b) 可不查）。
- [ ] F16：GDN/SSM_CONV/L2_NORM 的 supports_op 要求 F32（已从源码确认），新算子 F16 一律先放子进程探（老约束不变）。
- [ ] M10 整图 backward_expand 子进程探针：覆盖 (a) 图（预测在 GDN abort）与 (b2) 图（预测通过）。

## 10. 文件与证据

- 本文件：`linear-attention-scope.md`
- 探针脚本：`_la_gdn_probe.py`（随机张量，未加载模型）
- 探针输出：`_la_gdn_probe_output.txt`（P1/P2/P3 全过）
- 调查中间文件（本任务产生的 `_la_raw.txt`、`_la_qwen35_*.txt`、`_la_ggml_*.txt`、`_la_dnb.txt`、`_la_vk_*.txt`、`_la_bwd*.txt`、`_la_probe_ref.txt`、`_la_final_checks.txt`、`_la_probe.py`）已清理，只保留探针脚本与输出；结论全部收进本文件。
- 参考文件（只读，未改动）：`llm-info-geometry/.venv/.../transformers/models/qwen3_5/modeling_qwen3_5.py`、`llama.cpp/src/models/qwen35.cpp`、`llama.cpp/src/models/delta-net-base.cpp`、`llama.cpp/ggml/include/ggml.h`、`llama.cpp/ggml/src/ggml.c`、`llama.cpp/ggml/src/ggml-vulkan\ggml-vulkan.cpp`、`llama.cpp/ggml/src/ggml-cpu\ops.cpp`、`llm-info-geometry/models/Qwen3.5-0.8B/config.json` 与 `model.safetensors-00001-of-00001.safetensors`。
