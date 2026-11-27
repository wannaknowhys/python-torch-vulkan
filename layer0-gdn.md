# 第 0 层 GDN 真实权重前向（融合算子 (a) 路）：Step 1

日期：2026-11-27（EST 凌晨）· 主机：Windows 10, RX 590 8GB (Vulkan0) + P100 16GB
脚本：`layer0-gdn-vk.py`（41,147 字节）· 真实输出：`layer0-gdn-output.txt`（+ `layer0-gdn-probe-output.txt`）
结论先行：**ALL_PASS=True。第 0 层 linear_attention（Gated DeltaNet）真实权重、一张常驻图，seq 8/32/128 max_abs 4.08e-06 / 1.42e-05 / 7.39e-06（容差 2e-03，torch CPU F32 参考）；真实 token embedding 输入 1.75e-05 / 1.85e-05；常驻中位数 3.21 / 8.42 / 13.23 ms。18 层线性注意力里唯一没用真实权重跑过的部分，现已用真实权重跑通，且一次通过，无岔路。**

## 0. 方法：先对三份参考，再下结论（用户调试指引）

出结论之前先对三份参考的接法，算子本身一个字没改；重建探针一次通过，没有接法 bug 要修。

| 参考 | 读了什么（实际文件，以行为准） | 用来定什么 |
|---|---|---|
| ① transformers（CUDA 通路 / HF Python） | `.venv/.../transformers/models/qwen3_5/modeling_qwen3_5.py`：`Qwen3_5RMSNormGated`（:204-220）、`Qwen3_5GatedDeltaNet.forward`（:547-656）、`torch_recurrent_gated_delta_rule`（:429-493） | 算法、权重名与形状、conv（左 pad 3 + SiLU）、gate/beta 公式、门控 norm（权重原样、无 +1）、q 在递推内缩放 1/√128 |
| ② llama.cpp Qwen 模型代码（C++） | `llama.cpp/src/models/qwen35.cpp` `build_layer_attn_linear`（:339-471）、`build_qkvz`（:231）、`build_norm_gated`（:247）；`delta-net-base.cpp` `build_conv_state`（:449）、`build_delta_net_fused`（:373） | 图接法：qkv reshape→transpose→concat 前补 3→ssm_conv→silu；view_4d 的 nb1/nb2 与偏移；GDN K=1；输出 view 取前段 |
| ③ ggml 头文件与实现（算子语义） | `llama.cpp/ggml/src/ggml.c` `ggml_ssm_conv`（:5585）、`ggml_gated_delta_net`（:6292）、`ggml_view_4d`（:3789）；`ggml.h` GDN 声明（:2590，输出布局注释） | ssm_conv 输入形状 `[T+3, 6144]`、GDN 输入断言（q/k/v 行连续、g/beta 连续、state `[128,128,16]`）、输出布局（前段输出 + K 个 state 快照） |

三份参考在所有关键点上互相印证，没有对不上的地方。两处易错点按 M12 已核实的结论处理，未重新踩：state 轴转置（本步 state 全零，初态不影响数值，但叶子布局仍按探针证实的 `[v, k, h]` 建）；GDN 内部自带 1/√128，调用方不对 q 预缩放（torch 参考在递推内缩放，两边数学一致）。

## 1. 第 0 层真实权重：14 个 key，全部核对一致

来源：`llm-info-geometry/models/Qwen3.5-0.8B\model.safetensors-00001-of-00001.safetensors`（1,746,942,600 字节，本地实测在位）。`config.json` 的 `text_config.layer_types[0] == "linear_attention"`（脚本 assert），`linear_num_key_heads == linear_num_value_heads == 16`，`linear_key_head_dim == linear_value_head_dim == 128`，`linear_conv_kernel_dim == 4`。

| 权重（`model.language_model.layers.0.` 前缀） | 形状（torch (out, in)） | dtype | 与预期是否一致 |
|---|---|---|---|
| `input_layernorm.weight` | (1024,) | BF16 | ✅ |
| `post_attention_layernorm.weight` | (1024,) | BF16 | ✅ |
| `linear_attn.in_proj_qkv.weight` | (6144, 1024) | BF16 | ✅ |
| `linear_attn.in_proj_z.weight` | (2048, 1024) | BF16 | ✅ |
| `linear_attn.in_proj_a.weight` | (16, 1024) | BF16 | ✅ |
| `linear_attn.in_proj_b.weight` | (16, 1024) | BF16 | ✅ |
| `linear_attn.conv1d.weight` | (6144, 1, 4) | BF16 | ✅ |
| `linear_attn.A_log` | (16,) | **FP32** | ✅（safetensors 里就是 FP32，不是 BF16） |
| `linear_attn.dt_bias` | (16,) | BF16 | ✅ |
| `linear_attn.norm.weight` | (128,) | **FP32** | ✅（同上，FP32 存量） |
| `linear_attn.out_proj.weight` | (1024, 2048) | BF16 | ✅ |
| `mlp.gate_proj.weight` | (3584, 1024) | BF16 | ✅ |
| `mlp.up_proj.weight` | (3584, 1024) | BF16 | ✅ |
| `mlp.down_proj.weight` | (1024, 3584) | BF16 | ✅ |

实测值（供整图复用）：`A_log` 首值 0.258，`ssm_a = -exp(A_log)` 首值 -1.294（第 9 head 仅 -0.00137，衰减最弱）；`dt_bias` 范围 -13.06 ~ +8.38。权重进图前在 host 转 BF16→F32；F32 常驻权重共 **86,221,440 字节（82.2 MiB）**。门控 norm 权重是**原样**（无 +1），input/post norm 仍是 `(1+w)`（M9 结论不变）。

## 2. 图结构（常驻版，每 seq 一个 `ResidentLayer0` 实例）

M9 常驻模式复用：单 backend/ctx/graph/buffer，权重 HtoD 一次，每调用只换输入 X。叶子：X (M,1024) F32；9 份投影权重叶（(in, out) 约定，数据 W.T）；conv 核叶 ne=[4, 6144]（数据即 (6144,4) taps）；norm 权重叶 3 份；dt_bias 与 ssm_a 是 host 按 token 平铺的 [16, M] 叶（ggml flat 顺序 h + 16*t，即 numpy (M,16) C-order）；conv 历史零叶 [3, 6144, 1]；递推初态零叶 [128, 128, 16, 1]。共 **28 个节点**。

| # | 节点 | 形状（ggml ne） | 说明 |
|---|---|---|---|
| 1 | `Hn = rms_norm(B) * (1+w_in)` | `[1024, M]` | input_layernorm，F32 |
| 2–5 | `QKV/Z/A_/Bp = mul_mat(A, Hn)` | `[6144,M] / [2048,M] / [16,M] / [16,M]` | qkv / z / a / b 四路投影 |
| 6–8 | `qkv3 = reshape_3d(QKV)` → `transpose` → `concat(conv_states, ., 0)` | `[M+3, 6144, 1]` | 前补 3 个零 token（llama.cpp `build_conv_state` 同款） |
| 9–10 | `conv = ssm_conv(conv_in, kernel)` → `silu` | `[6144, M]` | 逐通道因果卷积，核 4 |
| 11–13 | `view_4d(conv_s)` ×3 | `[128, 16, M, 1]` | nb1=512、nb2=24576 字节；偏移 0 / 8192 / 16384（Q/K/V 三段） |
| 14–15 | `ql/kl = l2_norm(q/k, eps)` | 同上 | 每 head 128 维，eps 1e-6；v 不 norm |
| 16–18 | `gate = softplus(A_ + dt_bias) * ssm_a` | `[16, M]` | ssm_a = -exp(A_log)，host 预计算 |
| 19–20 | `g4/b4 = reshape_4d(gate/Bp, 1, 16, M, 1)`；`beta = sigmoid(b4)` | `[1, 16, M, 1]` | GDN 要求的 4d 形状 |
| 21 | `gdn = gated_delta_net(ql, kl, v, g4, beta, state0, K=1)` | `[2048, M+128]` | 融合核心；q 不预缩放（内部自带 1/√128） |
| 22 | `core = view_4d(gdn, 128, 16, M, 1)` | `[128, 16, M, 1]` | 取输出前段，nb1=512、nb2=8192；state 段丢弃（prefill 初态为 0） |
| 23–25 | `core_w = rms_norm(core) * w_gdn`；`gated = core_w * silu(z4)` | 同上 | 门控 norm：权重原样无 +1；z4 = reshape_4d(Z) |
| 26 | `final2 = cont_2d(gated, 2048, M)` | `[2048, M]` | 合并 heads |
| 27 | `Ao_out = mul_mat(Aout, final2)` | `[1024, M]` | out_proj |
| 28–31 | 残差 1 → post norm → MLP（swiglu_split）→ 残差 2 | `[1024, M]` | 与 M9 全层完全相同 |

每节点都查了 `supports_op`，全为 True 才跑；任一 False 直接报错，不静默跑。没有 FLASH_ATTN，没有 F16（GDN/SSM_CONV/L2_NORM 只支持 F32，见 M12 §5）。

## 3. 新节点子进程探针（先于常驻图，`LAYER0_PROBE=rebuild8`）

| 探针 | 结果 |
|---|---|
| `rebuild8`：整层重建图，T=8，随机输入，torch CPU 对照 | max_abs **4.083e-06**（tol 2e-03），supports_op 全 True，**pass=True**，returncode 0 |

一次通过。`ggml_concat`、`ggml_view_4d`、`ggml_reshape_4d`、`ggml_ssm_conv`、`ggml_gated_delta_net`、`ggml_l2_norm`、`ggml_softplus`、`ggml_cont_2d` 八个新节点（含 view 上的 l2_norm 与 GDN 输入为 view 的组合）全部在 Vulkan 上跑通，数值与 torch 递推参考在 1e-06 量级一致——M12 小探针的 1e-08 是随机小张量、无投影/MLP 的核心算子误差；整层 4.08e-06 仍比容差小约 500 倍。

## 4. 正确性（F32，torch CPU 对照，容差 2e-03）

### 4.1 整层常驻版（Tier A：随机输入）

| seq | 首次输入 max_abs | 换输入（同图）max_abs | 换回首次输入 diff | ref_absmax / ref_rms |
|---|---|---|---|---|
| 8 | **4.083e-06** | 3.338e-06 | 0.0（精确相同） | 0.478 / 0.109 |
| 32 | **1.420e-05** | 6.407e-06 | 0.0 | 1.030 / 0.113 |
| 128 | **7.391e-06** | 1.222e-05 | 0.0 | 1.405 / 0.115 |

三档全部通过（tol 2e-03），误差比 M9 第 3 层（2.39e-04 ~ 7.22e-04）小约 30~100 倍——GDN 递推的 F32 求和噪声小于 full attention 的 softmax/大 matmul 累积。换输入重跑 X0 输出逐元素完全相同（diff 0.0）——常驻图无残留状态（初态零叶每图固定为 0，prefill 口径）。

### 4.2 Tier B：真实 token embedding 输入

| seq | max_abs | ref_absmax / ref_rms |
|---|---|---|
| 8（前缀） | **1.752e-05** | 0.536 / 0.042 |
| 32（前缀） | **1.848e-05** | 0.628 / 0.039 |

全部通过。真实权重 + 真实量级下图仍然是对的（同 M9 的说明：这不是真正的第 0 层输入——真正的输入是 embedding 本身，第 0 层输入就是 embedding，所以这里 Tier B 的输入实际上就是真实输入；与 M9 不同，M9 的 Tier B 只是“真实量级”的代用品）。

## 5. 时延（中位数，warmup 3 + timed 10，每次调用换全新随机输入）

| seq | 常驻中位数 | min / max | 同进程重建基线（warmup 2 + timed 5） | 提速 |
|---|---|---|---|---|
| 8 | **3.21 ms** | 3.12 / 4.18 | 205.05 ms | **63.9x** |
| 32 | **8.42 ms** | 7.88 / 8.78 | 183.68 ms | **21.8x** |
| 128 | **13.23 ms** | 12.76 / 13.69 | 223.28 ms | **16.9x** |

时延拆分（中位数，warmup 3 + timed 10）：

| seq | set HtoD | compute | get DtoH | 三段和 | 传输占比 |
|---|---|---|---|---|---|
| 8 | 0.02 ms | 3.58 ms | 0.33 ms | 3.93 ms | 9% |
| 32 | 0.06 ms | 8.12 ms | 0.29 ms | 8.47 ms | 4% |
| 128 | 0.21 ms | 12.09 ms | 0.46 ms | 12.76 ms | 5% |

- 瓶颈是 compute（与 M7/M8/M9 一致）；重建基线三档几乎是平的（184–223 ms），固定开销是 82 MB 权重上传 + 建图。
- bind：206 / 221 / 222 ms；bind 后 free 减少 86.3 / 92.1 / 115.2 MiB（权重 82.2 MiB + 图/激活；seq 128 的增量更大，符合激活随 seq 增长）。
- 与 M9 第 3 层对比（隔离实测 seq 128 12.62 ms）：第 0 层 seq 128 13.23 ms，基本同量级——线性层 prefill 并不比 full 层慢（M12 §7 的估计是 10–20 ms/层，实测落在估计内下沿）。
- **慢速档问题本步未复现**：本步三个 seq 的常驻实例是先后 bind、先 close 再建下一个（脚本每档 close 后才建下一档），seq 128 的 13.23 ms 是快档。M9 的慢速档是“多张大图并存”时出现的，本步的组织方式避开了并存——整图（Step 2）只有一张图，预期同样不在慢速档里；Step 2 会实测验证。

## 6. 对整图（Step 2）的影响

- 18 层线性层的前向接法已全部验证通过，剩下的只是把本图复制 18 份、把 M9 的 full 层图复制 6 份，再串上 embedding / 最终 norm / lm_head。没有未验证的算子。
- 本层图 28 节点；全模型估计：18×28 + 6×31（M9）+ embedding/norm/lm_head 约 10 个 ≈ **700 节点**；F32 权重全量约 0.8B×4 ≈ 3.5 GB——**F32 全常驻会超过 RX 590 空闲 7367 MiB 吗？不会，但余量要算**：权重 BF16 原始 1.65 GiB；若整图权重走 F32（3.3 GiB）+ 激活（seq 128 下每层中间张量…）仍在 7.3 GiB 内，但偏紧；若权重走 F16 存储 + F32 激活（M5 模式，投影权重 F16、RMSNorm/GDN 核心 F32），权重约 1.65 GiB，余量大得多。Step 2 动手前先估算再定：F32 全常驻 vs F16 权重常驻的取舍是 Step 2 开工前要算清楚的数，不是本步的岔路（本步 F32 已验证通过，F16 权重模式 M5/M7 已验证通过，两条路都是通的）。
- Decode 形态（T=1、state 回写）本步未做：prefill 初态为 0、state 段丢弃；Step 3 贪心生成时需要每层把 GDN 的新 state 与 conv 历史写回叶子（llama.cpp 用 `ggml_cpy` 写回 recurrent cache）。那是 Step 3 的工作，不是本步的缺口。

## 7. 文件

- `layer0-gdn-vk.py`（41,147 字节）：第 0 层常驻图 + 重建探针 + torch CPU 参考
- `layer0-gdn-output.txt`：主流程全部输出（ALL_PASS=True）
- `layer0-gdn-probe-output.txt`：重建探针单独跑的输出
- 本文件 `layer0-gdn.md`
