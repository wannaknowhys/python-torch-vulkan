# (c) 逐层定位：T=336 logits 超差的误差源

日期：2026-11-27。方法：同一 Python 进程内 torch CPU F32 参考与 ggml Vulkan DLL（RX 590）肩并肩跑 Qwen3.5-0.8B，同一输入、同一权重，内存中逐层、逐张量比对；单算子探针复核。**诊断已完成，未修模型、未做 Step 3、未放宽容差。**

## 结论先行

误差源定位到 **6 层 full_attention 层里的 attention scores 矩阵乘法 `S = mul_mat(Kp, Qp)`**，机制是 ggml-vulkan 的**非连续输入转 FP16**：

- `Qp`、`Kp` 是 `ggml_permute` 的 view（`nb1=8192`，稠密应为 1024），不是 dim01-contiguous。ggml-vulkan 的通用 mul_mat 路径 `ggml_vk_mul_mat_q_f16` 遇到非连续 F32 输入时，先把输入**转成 FP16**再做乘法（源码见 §4），S 因此带上约 **7.1e-04 的相对误差（rms）**，原始值最大误差 **0.24–0.31**——比同一算子用连续输入时大 **约 700 倍**。
- 6 层 full 层每层注入 2.0e-04–1.49e-03 的新误差；每层 RMSNorm 把残差误差放大 4–21 倍；18 层 GDN 层本身几乎不产生误差（单层 ≤5.7e-05），但透传并轻微放大上游误差。两者叠加：最终 hidden 3.205e-03 → logits **1.379e-02**（vs CUDA-vs-CPU 8.214e-05，约 168 倍）。
- 权重加载**无问题**（§1，四项逐 key 对比全是精确 0.0）。lm_head **不是**嫌疑对象（隔离 4.01e-05）。GDN 融合算子、softmax、PV、全部线性 matmul 本身**都不是**嫌疑对象——单算子探针全部干净（§4），它们的层内误差全部是继承自 S 的下游传播。
- 修法建议（**未执行**，见 §6）：在 S 之前对 `Qp`、`Kp` 做 `ggml_cont`（探针 D 已证实误差回到 4.27e-04），或重排使 S 的输入连续。修后须按同一口径重跑验证，不可直接宣称容差通过。

## 0. 方法与方法验证

- 肩并肩脚本 `shoulder2shoulder-vk.py`：导入 `full-model-vk.py`（一字未改）与 `probe_s2s.py`；同一进程内 torch 链 + `ResidentFullModel` 整图 + 每层单层图（`vk_layer_all`），中间张量用 `ggml_cont` 额外输出（sink）取回。Phase 0 门：权重审计未过则拒绝跑。
- 方法验证（全部通过）：
  - 多输出 sink 的 Y vs 单输出 plain 重建 Y：**精确 0.0**（L0、L3，T=8）——cont sink 是纯复制，不扰动上游。
  - 整图 T=336 复现：hidden 3.205e-03 / logits 1.379e-02，与 `diag-336-full-logits.npz` 对比 VK hidden/logits、torch hidden/logits **全是 0.0**；采样层 VK-vs-CUDA 4.513e-04 / 3.695e-04 / 3.736e-04 / 4.656e-04 / 1.752e-03 / 3.201e-03（L3/L7/L11/L15/L19/L23），与 `cuda-vs-cpu-vk.md` 一致；torch 链 vs CUDA npz 的 CPU 采样层 **0.0**。
  - 链式单层图 vs 整图（采样 L3/L7/L11/L15/L19/L23）：**全是 0.0**——逐层拆分不失真。
  - 另：`probe_s2s.py` 与 `shoulder2shoulder-vk.py` 必须共用**同一个** `full-model-vk.py` 模块对象（`fm = ps.fm`）；各 import 一份会使 `GgmlInitParams` 成为两个不同类，`ggml_init` 报 `ArgumentError`（2026-11-27 命中一次，已修）。

## 1. Phase 0 — 权重加载审计：无问题（先于逐层比对）

脚本 `weight-check.py`，独立原始解码（手写解析 safetensors 头 + 原始小端字节，BF16 经 `(u32 << 16)` 位模式转 F32），四项逐 key 对比**全是精确 0.0**：

| 对比 | 最坏 max_abs | 说明 |
|---|---|---|
| dtype 普查 | — | 488 keys，320 text-model keys；F32 36、BF16 452、F16 **0**。36 个 F32 恰为 18×`linear_attn.A_log`（16,）+ 18×`linear_attn.norm.weight`（128,），符合预期 |
| torch `.float()` vs 独立原始解码 | 0.000e+00（全部 320 keys） | BF16→F32 是精确扩展，无舍入/截断/字节序/dtype 分支错误，0 NaN/Inf |
| `load_all_weights()` vs 独立原始解码 | 0.000e+00（全部层） | 含 q_proj 行拆分 Wq_Q/Wq_G、转置、`(1+w)` norms、原样 w_gdn、A_log、dt_bias、ssm_a |
| torch 侧 `torch_weights_*` vs `ALL` | 0.000e+00 | — |
| VK 叶子取回 vs `ALL` | 0.000e+00 | 含整个 embed 叶子 248320×1024、L3/L0 全部权重（只 alloc + set + get，不计算） |

注：初版对照曾报 `ssm_a` 4.768e-07，那是**对照本身**的精度问题——`ssm_a = -exp(A_log)` 在 float64 下算再转 F32，与加载器内 float32 下算差 1 F32 ulp；改用 float32 `-np.exp` 后为 0.0。结论：**torch 与 Vulkan 消费的是同一份 `load_all_weights()` 得到的 bit-identical F32 权重；加载本身不是误差源。**

## 2. 逐层误差曲线（24 层全采，T=336）

每层两种跑法：**隔离**（VK 与 torch 都喂 torch 的 `H[l-1]`，单层新增误差）与**累积**（VK 喂上一层 VK 输出，torch 从同一 VK 输入重算中间量）。max_abs：

| 层 | 类型 | 隔离 out | 累积 out | 输入误差 |
|---|---|---|---|---|
| L0 | GDN | 2.587e-05 | 2.587e-05 | 0 |
| L1 | GDN | 2.778e-05 | 4.739e-05 | 2.587e-05 |
| L2 | GDN | 3.046e-05 | 3.117e-05 | 4.739e-05 |
| L3 | **full** | **4.556e-04** | 4.519e-04 | 3.117e-05 |
| L4 | GDN | 3.040e-06 | 2.256e-04 | 4.519e-04 |
| L5 | GDN | 6.571e-06 | 2.793e-04 | 2.256e-04 |
| L6 | GDN | 1.025e-05 | 1.877e-04 | 2.793e-04 |
| L7 | **full** | **2.796e-04** | 3.683e-04 | 1.877e-04 |
| L8 | GDN | 6.229e-06 | 2.720e-04 | 3.683e-04 |
| L9 | GDN | 2.094e-05 | 3.193e-04 | 2.720e-04 |
| L10 | GDN | 5.734e-05 | 2.816e-04 | 3.193e-04 |
| L11 | **full** | **1.966e-04** | 3.731e-04 | 2.816e-04 |
| L12 | GDN | 7.078e-06 | 4.234e-04 | 3.731e-04 |
| L13 | GDN | 3.541e-05 | 4.052e-04 | 4.234e-04 |
| L14 | GDN | 4.143e-05 | 4.083e-04 | 4.052e-04 |
| L15 | **full** | **3.190e-04** | 4.653e-04 | 4.083e-04 |
| L16 | GDN | 3.099e-06 | 7.571e-04 | 4.653e-04 |
| L17 | GDN | 1.192e-06 | 1.130e-03 | 7.571e-04 |
| L18 | GDN | 5.484e-06 | 1.392e-03 | 1.130e-03 |
| L19 | **full** | **4.157e-04** | 1.752e-03 | 1.392e-03 |
| L20 | GDN | 4.053e-06 | 2.308e-03 | 1.752e-03 |
| L21 | GDN | 2.384e-06 | 3.082e-03 | 2.308e-03 |
| L22 | GDN | 1.335e-05 | 2.495e-03 | 3.082e-03 |
| L23 | **full** | **1.490e-03** | **3.205e-03** | 2.495e-03 |

关键点：

- **新误差只在 full 层注入**：隔离误差 GDN 层 1.2e-06–5.7e-05，full 层 2.0e-04–1.49e-03（大 1–2 个量级）。最大单层新注入是 **L23（1.49e-03）**，其次 L3（4.56e-04）、L19（4.16e-04）。
- **GDN 层是透传 + 轻微放大**：隔离误差 ~1e-05，但累积误差 ≈ 输入误差 × 增益（深层约 1.2–1.6 倍/层；L16 1.63x、L17 1.49x、L20 1.32x、L21 1.33x）。最大单步累积跳变在 **L21（+7.74e-04，GDN）**——是放大事件，不是新注入。
- 累积曲线从 L3 的 4.5e-04 缓慢爬升，到 L15 4.7e-04，到 L16–L21 段加速（7.6e-04→3.08e-03），L23 到 3.205e-03，与整图 hidden 误差完全一致。
- 这修正了 (b) 的旧结论：额外误差**不是**“每层都有”——GDN 层基本不产生新误差；注入点在 6 个 full 层，放大主要在深层（含 GDN 的 RMSNorm 放大，见 §3）。

## 3. 层内逐张量：第一个超差的算子是 S

### L23（最差层，隔离，输入误差 0）

| 张量 | max_abs | rms | ref_absmax | 判断 |
|---|---|---|---|---|
| norm_in | 5.722e-06 | 8.6e-08 | 2.130e+01 | 干净 |
| q_proj / gate_proj / k_proj / v_proj | 1.2e-05 / 1.7e-05 / 6.4e-06 / 1.7e-05 | ~1e-06 | — | 干净（与单算子探针一致） |
| q_norm / k_norm | 1.43e-05 / 1.34e-05 | ~8e-07 | ~1.0e+01 | 干净 |
| **rope_q / rope_k** | **1.167e-04 / 5.983e-05** | 1.6e-06 / 1.4e-06 | ~1.0e+01 | **次级跳变**：RoPE 自身误差，见 §4 |
| **scores（原始 S）** | **3.071e-01** | **8.865e-02** | **4.034e+02** | **第一个超差算子**：输入误差 ~1e-04 → 输出 0.31，放大 ~3000 倍；输入误差传播只能解释 ~7e-05（rms） |
| scores_causal（k≤q） | 3.071e-01 | 9.189e-02 | 4.034e+02 | 最大值在因果区内，不是 mask 区 |
| softmax | 1.022e-03 | 1.827e-05 | 1.000e+00 | 继承自 S（单算子探针 3.6e-07，本身干净） |
| v_cont | 1.669e-05 | 1.324e-06 | 1.435e+01 | 干净 |
| pv / attn_out | 1.079e-02 | 2.315e-04 | 1.435e+01 | 继承自 P（单算子探针 7.2e-06，本身干净） |
| gate_sigmoid | 8.345e-07 | 1.051e-07 | 1.000e+00 | 干净 |
| gated | 2.465e-03 | 5.959e-05 | 1.424e+01 | 继承（attn_out × sigmoid） |
| o_proj / resid1 | 3.767e-04 | 3.418e-05 | 4.122e+00 / 6.589e+00 | 继承，matmul 收缩 ~6.5 倍 |
| norm_post | 1.963e-03 | 1.455e-04 | 2.907e+01 | **放大器**：resid1 的 5.21 倍（RMSNorm 增益，本身探针 5.7e-06） |
| mlp_gate / mlp_up | 2.886e-03 / 8.888e-04 | 8.7e-05 / 5.2e-05 | 8.887e+00 / 7.623e+00 | 继承自 norm_post |
| mlp_h | 5.198e-03 | 4.527e-05 | 1.290e+01 | 层内最大（silu(gate)·up 的误差合成） |
| mlp_out | 1.268e-03 | 2.396e-05 | 4.373e+00 | down 收缩 ~4 倍 |
| **out** | **1.490e-03** | **4.300e-05** | **8.698e+00** | resid1 + mlp_out |

累积上下文的 L23 表与隔离表基本一致（scores 3.123e-01、pv 7.620e-03、out 1.514e-03），说明层内链与输入误差无关，是该层自身行为。

### L3（第二差层，隔离）

同一模式：norm_in 3.8e-06 → 投影 ~1e-05 → rope_q 1.013e-04 → **scores 2.722e-01** → softmax 1.072e-03 → pv 3.725e-03 → norm_post 2.748e-03（resid1 的 12.76 倍）→ mlp_h 2.058e-03 → out 4.556e-04。

### 全部 6 个 full 层

scores 误差：L3 2.72e-01、L7 2.43e-01、L11 2.92e-01、L15 3.03e-01、L19 2.66e-01、L23 3.07e-01——**每一层都一样大**，是系统性机制，不是某层独爆。softmax 1.02–1.44e-03、pv 3.7e-03–5.5e-02（L15 最大）、norm_post 1.96–3.54e-03、out 1.97e-04–1.49e-03。

### RMSNorm 是放大器，不是源

`norm_post_max / resid1_max`（隔离）：L0 12.44、L1 21.07、L2 20.45、L3 12.76、L7 17.44、L10 18.26、L11 13.36、L15 10.39、L16 8.69、L17 4.80、L19 8.27、L23 5.21——**每层 3.7–21 倍**。机制：RMSNorm 输出 `x/rms(x)·(1+w)`，行 rms < 1 时绝对误差被放大；但单算子探针显示 norm 本身只产生 5.7e-06——它**放大**上游误差，不**产生**误差。MLP 的 down_proj 随后把它收缩约 4 倍，所以每层净增益约 1–1.6 倍。

### GDN 层专项

18 个 GDN 层：q_l2/k_l2 可达 7.0e-04（L10 k_l2）、core_norm 可达 1.4e-03（L13）——L2-norm / per-head RMSNorm 对小模向量同样有放大作用；但 **GDN 递推本身衰减**：gdn 输出误差仅 1e-06–4.5e-05，out 误差 ≤5.7e-05。GDN 融合算子不是误差源。

### S 误差的位置分布（L23，存档张量）

- S 误差**随位置平坦**：每 48 位置分箱的 max 中位数 0.24–0.25，corr(pos, S pos_max) = 0.096。相对 rms 误差 **7.089e-04**，|S| rms 1.296e+02、absmax 4.034e+02。最坏点在 (head 2, q=133, k=133) 对角线：ref +369.360、vk +369.053。
- rope_q 误差**随位置增长**：分箱 max 中位数 8.1e-06（pos 0–48）→ 4.57e-05（pos 288–336），corr = 0.682——与 (b) 的“误差随位置平滑增长”在定性上一致，但量级上 rope 误差（1.2e-04）比 S 误差（0.31）小约 3000 倍，**不是**最终误差随位置增长的驱动力（最终误差的位置增长是 S 注入 + 逐层累积的效应）。

## 4. 精度路径核对

### 单算子探针（最差层 L23，真实值，隔离输入，T=336）

| 探针 | max_abs | 结论 |
|---|---|---|
| mm_qproj / mm_gateproj / mm_kproj | 1.19e-05 / 1.72e-05 / 6.20e-06 | 干净，F32 |
| mm_oproj / mm_mlp_gate / mm_mlp_down | 8.11e-06 / 1.29e-05 / 1.31e-05 | 干净，F32 |
| rmsnorm_in / rmsnorm_post | 5.72e-06 / 5.72e-06 | 本身干净（层内大误差是放大） |
| **mm_scores（K=256，GQA 广播，连续叶输入）** | **4.272e-04** | **干净**——与层内 S 的 3.07e-01 差 ~700 倍 |
| softmax（真实 S） | 3.576e-07 | 干净 |
| mm_pv（K=336） | 7.153e-06 | 干净 |
| K-scaling 随机 matmul（M=336，N=1024） | K=256: 2.68e-07；K=1024: 1.01e-06；K=2048: 2.27e-06；K=3584: 3.70e-06 | F32 大 K 求和干净，误差随 K 缓慢线性增长——**大 K 求和不是嫌疑对象** |

### 决定性探针（`probe_s2s2.py`，L23 真实值，T=336）

| 探针 | 构造 | S / rope_q max_abs | 结论 |
|---|---|---|---|
| C | rope 单独（叶输入） | rope_q **1.165e-04** | RoPE 内核自身产生 1.2e-04（与层内 1.17e-04 一致），位置相关 |
| B | 连续 Qp/Kp 叶子 → S | **4.272e-04** | 同一 mul_mat、同一数值，干净 |
| **A2** | 连续 Qr/Kr 叶子 → **permute view** → S（无 rope 内核） | **3.072e-01** | **只差输入是否连续，就复现层内误差** |
| **D** | A2 + `cont(permute)` 再进 S | **4.272e-04** | **显式连续化恢复干净**（与 B 逐 bit 相同） |
| A | 完整图路径（rope→permute→S） | **3.072e-01**（rope_q 1.165e-04） | 复现层内 |
| E | A 在 T=8 | 2.672e-01 | 效应与 T 无关（T=8 探针原始 S 为 2.20e-01） |

（探针初版 A/A2/C/D/E 全错，系我方脚本 bug：`ne=[256,8,M]` 的叶子应直接传 `(M,8,256)` 数组，误用了 `transpose(1,0,2)`；B 的 `ne=[256,M,8]` 叶子转置正确。已修并重跑，上述数字为修正后结果。）

### 源码核对（`llama.cpp/ggml/src/ggml-vulkan\ggml-vulkan.cpp`，只读）

通用 mul_mat `ggml_vk_mul_mat_q_f16`（:9165）：

```cpp
// Reformat and convert to fp16 if non-contiguous, or for coopmat2 for better perf
const bool x_non_contig = (ctx->device->coopmat2 && src0->type == GGML_TYPE_F32) ||
                          !ggml_vk_dim01_contiguous(src0);
const bool y_non_contig = (ctx->device->coopmat2 && src1->type == GGML_TYPE_F32) ||
                          (src0->type == GGML_TYPE_BF16 && src1->type != GGML_TYPE_BF16) ||
                          !ggml_vk_dim01_contiguous(src1);
// ...
if (x_non_contig) { to_fp16_vk_0 = ggml_vk_get_cpy_pipeline(ctx, src0, nullptr, f16_type); }
if (y_non_contig) { to_fp16_vk_1 = ggml_vk_get_cpy_pipeline(ctx, src1, nullptr, f16_type); }
```

`ggml_vk_dim01_contiguous`（:8919）要求 `nb[1] == nb[0]*ne[0]`。S 的输入：`Qp`/`Kp` 为 `ggml_permute(Qr, 0,2,1,3)`，`ne=[256,M,8]`、`nb=[4,8192,1024]`，稠密 `nb1` 应为 1024，实际 8192——**两个输入都不连续**，于是**双双被转成 FP16**再相乘（F16×F16、F32 累加、F32 输出）。RX 590 无 coopmat2（`matrix cores: none`），触发条件就是非连续本身。

定量吻合：FP16 舍入的相对标准差 ~eps/√12 ≈ 2.8e-04/元素；两输入舍入合成到 S 上，相对 rms 误差约 4–7e-04——实测 **7.089e-04**。而连续输入走 `y_f32_kernel` 的 F32 路径，实测相对误差 ~1e-06。**机制、触发条件、量级三者一致。**

为什么模型里只有 S 中招：S 是**唯一**两个输入都是非连续 view 的 matmul。其余 matmul 的输入都是权重叶子（连续）× 连续激活（norm/mul/cont 输出），或 `cont(transpose(V))` 后的 `Vt` × softmax 输出 `P`——全部连续，走 F32 路径，探针也全部干净。

### 为什么 CUDA 只有 8e-05

“F32 求和顺序”作为全部解释已被 (b)/§14 的 CUDA 对照证伪（CUDA 同样换顺序，只有 8.214e-05）。本诊断给出的解释与 CUDA 对照**一致**：CUDA（cuBLAS）没有“非连续输入先转 FP16”这一路径，Vulkan 有；S 的 0.31 原始误差是 Vulkan 侧独有的额外源。把 S 的输入连续化后（探针 D），S 误差降到 4.27e-04——与其它 F32 matmul 同量级，**预测**整图误差将回到 CUDA 尺度（~1e-04），但这只是预测，须修后重跑验证。

### RoPE 次级效应

探针 C 证实 RoPE 内核自身在 T=336 产生 1.165e-04（max，rms 1.39e-06），且随位置增长（corr 0.682）——与 F32 三角函数/角度精度随位置增大而退化一致。它对 S 的贡献按传播估算约 1e-02（max）以下，远小于 S 自身的 0.31；**是真实但次级的效应，不是驱动力**。M8 的 RoPE 探针（T=128，随机输入，≤2.4e-06）与之不矛盾——该效应随位置/数值尺度增长。

## 5. 结论：误差账本（T=336，logits 1.379e-02）

1. **注入**：6 个 full 层的 S matmul 各注入原始 S 误差 0.24–0.31（FP16 转换），经 softmax（~1e-03）→ PV（最高 5.5e-02）→ 每层 out 2.0e-04–1.49e-03。这是约两个量级的额外源。
2. **放大**：每层 RMSNorm（post norm 及 GDN 的 core_norm）放大 4–21 倍；MLP down 收缩约 4 倍；每层净增益约 1–1.6 倍。深层 GDN 块（L16–L21）把 4.7e-04 放大到 3.08e-03。
3. **透传**：GDN 层单层新误差 ≤5.7e-05，可忽略为源，但不衰减上游误差。
4. **无罪**：权重加载（§1）、lm_head（4.01e-05）、softmax（3.6e-07）、PV（7.2e-06）、全部线性 matmul（~1e-05）、GDN 递推（gdn 输出 ≤4.5e-05）、大 K 求和（K-scaling 探针干净）。
5. 最终：hidden 3.205e-03 → lm_head → logits 1.379e-02；Top-1 全位置一致 1.0000（功能未坏，只是数值超差）。

## 6. 修法建议（未执行）

1. **首选：S 之前对 `Qp`、`Kp` 做 `ggml_cont`**（即 `ggml_cont(ggml_permute(...))`，与 `v_cont` 现有做法一致）。探针 D 已证实：同一数值、同一算子，误差从 3.07e-01 降到 4.27e-04。代价是两次小拷贝（Qp/Kp 各 256×M×头数），相对整图可忽略。这是**接法/排布修正，不改算子本身**，符合“先对三份参考、不改算子”的指引。
2. 备选：重排 Q/K 的存储使 permute 后的 view 天然连续，或在建图层面对 S 的输入做一次连续化（与 1 同义，落点不同）。
3. 上游核对（只读）：确认上游 ggml-vulkan 是否有意让 F32 非连续输入走 FP16（性能取舍）——若是，本地修法就是正确落点；若不是，再考虑上游修复。
4. **验证口径**：修后重跑 `shoulder2shoulder-vk.py`（隔离 + 累积 + 整图），预期 S 误差 ~4e-04、整图 hidden/logits 回到 ~1e-04 尺度；并跑 Step 2 的 `diag336_full.py` 复核。**不要**因为探针 D 干净就直接宣称容差通过。
5. 顺带注意：同一陷阱可能存在于其它非连续输入的 matmul（例如反向/解码路径里未 `cont` 的 permute 输入）——修模型时顺查，不在本诊断范围内。
6. RoPE 的 1.2e-04 是次级效应：若修后仍有残余超差，再查 RoPE（shader 三角函数精度/角度计算），不要现在动它。

## 7. 文件

- `shoulder2shoulder-vk.py`、`shoulder2shoulder-output.txt`（末行 `SHOULDER_DONE`，总耗时 60,895 ms）、`shoulder2shoulder.npz`（224,379,564 字节：24 层逐张量表 + L23/L3 全张量）
- `probe_s2s.py`、`probe_s2s-output.txt`（`PROBE_S2S_DONE`，T=8 方法探针）
- `probe_s2s2.py`、`probe_s2s2-output.txt`（`PROBE_S2S2_DONE`，A/B/C/D/E 决定性探针）
- `analyze_s2s.py`、`analyze_s2s-output.txt`（`ANALYZE_DONE`：6 层 full 表、18 层 GDN 表、RMSNorm 增益表、S/rope 位置分布）
- `weight-check.py`、`weight-check-output.txt`（`WEIGHT_CHECK_DONE`，41,776 ms）
- 本文件 `layerwise-diag.md`；`PROGRESS.md` §15。
