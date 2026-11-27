# M10：整图 ggml_build_backward_expand 探针（2026-11-27）

## Verdict：整图反向 expand 在 L23 的 gate sigmoid 处 abort；attention 本身是干净的

- **整图 T=8（真权重，651 节点，292 个 param 叶）**：`ggml_build_backward_expand` 在
  `ggml_compute_backward` 里 abort，`rc=3221226505`（0xC0000409），stderr 原文：
  `ggml_compute_backward: unsupported unary op for backward pass: SIGMOID` /
  `O:/llama.cpp/ggml/src/ggml.c:7096: fatal error`。
  第一个撞上的节点是 **L23（最后一个 full 层）的 `gate_sigmoid`**（`layer_graph_nodes`
  里的 `Gs = sigmoid(G2)`，attention 门控）。从 loss（`sum(logits)`）倒着走，
  依次经过 lm_head mul_mat → final norm → L23 MLP（mul_mat / GLU-SWIGLU /
  rms_norm 全有反向）→ o_proj → gated mul → **Gs，abort**。Softmax 还没走到。
- **单 full 层（`full-out`，随机权重，T=8）**：同一 abort、同一 op、同一行号——
  最小复现就是一个 full 层。
- **单 GDN 层（`gdn-out`）**：abort 在 `GATED_DELTA_NET`
  （`ggml.c:7127: unsupported ggml op for backward pass: GATED_DELTA_NET`）。
  倒着走时 GDN 节点先于它底下的 L2_NORM / SSM_CONV / beta-sigmoid 被撞上。

## 探针总表（14 个，各自独立子进程；abort 只杀子进程，主进程全程存活）

| 探针 | 内容 | 结果 |
|---|---|---|
| `api` | 新绑 10 个 backward API 是否在 `ggml-base.dll` 导出 | PASS（2.2 s） |
| `mlp-mini` | MLP 小图：expand + Vulkan 上跑 backward compute + 对 torch autograd | **PASS**：expand fwd 11 / bwd 28 节点；forward max_abs 5.96e-07，grad(Wd) max_abs 1.43e-06（torch grad rms 8.05e-01） |
| `full-scores` | full 层前缀到 S（Q/K/V/RoPE/permute/cont/mul_mat） | PASS（fwd 23 / bwd 52） |
| `full-softmax` | full 层前缀到 P（+ soft_max_ext） | **PASS**（fwd 24 / bwd 54）——见下文更正 |
| `full-gate-sigmoid` | full 层前缀到 Gs | ABORT **SIGMOID**（ggml.c:7096） |
| `full-out` | 整 full 层 | ABORT **SIGMOID**（ggml.c:7096） |
| `gdn-qkv` | GDN 层前缀到 QKV（mul_mat + norm） | PASS（fwd 6 / bwd 12） |
| `gdn-conv` | GDN 层前缀到 conv（+ ssm_conv） | ABORT **SSM_CONV**（ggml.c:7127） |
| `gdn-q-l2` | GDN 层前缀到 q_l2（+ l2_norm） | ABORT **L2_NORM**（ggml.c:7127） |
| `gdn-beta` | GDN 层前缀到 beta（+ sigmoid） | ABORT **SIGMOID**（ggml.c:7096） |
| `gdn-gdn` | GDN 层前缀到 gdn（+ gated_delta_net） | ABORT **GATED_DELTA_NET**（ggml.c:7127） |
| `gdn-out` | 整 GDN 层 | ABORT **GATED_DELTA_NET**（ggml.c:7127） |
| `mul-mat-id-mini` | 孤立 ggml_mul_mat_id | ABORT **MUL_MAT_ID**（ggml.c:7127） |
| `full-model-T8` | 整图真权重 T=8，loss = sum(logits) | ABORT **SIGMOID**（ggml.c:7096，12.7 s） |

T=32 没跑：T 只改形状不改算子清单，T=8 已在同一 op 集合上 abort，无需重复。

## 更正：SOFT_MAX_EXT 不是 blocker（此前假设错了）

此前（§15 / M2）的说法是“`ggml_compute_backward` 没有 FLASH_ATTN_EXT”——
在这个 ggml 版本里 **`GGML_OP_SOFT_MAX_EXT` 根本不存在**（ggml.h 只有
`GGML_OP_SOFT_MAX` :531 与 `GGML_OP_SOFT_MAX_BACK` :532）。
`ggml_soft_max_ext()` 只是 `ggml_soft_max_impl` 的包装，建的是 `GGML_OP_SOFT_MAX`，
而它的反向 case 是有的（ggml.c:6983，经 `ggml_soft_max_ext_back`）。
`full-softmax` PASS 是实测证据：scores → softmax → PV 整条 attention
通路（mul_mat / soft_max / mul_mat）反向全通。旧的 FLASH_ATTN_EXT 是
llama.cpp 老版 fused attention 的 op，本仓库的图没用它。

## Blocker 清单（按“从 loss 倒着走先撞上谁”排序）

整图倒序第一个是 **SIGMOID**（L23 gate）；修掉它，下一个是 **GATED_DELTA_NET**
（L22，第一个 GDN 层）。各层内部：

- **Full 层（6 层）唯一 blocker：UNARY SIGMOID**（gate_sigmoid；每层 1 处）。
  其余全通：mul_mat、rms_norm、RoPE、soft_max、permute/cont/reshape/transpose、
  GLU（SWIGLU 分支，ggml.c:7106）、mul/add、get_rows、sum。
- **GDN 层（18 层）4 个 blocker**（倒序撞上顺序）：
  1. `GATED_DELTA_NET`（fused GDN 本身）；
  2. `L2_NORM`（q_l2 / k_l2，每层 2 处）；
  3. `SSM_CONV`（conv，每层 1 处）；
  4. `SIGMOID`（beta 门，每层 1 处）。
  其余全通：mul_mat、rms_norm、softplus（UNARY 覆盖）、silu、mul/add、
  view/reshape/cont、sum。
- **MUL_MAT_ID**：反向 abort 已确认，但我们的图里没用它（无 MoE / 专家路由），
  与本次整图无关。

## 绕过方向（按“先易后难，先通 full 层再攻 GDN”）

1. **SIGMOID——可零 C++、只改前向图分解**：`sigmoid(x) = 1 / (1 + exp(-x))`，
   其中 UNARY EXP、DIV、ADD、NEG 的反向全有（ggml.c:7050 UNARY 分支）。
   把 `layer_graph_nodes` 里的 `Gs` 与 `layer0_graph_nodes` 里的 `beta` 换成
   这组 supported-op 分解，full 层 6 层立即全通，GDN 层的 beta 也通。
   这是下一步最便宜的动作（改两处建图，不动 ggml、不动权重）。
2. **L2_NORM——同样可前向分解**：`l2_norm(x) = x * rsqrt(sum(x^2) + eps)`，
   SUM / SQRT / MUL 的反向全有。或手写 VJP（闭式，`dx = (dy - x·<x,dy>) / ||x||`）。
3. **SSM_CONV——可前向分解**：它是每通道沿时间维的因果卷积（核宽 4），
   可拆成 4 个移位抽头相加（view + mul + add，全 supported）。或手写 VJP
   （转置卷积，同一结构）。
4. **GATED_DELTA_NET——真正的硬骨头**：fused 递推（chunkwise 并行 + 状态
   `S ∈ R^{128×128}`）没有反向 case，llama.cpp 也没有现成实现。可选路线：
   - (a) 手写 VJP：Jacobian 只需要对 hidden 的 VJP，不需要对权重的 grad；
     但 GDN 的 VJP 仍需把递推反向展开（时间倒序 + 状态伴随），工作量最大；
   - (b) 前向分解：把 fused GDN 拆成每步 supported-op 子图（mul_mat / add /
     mul），让 `ggml_build_backward_expand` 自动生成反向——T=336 时节点数
     会膨胀（每步 ×16 头），先在小 T 上验证可行性；
   - (c) 混合：ggml 前向 + torch（CPU/GPU）重算 GDN 段反向，把 grad 注回
     ——只在 GDN 段内用 torch，整图其余部分仍走 ggml。
   在 SIGMOID 修掉之前，第 4 条不用动手：整图 expand 的下一站就是 L22 的 GDN。
5. **MUL_MAT_ID**：不用管（图里没有）。

## 附带：干净子图的反向在 Vulkan 上真能跑（mlp-mini）

- expand：fwd 11 节点 → bwd 28 节点；Vulkan 上 forward compute status=0，
  backward compute status=0；forward max_abs 5.96e-07、grad(Wd) max_abs
  1.43e-06（tol 1e-4，torch CPU autograd 为 ref）。
- 小注：bwd 图 28 个节点里 `supports_op` 判了 3 个 false（序号 14/21/24），
  但 `graph_compute` 仍返回 0——`supports_op` 在此偏保守（应为 view/累加类
  节点），compute 本身不受影响。判断能否跑以 compute status 为准。
- loss grad 的种子：expand 只建图不填值，loss 的 grad_acc 是未初始化内存；
  compute 前须手动把 loss grad 置 1（本探针做法：`tensor_set` 1 个 float），
  否则反向结果是垃圾。`ggml_graph_reset` 是另一条路，本探针没用它。

## 方法与 API（供复现）

- 本 ggml 的 `ggml_build_backward_expand(ctx, cgraph, grad_accs)` 只有 3 个参数
  （ggml.h:2811），在 grads=true 的图上原地展开；用法抄
  `tests/test-backend-ops.cpp:1702-1703,1773-1774`（`ggml_new_graph_custom`
  → `ggml_build_forward_expand` → `ggml_graph_cpy` → `ggml_build_backward_expand`）。
- **坑（第一轮全灭的原因）**：`ggml_set_param` / `ggml_set_loss` 必须在
  `ggml_build_forward_expand` **之前**调。`visit_parents_graph` 在建图时按
  PARAM flag 把叶节点分进 `nodes`（反之进 `leafs`）；事后补 flag 不重新分类，
  expand 随后以 `ggml.c:7267 GGML_ASSERT(any_params && "no trainable
  parameters found …")` abort（第一轮 13 个图探针全是这一个死法，
  rc=3221226505）。修后第二轮 14/14 按预期分流（5 PASS / 9 ABORT，各自 op
  与源码行号一一对应）。
- loss 取 `sum(logits)`（标量）；param 叶：整图 292 个（`model.uploads` 全部），
  单层为该层权重叶；随机权重 `default_rng(1234)`，真权重为 Step 2 同款 F32。
- 整图 T=8：权重加载 3.1 s，bind 135.5 ms，651 节点，权重 3,010,692,096 B，
  bind 后空闲 7367 → 4427 MiB。未跑 P100，未动 J_decode 任务，未改
  StreamMoE / llm-info-geometry / llama.cpp 任何代码，`full-model-vk.py` 一字未改。

## 文件

- `m10-backward-expand.py`（新，464 行）：`--probe <名>` 单跑一个子进程；
  `--run-all` 父进程顺序派生 14 个子进程，逐个记 returncode + stderr 里的
  op 名，写 `m10-backward-expand-output.json`。
- `m10-output-<probe>.txt`（14 个）：每探针 stdout + stderr 末 40 行。
- `m10-backward-expand-output.json`：14 探针 verdict / returncode / 秒数 / abort op。
- `m10-backward-expand.md`：本文件。PROGRESS.md §19。
