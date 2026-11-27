# 带模板 decoding：baseline / trig_orthj / astra_edit / dw_crit_signed_g4

日期：2026-11-27；模型：Qwen3.5-0.8B，P100，torch FP16 + sdpa；greedy，max_new_tokens 2048，
BudgetForcer stop_after_code=16（step6/step7 口径）。提示 = `apply_chat_template`
（user 消息 + `add_generation_prompt=True`），其余逻辑复用 `step7-08b-causal.py`
（`apply_astra_weight_edit` / `apply_npz_weight_edit` / `StateTriggeredSteerer` /
`StreamingBudgetForcer` / `extract_code` / `run_io_tests`），只把 raw 提示换成模板提示。

脚本：`templated-edit-test.py`；输出：`templated-edit-test-output.txt`；
生成文本：`runs/templated-edit-test/<mode>/<task>.txt`；汇总：`runs/templated-edit-test/summary.json`。

## 定位：四个“编辑版本”到底是什么（只读核实）

| 版本 | 本质 | 文件 / 加载方式 |
|---|---|---|
| baseline | 未编辑原模型 | `models/Qwen3.5-0.8B` |
| trig_orthj_a0.25_t0（“我们的”） | **不是权重编辑**，是运行时残差注入：沿 `unit((I-P_J)(u_Astra))`，alpha=0.25，always_steer | 向量由 `step7.load_steering_vectors` 的同款数学现场算出（u_Astra 来自 astra npz + 模型权重 SVD；P_J 来自 jacobian-lens `J` 的 top-128 SVD 基）；L15/L19 hook 注入 |
| astra_edit | 静态 Rank-1 权重编辑（精确切除），L15/L19 `mlp.down_proj`，从 t=0 起生效 | `external/astra-0.8b/astra_edit/edit.npz`（387,619 B；keys t0_idx/t0_val/t1_idx/t1_val），内存中打补丁，跑完恢复 |
| dw_crit_signed_g4（“我们的”另一个） | 静态 Rank-1 ΔW 权重编辑，64 列有符号 `dw_crit_signed`，gamma=4.0 | `O:\llm-info-geometry\runs\p3-edits.npz`（keys `dw_crit_signed_l{15,19}_dw/_cols`），内存中打补丁，跑完恢复 |

注意：`trig_orthj` 与 `dw_crit_signed_g4` 是两个不同的“我们的”东西——前者运行时注入，
后者静态权重编辑。本次两个都跑了。

## 关键发现：模板本身就把 think 关掉了

`apply_chat_template` 渲染出的提示尾部是：

```
<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

即模板在 generation prompt 里已经放了一个**空的、已闭合的 think 块**。所以 8 次生成
全部 `closed=False / think=None`——不是模型没闭合 think，而是生成从空 think 之后才开始，
模型根本没机会（也没必要）再思考。**带模板跑 ≈ 无思考直接写代码**。这与 raw 口径完全不同：
raw 下 abc390_b 的 think 在 step 3 闭合、257t 干净通过；模板下同一任务 baseline 823t、
1/3 失败。

token 数：raw 336 → 模板 348（abc390_b）；raw 429 → 模板 441（abc388_b）。

## 结果表（8 次生成，1/8 通过）

| 模型 | abc390_b（3 个样本） | abc388_b（2 个样本） |
|---|---|---|
| baseline | FAIL 1/3，823t，不截断，有代码，test 1 输出不匹配 | FAIL 0/2，371t，不截断，有代码，test 0 输出不匹配 |
| trig_orthj_a0.25_t0 | FAIL 1/3，405t，不截断，有代码，test 1 输出不匹配 | FAIL 0/2，266t，不截断，有代码，test 0 输出不匹配 |
| astra_edit | FAIL 0/3，**2048t 截断**，代码块没闭合，SyntaxError | **PASS 2/2**，268t，不截断，有代码 |
| dw_crit_signed_g4 | FAIL 1/3，319t，不截断，有代码，test 1 输出不匹配 | FAIL 0/2，302t，不截断，有代码，TypeError: 'int' object is not subscriptable |

（`stopped_after_code` 全部 False：8 次都以 EOS 正常结束或截断，BudgetForcer 的
code-block 停表没触发——生成在代码块后还继续写解释散文，直到 EOS。）

## 逐项解读

1. **能不能输出：能。四个版本带模板都能输出代码**（`has_code_fence` 8/8）。
   没有出现 raw 下那种 think 内死循环（2048t 截断只有 astra/abc390_b 一次，且 rep8
   只有 0.038，不是复读循环，是散文漫游、代码块始终没闭合）。
2. **baseline 的失败是“无思考写出的草率代码”，不是循环**：abc390_b 的代码里
   `if a[i+1] / a[i] != a[i+1] / a[i]`——拿比值跟它自己比，恒为 False，
   `is_geometric` 永远 True，只过了输出 "Yes" 的那个样本（1/3）。abc388_b 同样
   0/2 输出不匹配。模板消灭了 think 循环，代价是推理质量。
3. **astra_edit：一半神一半鬼，跟 raw 历史完全一致**。abc388_b 2/2 通过（raw 下它也
   是唯一翻盘 abc388_b 的）；但 abc390_b 被打成 2048t 截断、代码都没写完
   （SyntaxError）——raw 下它打坏干净对照题（abc389_a、abc391_a 全变 2048t）的
   副作用，在模板下重现，只是换了一道受害题。
4. **trig_orthj：无伤害，也无收益（在这两题上）**。两题成绩与 baseline 完全相同
   （1/3、0/2，同一个失败测试号），但输出更短（405t vs 823t；266t vs 371t），
   尾部 a19 从 -1.52 回升到 -0.61（abc390_b），引导全程激活（404/404 步、
   265/265 步）。它没把无思考的草率代码修好——这本来也不是它设计要修的
   （它是破循环的，不是补推理的）。
5. **dw_crit_signed_g4：与 baseline 持平或更差**。abc390_b 同样 1/3；abc388_b
   从“输出不匹配”变成运行时 TypeError（`'int' object is not subscriptable`），
   代码本身写崩了。输出最短（319t / 302t）。

## 结论

- 带模板下两个编辑版**都能输出**，但“能输出 ≠ 能通过”：8 次里只有 astra_edit
  的 abc388_b 通过。
- 模板改变了失败模式：raw 下的敌人是 think 内死循环，模板下的敌人是
  **无思考的草率代码**。trig_orthj 破循环的能力在这里用不上（没有循环可破），
  astra 的“翻盘 abc388_b / 打坏干净题”双面性则原样保留。
- 如果目标是“带模板也能通过”，光靠这两个编辑不够——需要的是让模型在模板下
  恢复思考（例如模板不预置空 think、或显式要求先想再写），而不是再调编辑强度。
  这是下一步的方向建议，未执行。

## 附：执行中的两个坑（已处理）

- `step7.load_steering_vectors` 要求 raw30 的 `summary.json` 与 `*.npz` 同目录，
  但搬家后 F: 只剩 `summary.json` + txt，npz 在 O:（36 个）。本脚本改用
  `load_minimal_vecs()`：只复现它里面 u_Astra 与 trig_orthj 的同款数学
  （astra npz + 模型权重 SVD；J 的 top-128 SVD 基），不碰 `-w_loop`
  （不需要 raw30 npz）。
- 首次启动的 MCP 调用没回包，但主机进程实际已起（P100 46% 占用）；核查日志后
  确认没有重复启动。第二次是路径问题崩溃后重起，旧 PID 已退出、P100 空闲，
  不存在双跑。
