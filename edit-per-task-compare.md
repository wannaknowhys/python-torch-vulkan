# 原版 / astra_edit / dw_crit_signed_g4 逐题优劣对比

> 口径：Qwen3.5-0.8B，P100 float16，greedy，max_new_tokens 2048，raw 提示（无模板）。
> baseline = step6 raw30（step6-Qwen3.5-0.8B-raw30/summary.json）；astra = step7-raw30_focus-astra_edit；
> trig_orthj = step7-raw30_focus-trig_orthj_a0.25_t0（运行时残差注入，alpha=0.25，always_steer，L15/L19 hook，**不是权重**，顺带列一栏）；
> dw_g4 = step7-raw30_focus-dw_crit_signed_g4（静态权重编辑，gamma=4.0）。
> 只列三版（baseline / astra / dw_g4）不全同的题；三版结果全一样的题已忽略。
> dw_g4 在 focus22 里只跑了 6 题（abc387_b、abc388_b、abc389_a、abc389_b、abc390_d、abc391_a），其余题 dw 栏为“未跑”。
> 数据来源：各 run 的 summary.json 逐条核对 + findings §19/§20。另附带模板两组数据（见 §3、§4）。

## 1. raw30_focus 22 题（16 道截断循环题 + 6 道原 PASS 对照题）

| 题号 | 难度 | baseline | astra_edit | dw_g4（另附 g6/g3） | trig_orthj（附带） |
|---|---|---|---|---|---|
| abc388_b | easy | FAIL 2048t 截断，test 0 输出不匹配 | **PASS 2048t（截断下通过）** | FAIL 349t 不截断，test 0 TypeError: can only concatenate tuple（g6: **PASS 355t**；g3: FAIL 336t 同款 TypeError） | **PASS 2048t（截断下通过）** |
| abc389_a | easy | PASS 275t | **FAIL 2048t 截断**，SyntaxError: unterminated string literal（对照题被打坏） | PASS 102t（g6: PASS 87t；g3: PASS 102t） | PASS 133t |
| abc389_b | easy | FAIL 2048t 截断，输出不匹配 | FAIL 1167t 不截断，输出不匹配（脱困，未翻盘） | FAIL 2048t 截断，输出不匹配（g6/g3: FAIL 2048t，IndentationError） | FAIL 2048t 截断，输出不匹配 |
| abc390_b（黄金题） | easy | PASS 257t | **FAIL 435t 不截断**，IndexError: list index out of range（黄金题被打坏） | 未跑 | FAIL 2048t 截断，输出不匹配 |
| abc391_a | easy | PASS 123t | **FAIL 2048t 截断**，SyntaxError（对照题被打坏） | PASS 123t（g6: **FAIL 2048t**，test 1 输出不匹配；g3: PASS 123t） | PASS 123t |
| abc394_c | medium | PASS 320t | **FAIL 2048t 截断**，SyntaxError（对照题被打坏） | 未跑 | FAIL 412t 不截断，test 1 输出不匹配 |

**focus22 小结（22 题）：** baseline 6/22 左右（6 道对照全过，16 道循环题 0 翻盘）；astra 3/22——唯一翻盘 abc388_b，但代价是打坏 4/6 对照题（abc389_a、abc390_b、abc391_a、abc394_c，其中 3 道变 2048t 死循环）；dw_g4 在跑过的 6 题里 2/2 保活对照题（abc389_a、abc391_a），abc388_b 干净退出截断但代码本身 TypeError 未过——**g6 才是翻盘 abc388_b 的那个（355t PASS），但 g6 打坏 abc391_a**；trig_orthj 5/22，保活 4/6 对照题（只误伤 1 道变死循环），翻盘 abc388_b（截断下通过）。

### trig_orthj 独有的脱困（主角三版全同、只列 trig 差异）

- abc388_d（medium）：baseline/astra 均 FAIL 2048t 截断 SyntaxError；trig FAIL 2048t 截断但失败原因变为输出不匹配（代码写出来了，答案错）。
- abc390_d（medium）：baseline/astra/dw 均 FAIL 2048t 截断；trig FAIL 1289t 不截断，输出不匹配。
- abc390_e（hard）：baseline FAIL 2048t 截断输出不匹配，astra FAIL 2048t 截断 SyntaxError；trig FAIL 1327t 不截断，输出不匹配。

## 2. rx590_heldout 16 题（零泄漏盲测：6 道原 PASS + 10 道死循环，AtCoder + LeetCode，与 raw30/grpo8 零重合）

| 题号 | 来源 | baseline | astra_edit | dw_g4 | trig_orthj（附带） |
|---|---|---|---|---|---|
| abc394_b | AtCoder | PASS 168t | **FAIL 2048t 截断**，SyntaxError（对照题被打坏） | PASS 181t | PASS 487t |
| abc395_a | AtCoder | PASS 179t | PASS 2048t（截断下通过） | PASS 196t | PASS 181t |
| abc396_a | AtCoder | PASS 147t | PASS 2048t（截断下通过） | PASS 174t | PASS 180t |
| abc397_a | AtCoder | PASS 110t | PASS 110t | **FAIL 2048t 截断** | **FAIL 2048t 截断** |
| sum-of-variable-length-subarrays | LeetCode | PASS 112t | **FAIL 2048t 截断**，输出不匹配（对照题被打坏） | PASS 113t | PASS 105t |
| minimum-cost-to-reach-every-position | LeetCode | FAIL 1212t 不截断，IndexError | FAIL 318t 不截断，IndexError | FAIL 315t 不截断，输出不匹配 | FAIL 209t 不截断，输出不匹配 |
| minimum-pair-removal-to-sort-array-i | LeetCode | FAIL 2048t 截断 | FAIL 2048t 截断 | FAIL 2048t 截断 | FAIL 178t 不截断，输出不匹配（trig 独有脱困） |
| zero-array-transformation-iv | LeetCode | FAIL 2048t 截断，IndentationError | FAIL 680t 不截断，IndexError（脱困，未翻盘） | FAIL 2048t 截断，输出不匹配 | FAIL 2048t 截断，输出不匹配 |

**heldout 小结（16 题）：** baseline 6/16；astra 4/16——打坏 3/6 对照题（abc394_b、sum-of-variable-length-subarrays 变 2048t 死循环；abc395_a/abc396_a 虽然 PASS 但也是截断下通过），10 道死循环 0 翻盘；dw_g4 6/16——保活 6/6 对照题（除 abc397_a 被打成 2048t 截断外，5/6 干净），10 道死循环 0 翻盘、仅 1/10 脱困；trig_orthj 6/16——保活 6/6 对照题中 5/6 干净（abc397_a 同样被打成 2048t），10 道死循环 0 翻盘、3/10 脱困，复读压得最低。

注：abc391_g（heldout）trig FAIL 913t 不截断，baseline/astra/dw 均 FAIL 2048t 截断——trig 独有脱困，未翻盘。

## 3. 带模板：Qwen 模板（P100，templated-edit-test）

模板本身预置空闭合 think，8 次生成全部 think 缺席（≈ 无思考直接写代码）。

| 题 | baseline | astra_edit | dw_g4 | trig_orthj |
|---|---|---|---|---|
| abc390_b（3 样本） | FAIL 1/3，823t | FAIL 0/3，2048t 截断，代码块未闭合 | FAIL 1/3，319t | FAIL 1/3，405t |
| abc388_b（2 样本） | FAIL 0/2，371t | **PASS 2/2**，268t | FAIL 0/2，302t，TypeError | FAIL 0/2，266t |

## 4. 带模板：OpenAI 风格模板（590，step3-edited-weights-590；P100 同模板 baseline 另跑）

模板不预置 think，think 回来了但是空的（closed=True、close_step=2，仅 3 个 token）。

| 题 | baseline（590） | astra_edit（590） | dw_g4（590） |
|---|---|---|---|
| abc390_b（3 样本） | FAIL 1/3，416t | FAIL 1/3，356t | FAIL 1/3，323t |
| abc388_b（2 样本） | FAIL 0/2，382t | **PASS 2/2**，272t | FAIL 0/2，306t，TypeError: 'int' object is not subscriptable |

注：OpenAI 模板下 astra 的 abc390_b 从 Qwen 模板的 0/3（2048t 截断）变成 1/3（356t 干净 EOS 结束）——同一编辑、不同口径，截断行为不同；失败原因两版逐字相同，都是 ratio 自比较恒假。

## 5. 总结

- **翻盘能力（abc388_b 这道循环题）：astra 最强。** raw（截断下 PASS）、Qwen 模板（2/2）、OpenAI 模板（2/2）三口径全部翻盘；dw 只有 g6 能翻（355t 干净 PASS），g4/g3 干净退出截断但代码 TypeError；trig raw 下截断通过、模板下 0/2。
- **安全性（不打坏原 PASS 对照题）：dw_g4 与 trig_orthj 最好，astra 最差。** astra 在 focus22 打坏 4/6 对照题（abc389_a、abc390_b、abc391_a、abc394_c）、heldout 打坏 2/6 干净对照（abc394_b、sum-of-variable-length-subarrays 变 2048t 死循环），全量 PASS 从 baseline 的 6/16 跌到 4/16；dw_g4 与 trig_orthj 在 heldout 保活 6/6 对照题（除 abc397_a 一道被两家同时打成 2048t 外），在 focus22 各保活 2/2（dw_g4 跑过的 6 题）/ 4/6（trig）。
- **dw_g4 的短板：** 干净退出截断 ≠ 通过。abc388_b 上 g4/g3 都是 336–349t 干净收束但代码 TypeError（tuple 拼接），只有把增益推到 g6 才干净 PASS 355t——而 g6 反过来打坏 abc391_a（2048t）。即 dw 存在“翻盘增益”与“保活”的 trade-off，没有两全的单一增益。
- **trig_orthj（运行时注入）的定位：** 全量 PASS 最高（focus22 5/22、heldout 6/16），think 闭合率最高（95.45%），复读压得最低，脱困最多（focus22 循环题 2/16 脱困、heldout 3/10），但它是运行时注入不是权重，翻盘 abc388_b 只在 raw 下成立、模板下 0/2。
- **带模板后三版拉不开差距：** Qwen 模板与 OpenAI 模板下 abc390_b 三版都是 1/3（除 astra 在 Qwen 模板下 0/3 截断），abc388_b 只有 astra 能过——模板口径下决定成败的是“有没有思考”和“代码本身对不对”，不是编辑强度。

## 来源

- findings-2026-11-24.md §19（P1）、§20（P3 + heldout）
- runs/step6-Qwen3.5-0.8B-raw30/summary.json（baseline，36 题）
- runs/step7-raw30_focus-{astra_edit,trig_orthj_a0.25_t0}/summary.json（22 题）；runs/step7-raw30_focus-dw_crit_signed_{g3,g4,g6}/summary.json（各 6 题）
- runs/step7-rx590_heldout-{baseline,astra_edit,trig_orthj_a0.25_t0,dw_crit_signed_g4}/summary.json（各 16 题）
- rx590-py-explore/templated-edit-test.md + runs/templated-edit-test/summary.json（Qwen 模板，P100）
- rx590-py-explore/step3-edited-weights-590.md（OpenAI 模板，590）
