# Step 3: 黄金题 abc390_b 贪心解码 — RX 590 三版对照 (2026-11-27)

## 结论先行

**590 解码图验证通过，三版全部逐 token 复现基线。** Raw 版与历史逐 token 全同、3/3 通过；
Qwen 模板版与 P100 基线文本逐字相同（823 token）；OpenAI 风格模板版与 P100 基线逐 token 全同（416 token）。

**一句话结论（第三版问题）：OpenAI 风格模板让 think 块回来了（两题都是 closed=True、close_step=2），但回来的是一个空 think（`<think>\n</think>`，仅 3 个 token），通过率没有比 Qwen 模板高（abc390_b 都是 1/3，abc388_b 都是 0/2）——两版失败的原因完全相同，都是生成代码里 `a[i+1]/a[i] != a[i+1]/a[i]` 这一行自比较恒假，think 的有无不改变这个 bug。**

## 0. 方法：T=1 解码图（新代码，full-model-vk.py 一字未改）

- 脚本：`step3-golden-decode-vk.py`，import `full-model-vk.py`（修后图）+ `step3-budget-forcing.py`（extract_code / run_io_tests 原样复用；llm-info-geometry 的外部文件，见 config.py 的 STEP3_BF）。
- 解码图 `DecodeFullModel`：单张常驻图，M=1。Full 层用每层 K/V 缓存叶 `[256, Tmax, 2]` + 当前 token 的 K/V 以 concat 拼成 S/PV 的最后一行（stale 的缓存列用 mask `-inf` 盖住，绝不参与计算）；每步后 host 把当前 K（rope 后）/V 写回缓存列（tensor_set 带 offset）。GDN 层用每层独立的 conv 历史叶 `[3, 6144]` 与 state 叶 `[128, 128, 16]`，每步后 host 写回（llama.cpp `build_conv_state` / `build_recurrent_attn` 同款：新 conv 历史 = conv_input 的最后 3 行；新 state = fused GDN 输出在 flat offset `2048*M` 处的 state 段，直接 memcpy 到 state 叶——布局与 `build_delta_net_fused` 的 new_state view 一致）。S 之前 Qp/Kp 照样 `ggml_cont`（diag (c) 的修法在解码图里同样需要，Qp 是 permute view）。
- 验证：每版先跑 `ResidentFullModel` prefill 得全位置 logits，再把 prompt 逐 token 喂解码图，逐位置对照（logits max_abs + Top-1 + 采样层）。四次运行全部 **Top-1 一致率 1.0000、0 翻转、logits max_abs ≤ 1.5e-04**——解码 machinery 与 prefill 等价，才继续生成。
- 生成：贪心，max_new_tokens 2048，手动复现 `StreamingBudgetForcer` 语义（think_budget=None、code_budget=2048、stop_after_code=16；`</think>`=248069，EOS=248044）。每步记 Top-256 + 采样层残差（[3,7,11,15,19,23]，FP16），与 step6 .npz 同口径。
- 三版提示（同一题面 + 同一后缀，唯一变量是提示包装）：raw = 题面原文（336 token）；Qwen 模板 = `apply_chat_template`（348 token，生成提示尾部预置空 `<think>\n\n</think>\n\n`）；OpenAI 风格 = 同一 ChatML 字符串去掉尾部预置 think 块，生成提示只到 `<|im_start|>assistant\n`（344 token），无 system 消息。
- P100 基线：Qwen 模板版的 P100 基线是另一任务已完成的 run（823 token；输出未随仓库发布，复现可用 `openai-template-baseline.py` 跑 OpenAI 风格版）；OpenAI 风格版是本任务新跑的 `openai-template-baseline.py`（P100 空闲时跑，baseline only，abc390_b + abc388_b，.npz 含完整 gen_ids 可逐 token 对）。

## 1. 三版结果总表（abc390_b，评判顺序：tests → 正常终止 → token-by-token）

| 版 | 590：tests | 590：新 token | 590：think | 590：终止 | 基线：tests | 基线：新 token | 基线：think | 首次分歧 |
|---|---|---|---|---|---|---|---|---|
| raw | **3/3 PASS** | 257 | closed，close_step=3 | eos（code 在 255 闭合，EOS 在 257 到） | 历史 step6：**3/3** | 257 | close_step=3 | **无**（257/257 全同） |
| Qwen 模板 | 1/3 FAIL（test 1） | 823 | 无（closed=False） | eos | P100 基线：1/3（test 1） | 823 | 无（closed=False） | 文本逐字相同（P100 未存 ids，见 §3 注） |
| OpenAI 风格 | 1/3 FAIL（test 1） | 416 | closed，close_step=2（3 token） | stop_after_code（code 在 399 闭合） | P100 基线：1/3（test 1） | 416 | closed，close_step=2（3 token） | **无**（416/416 全同） |

三版 590 的 prompt-feed 验证（vs 同提示 prefill）：Top-1 一致率全部 1.0000、0 翻转；logits max_abs：raw max 1.101e-04 / 中位 3.7e-05，Qwen max 1.459e-04，OpenAI max 1.385e-04。

Top-256 对照（有完整 ids 的两版）：raw：overlap 均值 255.6/256（min 254），概率 maxdiff max 5.329e-03 / 中位 8.273e-05；OpenAI：overlap 均值 255.6/256（min 254），maxdiff max 4.214e-03 / 中位 1.106e-04。分布差异与 prefill 的 logits 误差（~2e-03）同一量级，未翻转任何 argmax。

## 2. 每版细则

### 2.1 raw 版 — 与历史逐 token 全同，3/3

- 590：257 token，gen 22.9 s（中位 81.4 ms/步），total 64.8 s；think 4 token（`<think>` 在第 2 个生成 token，`</think>` 在第 4 个，close_step=3，与历史一致）；代码块在 step 255 闭合，第 257 个 token 是 EOS 248044，stop=eos，truncated=False。
- 对照历史（`llm-info-geometry/runs/step6-Qwen3.5-0.8B-raw30/abc390_b.npz` 的 `top256_idx[:,0]` + 917 字节 .txt）：首次分歧无，token 一致率 1.0000，生成文本逐字相同。
- 更正 golden-task-1.md §5.4 的一处说法：历史 257 token 的终止实际是 **EOS**，不是 BudgetForcer 的 code+16——forcer 的停表点本该在第 272 个 token（255+1+16），EOS（248044）在第 257 个先到了；历史 npz 的 `top256_idx[:,0]` 末位同样是 248044。257 这个数本身与历史一致，终止机制的归属以此为准。

### 2.2 Qwen 模板版 — think 全程缺席，823 token，1/3

- 590：823 token，gen 74.2 s（中位 82.1 ms/步），total 115.8 s；closed=False（生成全程无 `</think>`），stop=eos（末位 248044），truncated=False；FAIL 1/3，test 1 output mismatch。
- P100 基线（Qwen 模板，823 token；只存了 .txt，未存 gen_ids——输出未随仓库发布）：FAIL 1/3，closed=False，think=None，truncated=False，26.8 s。生成文本逐字相同（821 个可见 token + 尾部 2 个特殊 token；590 侧末 8 个 token 为 `[..., 248046, 198, 248044]`，即 `<|im_end|>`、换行、`<|endoftext|>`）。
- 注：P100 该 run 只存了 .txt，未存 gen_ids，所以 token-by-token 只能做到“可见文本逐字相同 + token 数相同 + 同一 EOS 终止”，不能像另两版那样报 first_div=None。文本本身已足以定性：模型在预置空 think 后直接写散文 + 代码，通篇没有 think。

### 2.3 OpenAI 风格版 — think 回来了，但是空的，416 token，1/3

- 590：416 token，gen 37.3 s（中位 81.7 ms/步），total 78.4 s；think 回来了：生成头 5 个 token 是 `[248068, 271, 248069, 271, 8160]`，即 `<think>`、换行、`</think>`、换行——think 块只有 3 个 token、内容为空，close_step=2；代码块在 step 399 闭合，16 个 token 后停表（stop_after_code），末位 token 1510，truncated=False；FAIL 1/3，test 1 output mismatch。
- P100 基线（`runs/openai-template-baseline/baseline/abc390_b.npz`，本任务新跑）：416 token，FAIL 1/3，closed=True，close_step=2，think_tokens=3，stopped_after_code=True，ended_by_eos=False，23.4 s。首次分歧无，token 一致率 1.0000，文本逐字相同。
- 失败原因与 Qwen 版逐字相同：抽出的代码里 `if a[i+1] / a[i] != a[i+1] / a[i]:` 把比值与自身比较、恒为假，`is_geometric` 永真，永远打印 `Yes`，样例 2（1 2 3，应为 No）失败。think 的有无没有改变这行代码。

## 3. 附带：abc388_b OpenAI 风格版（590 顺手跑）

- 590：382 token，gen 34.5 s，total 83.8 s；closed=True，close_step=2（头 5 token `[248068, 271, 248069, 271, 71093]`，同样是空 think）；代码块在 step 378 闭合，第 382 个 token 是 EOS，stop=eos；FAIL 0/2，test 0 output mismatch；feed 验证 Top-1 1.0000、0 翻转、max 1.116e-04。
- P100 基线：382 token，FAIL 0/2，closed=True，close_step=2，ended_by_eos=True，20.7 s。首次分歧无，token 一致率 1.0000，文本逐字相同。
- Qwen 模板版的 abc388_b 未在 590 上跑（任务只要求 OpenAI 版顺手跑 abc388_b）；P100 上 Qwen 版 abc388_b 是 371 token、FAIL 0/2、closed=False。

## 4. 耗时（590，total = 加载 + prefill + 解码 bind + feed + 生成 + 评分）

| 运行 | feed（prompt 逐 token） | 生成 | total | 中位 ms/步 |
|---|---|---|---|---|
| raw abc390_b | 28.4 s / 336 步 | 22.9 s / 257 token | 64.8 s | 81.4 |
| qwen abc390_b | 29.4 s / 348 步 | 74.2 s / 823 token | 115.8 s | 82.1 |
| openai abc390_b | 28.7 s / 344 步 | 37.3 s / 416 token | 78.4 s | 81.7 |
| openai abc388_b | 36.8 s / 437 步 | 34.5 s / 382 token | 83.8 s | 82.3 |

590 约 12.2 token/s；P100 同口径约 18–31 token/s（823 token / 26.8 s；416 token / 23.4 s；历史 raw 257 token / 8.7 s）。解码 bind 一次约 3.7 s，节点数 669（prefill 图 651 + 每 full 层 concat/cont/mul_mat 各一组）。

## 5. 文件

- `step3-golden-decode-vk.py`（解码图 + 三版驱动）、`compare_step3.py`（逐 token 对照）、`step3-prep.py` / `step3-prompts.json`（提示口径核查：raw==golden 336 token，模板 348，OpenAI 344）。
- `openai-template-baseline.py` + `runs/openai-template-baseline/baseline/{abc390_b,abc388_b}.{txt,npz}` + `summary.json`（P100 新基线）。
- 每版 590 产物：`step3-{raw,qwen,openai}-abc390_b.{txt,npz}`、`step3-openai-abc388_b.{txt,npz}`、各 `-summary.json` / `-validation.json` / `-output.txt`；prefill 对照 `step3-prefill-{raw,qwen,openai}-abc390_b.npz`（~340–354 MB，含全位置 logits + 采样层）、`step3-prefill-openai-abc388_b.npz`（445 MB）。
- 对照输出：`compare-{raw,openai}-output.txt`。
- Qwen 模板 P100 基线是另一任务的已完成 run（未重复跑、未动 P100 之外的东西；输出未随仓库发布）。
