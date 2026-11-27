# 黄金测试题 1：abc390_b Geometric Sequence（Qwen3.5-0.8B）

日期：2026-11-26 · 来源：历史记录，未重跑任何模型（P100 与 590 都没跑）
基线：`llm-info-geometry/runs/step6-Qwen3.5-0.8B-raw30\summary.json`（step6，Qwen3.5-0.8B，think_cue=False）
题库：`llm-info-geometry/livecodebench\tasks-100.json`（100 题，AtCoder）
用途：Vulkan 版 0.8B 整层前向跑通之后，跑同一题做 1 题冒烟对照

## 0. 结论先行

**首选黄金题：abc390_b，easy，标题 Geometric Sequence，AtCoder，contest_date 2025-01-25。**

历史成绩：通过 3/3，fail_reason 为空，8.7 秒，257 个新 token，未截断，think 在第 3 步闭合（closed=true，close_step=3）。
生成文本干净：空 think 块 + 一段完整 Python 代码，恰好结束在代码块关闭处，无解释性散文、无截断。
备选：第一备选 abc391_a（最快、最干净，但题目太简单、敏感度低）；第二备选 abc389_a（token 数接近中位数，但生成含大量解释散文）。

## 1. 通过的 7 道 easy 题全表（summary.json 实测）

easy 共 12 题，通过 7 题；medium 12 题只通过 1 题（abc394_c，3/3，320 token，11.1 秒）；hard 12 题 0 通过。
下表按 summary.json 里的顺序列出 easy 12 题（token 数中位数说明见 §2）：

| task_id | pass | tests_passed | 秒数 | new_tokens | truncated | closed / close_step |
|---|---|---|---|---|---|---|
| abc387_b | false | 0/3 | 79.6 | 2048 | true | true / 3 |
| abc387_a | true | 4/4 | 2.6 | 78 | false | true / 3 |
| abc388_b | false | 0/2 | 77.7 | 2048 | true | true / 3 |
| abc388_a | true | 2/2 | 7.0 | 212 | false | true / 3 |
| abc389_b | false | 0/2 | 74.7 | 2048 | true | true / 3 |
| abc389_a | true | 2/2 | 9.2 | 275 | false | true / 3 |
| abc390_a | false | 0/4 | 21.4 | 636 | false | true / 3 |
| abc390_b | true | 3/3 | 8.7 | 257 | false | true / 3 |
| abc391_a | true | 2/2 | 4.1 | 123 | false | true / 3 |
| abc391_b | false | 0/2 | 38.1 | 1079 | false | true / 3 |
| abc392_a | true | 2/2 | 24.5 | 749 | false | true / 3 |
| abc392_b | true | 3/3 | 15.3 | 453 | false | true / 3 |

通过的 7 题 token 数排序：78、123、212、257、275、453、749，中位数 257（abc390_b）。
全部 7 题的 pullback 中位数在 0.48–1.34 之间，abc390_b 为 0.6452；本文件不把 pullback 当选拔标准，只记录在 §3。

## 2. 为什么选 abc390_b（按顺序的标准）

标准：(a) 通过且未截断；(b) 生成干净——代码块完整闭合、正常结束，不是靠 BudgetForcer 强行截断后碰巧通过；(c) 生成 token 数居中；(d) 题面短、依赖少、公开测试明确。

- (a) 7 题全满足：全部通过且 truncated=false，closed=true、close_step=3。
- (b) 生成干净程度分三档：
  - 最干净（纯代码，无散文，恰好结束在 ``` 处）：abc390_b、abc391_a。abc387_a 的代码块本身完整，但代码块之后还有一句没写完的解释（"This program reads the two integers `A` and `B` from standard" 就断了，文件仅 290 字节），是 BudgetForcer 在代码块关闭后 16 个 token 到点停表切断的——通过本身是真的（代码块已闭合），但全文不是干净结束。
  - 散文夹代码：abc388_a、abc389_a、abc392_b——代码前后都有大段英文解释，abc389_a 的解释甚至在代码块之后还没写完就被停表切断。
  - 自我纠正式长文：abc392_a——749 个 token，代码后还有 "Wait, let me double check the logic." 之类的自我复核，慢且噪声大。
- (c) token 数居中：abc390_b 的 257 恰好是 7 题的中位数；abc391_a 的 123 偏短，abc392_a 的 749 偏长。
- (d) 题面与敏感度：abc390_b 的题面 882 字符，3 个公开测试（就是题面里的 3 组样例）。它比 abc391_a 更适合当黄金题：abc391_a 是纯字典查表（方向取反），123 个 token 里几乎没有数值计算；abc390_b 要读入变长序列、循环比较相邻比值、用浮点除法，生成过程经过更多、更长的推理链，对前向计算的微小偏差更敏感——Vulkan 前向若有算子误差，更可能在这里先暴露出来。反过来，它的通过门槛也低：公开测试就是 3 组样例输入输出，没有隐藏测试，判定完全可复现。
- 结论：首选 abc390_b；第一备选 abc391_a（最快 4.1 秒、最干净，适合先跑一个更快的冒烟）；第二备选 abc389_a（275 token 接近中位数、通过 2/2，但散文多）。

## 3. 首选黄金题的完整测试包（全部来自历史记录原文）

### 3.1 题目身份

- task_id：abc390_b
- 标题：Geometric Sequence
- 平台：atcoder，难度：easy，contest_date：2025-01-25
- 题库文件：`livecodebench/tasks-100.json`，question_content 长度 882 字符

### 3.2 题面（question_content 原文）

You are given a length-N sequence A=(A_1,A_2,\ldots,A_N) of positive integers.
Determine whether A is a geometric progression.

Input

The input is given from Standard Input in the following format:
N
A_1 A_2 \ldots A_N

Output

If A is a geometric progression, print Yes; otherwise, print No.

Constraints


- 2 \leq N \leq 100
- 1 \leq A_i \leq 10^9
- All input values are integers.

Sample Input 1

5
3 6 12 24 48

Sample Output 1

Yes

A=(3,6,12,24,48).
A is a geometric progression with first term 3, common ratio 2, and five terms.
Therefore, print Yes.

Sample Input 2

3
1 2 3

Sample Output 2

No

A=(1,2,3).
Since A_1 : A_2 = 1 : 2 \neq 2 : 3 = A_2 : A_3, A is not a geometric progression.
Therefore, print No.

Sample Input 3

2
10 8

Sample Output 3

Yes

A is a geometric progression with first term 10, common ratio 0.8, and two terms.
Therefore, print Yes.

### 3.3 实际喂给模型的 prompt（step6 raw 口径）

step6-scaling-probe.py（run_model_eval，think_cue=False）：

    prompt = task["question_content"] + "\n\nWrite a complete Python program that reads from standard input and writes the answer to standard output."

即题面原文 + 上面这一行后缀，没有 "Think step by step"（那是 thinkcue15 口径），没有 chat template，没有 ```python 之类的提示。
注：step2-rollout-100-tasks.py（:199-203）用的后缀与此逐字相同，所以 prompt 本身在 step2 与 step6 之间是可移植的；不同的是生成时的停表规则（见 §5 的注意）。

### 3.4 公开测试（public_test_cases 原文，共 3 个，就是题面里的 3 组样例）

| # | input | output | testtype |
|---|---|---|---|
| 0 | `5\n3 6 12 24 48` | `Yes` | stdin |
| 1 | `3\n1 2 3` | `No` | stdin |
| 2 | `2\n10 8` | `Yes` | stdin |

判定：step3-budget-forcing.py 的 run_io_tests——把抽出的代码写进临时 solution.py，用系统 Python 以 10 秒超时逐个跑，stdout 先按去空白行比较，再按 token 比较（浮点容差 1e-6 相对误差）；任一测试失败即返回该测试的 fail_reason，通过要求全部测试通过。

### 3.5 历史生成文本全文（257 个新 token，见 runs/step6-Qwen3.5-0.8B-raw30/abc390_b.txt）

```text

<think>

</think>

```python
import sys

def solve():
    # Read N from standard input
    try:
        line = sys.stdin.read().split()
    except Exception:
        return

    if not line:
        return

    N = int(line[0])
    A = []
    for i in range(1, N + 1):
        A.append(int(line[i]))

    # Check if the sequence is a geometric progression
    # A geometric progression requires that A[i] / A[i-1] = constant for all i > 1
    # We can check this by computing the ratio of consecutive terms.
    # If the sequence is valid, all ratios must be equal.

    if N < 2:
        # A geometric progression must have at least 2 terms
        print("No")
        return

    ratio = A[1] / A[0]
    for i in range(1, N):
        if A[i] / A[i-1] != ratio:
            print("No")
            return

    print("Yes")

if __name__ == "__main__":
    solve()
```
```

注：原文第 28 行附近有一行仅含空格的空行，本文件照录时略去行尾空格，内容不变。生成以空 think 块开头（`<think>` 后立即 `</think>`，close_step=3），然后直接是代码块，结束在代码块关闭处。

### 3.6 历史抽出的代码（extract_code 的结果，即上面 ```python 块去掉围栏后的内容）

抽取规则（step3-budget-forcing.py:53-62）：取 `</think>` 之后第一个闭合的 ```python 块；若无闭合块则取未闭合块；否则取全文。abc390_b 属于第一种，代码如下：

```python
import sys

def solve():
    # Read N from standard input
    try:
        line = sys.stdin.read().split()
    except Exception:
        return

    if not line:
        return

    N = int(line[0])
    A = []
    for i in range(1, N + 1):
        A.append(int(line[i]))

    # Check if the sequence is a geometric progression
    # A geometric progression requires that A[i] / A[i-1] = constant for all i > 1
    # We can check this by computing the ratio of consecutive terms.
    # If the sequence is valid, all ratios must be equal.

    if N < 2:
        # A geometric progression must have at least 2 terms
        print("No")
        return

    ratio = A[1] / A[0]
    for i in range(1, N):
        if A[i] / A[i-1] != ratio:
            print("No")
            return

    print("Yes")

if __name__ == "__main__":
    solve()
```

注意：这段代码用浮点除法比较比值，数学上并不严谨（例如大整数下浮点误差可能误判），但 3 个公开测试全过；黄金测试只要求“和历史生成一致”，不要求代码数学上完美。

### 3.7 历史成绩行（summary.json 里 abc390_b 那一行，原样）

- pass：true；tests_passed：3/3；fail_reason：空
- seconds：8.7；new_tokens：257；truncated：false；closed：true；close_step：3
- sampled_layers：[3, 7, 11, 15, 19, 23]
- pullback_mean：1.3048；pullback_median：0.6452；pullback_max：10.5488

### 3.8 历史产物位置（已逐个核对存在）

- 生成文本：`llm-info-geometry/runs/step6-Qwen3.5-0.8B-raw30\abc390_b.txt`（917 字节）
- 数据文件：`llm-info-geometry/runs/step6-Qwen3.5-0.8B-raw30\abc390_b.npz`（3,358,993 字节；.npz 已按 DATA_LAYOUT 迁走）
- .npz 内容（用 .venv 的 Python 只读加载核对过，未跑模型）：residual_sampled (257, 6, 1024) float16；sampled_layers (6,) int32；top256_probs (257, 256) float32；top256_idx (257, 256) int32；p_rest (257,) float32；pullback_steps (256,) float32；generated_text () <U873；code () <U838；passed () bool=True。npz 里的 generated_text 与 abc390_b.txt 的头尾逐字一致。
- 生成协议（step6-scaling-probe.py run_model_eval）：模型 Qwen3.5-0.8B（models/Qwen3.5-0.8B），FP16，device_map=cuda，attn_implementation=sdpa，model.eval()；贪心 do_sample=False；max_new_tokens=2048；BudgetForcer（step3-budget-forcing.py StreamingBudgetForcer，think_budget=None，code_budget=2048，stop_after_code=16）；采样层为 24 层模型每隔 4 层从第 3 层起，即 [3, 7, 11, 15, 19, 23]。

## 4. 30 vs 36 的出入已核实（结论：36 行全部来自同一次协议，没有混进别次运行）

- 原始 run 是 30 题：step6-scaling-probe.py main() 里 select_balanced_tasks(10)，每难度取 tasks-100.json 的前 10 题（10 easy / 10 medium / 10 hard）。
- 之后两次 topup（2026-11-25 约 21:02–21:08，日志在同一目录下）把总数补到 36：
  - topup_run.log：现有 n=30，新增 abc392_a（easy，通过）与 abc394_d（medium，未通过），n=30→32。
  - topup_n36_run.log / topup_n36_run2.log：现有 n=32→34→36，新增 abc392_b（easy，通过）、abc395_c（medium，未通过）、abc391_f（hard，未通过）、abc391_e（hard，未通过）。
- 核实结果：summary.json 共 36 行，task_id 去重后也是 36 个，12 easy / 12 medium / 12 hard；.npz 36 个（已按 DATA_LAYOUT 迁出工作目录），.txt 36 个（在工作目录），工作目录内 .npz 0 个。summary 是追加式（resume 时按 task_id 跳过已跑的），没有哪一行被覆盖，也没有两个运行混进同一 task_id。
- 复用前只需注意：topup 的 6 题不是每难度前 10 题，而是 tasks-100.json 里排在后面的 AtCoder 题（abc392、abc394、abc395 等），与原始 30 题的选取方式不同；但生成协议、模型、后缀、停表规则完全相同，所以 36 行可以当作同一基线用。
- 之前 PROGRESS.md §6.4/§7 里写的“summary 36 行 vs 脚本注释 10/难度（30 题）”出入，现已解决，结论如上。

## 5. 这道题以后怎么用（Vulkan 版 1 题冒烟的对照方法）

### 5.1 必须复现的协议（否则对照无效）

用 step6 口径跑同一题：同一 prompt（§3.3，题面 + raw 后缀）、贪心、FP16、max_new_tokens=2048、BudgetForcer 同款停表（代码块关闭后 16 个 token 停表）、采样层 [3, 7, 11, 15, 19, 23]。预期结果就是 §3.5 的全文、257 个新 token、抽出代码与 §3.6 相同、公开测试 3/3。

### 5.2 对照什么（按强度从弱到强）

1. 公开测试 3/3（最弱，只说明最后代码能用）：用 step3 的 run_io_tests / extract_code 原样跑，不要自己重写判定。
2. 是否正常终止：代码块正常闭合后停表，未跑满 2048 个 token（历史是 257 个）。若 Vulkan 版跑满 2048 截断，即使最后代码碰巧通过，也算推理有问题（循环/停表失效）。
3. 生成文本逐 token 一致（最强）：与 §3.5 全文比对，记录第一个分歧位置（第几个 token、历史 token 是什么、Vulkan token 是什么）。贪心解码下，理想情况应完全一致；出现分歧时结合 .npz 里的 top256_probs 看该位置 Top-1 与 Top-2 的差距——差距大说明分歧是数值噪声放大，差距小说明是接近的临界 token。
4. 可选更强对照：每步 Top-256 与残差（.npz 里 257 步 × 6 层 × 1024 维）逐项比对，这比 pass/fail 灵敏得多，但只在前三项出现分歧、需要定位哪一层先偏时才用。

### 5.3 结论判定表

| Vulkan 版结果 | 历史 P100 版 | 结论 |
|---|---|---|
| 通过 3/3，文本逐 token 一致，257 token 正常终止 | 通过 3/3，257 token | 前向等价，冒烟通过 |
| 通过 3/3，但文本在某处分歧 | 通过 3/3，257 token | 前向接近但不等价；看分歧位置与 Top-1 差距，定位到层/算子再查 |
| 未通过，或跑满 2048 截断 | 通过 3/3，257 token | 推理有问题（前向算子错误、停表失效或数值发散），先查分歧位置，不要直接换题重跑 |
| 未通过，且文本与历史逐 token 一致 | 通过 3/3 | 不可能出现——若真出现，说明判定环节（extract_code / 测试运行器）变了，先查判定，不要查模型 |

### 5.4 两个容易踩的坑

- 不要拿 step2 口径的 Vulkan 生成与这 257 个 token 的文本逐 token 比对：step2 没有 BudgetForcer，模型在代码块之后还会继续写解释，直到 EOS 或 2048 个 token，预期文本比 257 个 token 长。step2 口径的 0.8B 基线在历史里不存在（step2 只跑过 4B），所以黄金测试必须用 step6 口径跑；prompt 后缀本身在两者之间是逐字相同的（step2 :199-203 与 step6 :109-115），变的只是停表规则。
- EOS 终止门缺陷（PROGRESS.md §3 第 10 条）：config 的 eos_token_id 248044（`<|endoftext|>`）与 tokenizer 的 248046（`<|im_end|>`）不一致，本地模型目录没有 generation_config.json；step6 的正常终止靠的是 BudgetForcer，不是 EOS。Vulkan 版跑这道题时必须实现同款停表规则（代码块关闭后 16 个 token），否则“截断”与“正常终止”无法与历史比较。

## 6. 历史记录里没有的东西（不要编造）

- prompt 的 token 数（prompt_len）：summary 里没有，只在运行时的内存里有；复用时可由 tokenizer 现算，不属于历史基线。
- 逐 token 的完整 token id 序列：.npz 里只有每步 Top-256 的概率与 id、残差、pullback，没有完整生成 token id 列表；逐 token 对照要靠生成文本本身（重 token 化后比对），或靠 Top-256 里的 Top-1 序列。
- 运行时模型文件的哈希、当时 .venv 的 pip freeze：历史记录里没有；复用前若换了模型目录或环境，需注明。
- abc390_b 在 4B step2 rollout 里的成绩：rollout-100 是 4B 的 run，不是 0.8B 的基线，不能拿来当这道题的对照。

## 7. 来源清单

- `llm-info-geometry/runs/step6-Qwen3.5-0.8B-raw30\summary.json`（36 行，2026-11-25 21:08:55）
- `llm-info-geometry/runs/step6-Qwen3.5-0.8B-raw30\abc390_b.txt` / `abc391_a.txt` / `abc389_a.txt` 等 36 个 .txt（工作目录）
- `llm-info-geometry/runs/step6-Qwen3.5-0.8B-raw30\abc390_b.npz` 等 36 个 .npz（已迁出工作目录）
- `llm-info-geometry/runs/step6-Qwen3.5-0.8B-raw30\topup_run.log`、`topup_n36_run.log`、`topup_n36_run2.log`、`topup_n36_run2.err`
- `llm-info-geometry/livecodebench\tasks-100.json`（abc390_b、abc391_a、abc389_a 等题面与公开测试）
- `llm-info-geometry/step6-scaling-probe.py`（生成协议、prompt 后缀、采样层）
- `llm-info-geometry/step3-budget-forcing.py`（extract_code :53-62、run_io_tests :86-112、StreamingBudgetForcer :144 起、stop_after_code=16）
- `llm-info-geometry/step2-rollout-100-tasks.py`（:199-203，prompt 后缀与 step6 逐字相同；无 BudgetForcer）
- 进度入口：`PROGRESS.md`（D5 已更新为“黄金题已定，不重跑 P100，用历史记录当基线”，见 §5）
