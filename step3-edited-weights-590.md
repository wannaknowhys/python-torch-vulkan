# Step 3 编辑权重版：astra_edit / dw_crit_signed_g4 在 RX 590 上的 OpenAI 风格模板解码（2026-11-27）

## 结论先行

- 4 次生成全部完成，**无截断**，think 全部闭合 step 2（空 think，3 token），与 OpenAI 风格 baseline 的行为一致。
- **astra_edit**：abc390_b FAIL 1/3（356t），abc388_b **PASS 2/2**（272t）——与 P100 模板下“翻盘 abc388_b / 打坏 abc390_b”的双面性一致，但 590 上 abc390_b 不是 2048t 截断，而是干净的 356t EOS 结束。
- **dw_crit_signed_g4**：abc390_b FAIL 1/3（323t），abc388_b FAIL 0/2（306t，TypeError）——与 P100 模板结果同分、同失败模式。
- 590 上两个编辑都没把 OpenAI 风格 baseline（390 1/3，388 0/2）往上推；失败原因与 baseline 同类：无思考的草率代码。

## 结果表（OpenAI 风格模板，plain ChatML，生成提示只到 `<|im_start|>assistant\n`，greedy，max_new_tokens 2048，BudgetForcer 照旧）

| 编辑 | abc390_b（3 个样本） | abc388_b（2 个样本） |
|---|---|---|
| astra_edit | FAIL 1/3，356t，不截断，EOS，think 闭合 step 2（3t），code 闭合 step 352，test 1 输出不匹配 | **PASS 2/2**，272t，不截断，EOS，think 闭合 step 2（3t），code 闭合 step 268 |
| dw_crit_signed_g4 | FAIL 1/3，323t，不截断，EOS，think 闭合 step 2（3t），code 闭合 step 319，test 1 输出不匹配 | FAIL 0/2，306t，不截断，EOS，think 闭合 step 2（3t），code 闭合 step 302，test 0 `TypeError: 'int' object is not subscriptable` |

对照：590 OpenAI 风格 baseline（`step3-golden.md`）：abc390_b 416t FAIL 1/3；abc388_b 382t FAIL 0/2。P100 Qwen 模板对照（`templated-edit-test.md`）：astra 390 0/3（2048t 截断）、388 2/2；dw 390 1/3、388 0/2（TypeError）。注意口径不同：590 是 OpenAI 风格（无预置空 think），P100 是 Qwen 模板（预置空 think），token 数不可直接比，只比 tests 与失败模式。

## 编辑是怎么应用到 Vulkan 权重上的

- 脚本 `step3-edited-decode-vk.py`：由 `step3-golden-decode-vk.py` 复制而来（原文件一字未改），只加 `--edit {astra,dw}` + `apply_edit()`，解码图 / 生成逻辑逐字复用；输出文件名带编辑名（`step3-openai-{astra,dw}-{task}.*`），基线 prefill 与产物未被覆盖。
- Vulkan 侧 `ALL[L]["Wd"]` 是 (3584, 1024) = HF down_proj (1024, 3584).T（F32，`load_all_weights` 的 M6/M9 约定）。编辑先在 HF 朝向的 (1024, 3584) 副本上按 P100 数学做，再转置回填 `ALL[L]["Wd"]`；只动 L15/L19 的 mlp.down_proj，进程内内存补丁，进程退出即恢复，不碰原权重文件。
- **astra**（MIT Astra，`F:\Dev\llm-info-geometry\external\astra-0.8b\astra_edit\edit.npz`）：**值替换，不是加法**。`t0_idx`/`t0_val` → L15，`t1_idx`/`t1_val` → L19；`flat[idx] = BF16(val)`，idx 为 HF (1024, 3584) 行主序平铺下标（t0 65260 条，t1 64928 条，无重复下标），val 的 uint16 是 BF16 位模式（`<<16` 转 F32）。与 `step7-08b-causal.py` 的 `apply_astra_weight_edit` 同款数学。
- **dw**（`O:\llm-info-geometry\runs\p3-edits.npz`，gamma=4.0）：**加法**。`W += dw_crit_signed_l{L}_dw × (gamma / base_gamma)` = ×1.0；dW 为 (1024, 3584) F32，每层恰好 64 列非零（65536 个非零 = 64×1024），非零列与 npz 里的 `_cols` 完全一致。与 step7 的 `apply_npz_weight_edit(variant="dw_crit_signed", gamma=4.0)` 同款数学。

## 核对数字（每层、每次运行都印）

- **astra**：L15 changed=65260/65260，max|Δ|=0.146362，‖Δ‖_F=1.7489；L19 changed=64928/64928，max|Δ|=0.214844，‖Δ‖_F=1.3988；dup_idx=0；交叉核对（编辑后 `ALL["Wd"].T` vs 从 safetensors 新加载的 HF 权重按同一数学重算）maxdiff = 0.000e+00（两层，四次运行一致）。
- **dw**：L15 nnz=65536/3670016，nz_cols=64，cols_match=True，max|dW|=0.114914，‖dW‖_F=0.8113；L19 nnz=65536，max|dW|=0.246324，‖dW‖_F=0.8457；交叉核对 maxdiff = 0.000e+00（两层，四次运行一致）。
- **解码 machinery 验证**（每次运行先 prefill 再逐 token 喂 prompt 对照，prefill 同样用编辑后权重重跑）：Top-1 一致率全部 **1.0000、0 翻转**；logits max_abs max：astra-390 1.392e-04、dw-390 1.302e-04、astra-388 1.236e-04、dw-388 1.185e-04。

## 逐项解读

1. **abc390_b 两编辑版失败原因与 baseline 同类，都是 ratio 自比较**：astra 版 `if abs(ratio - ratio) > 1e-9:`（ratio = `a[i]/a[i-1]` 每轮重算后与自身比，恒假，永远打印 `Yes`）；dw 版同样 `abs(ratio - ratio) > 1e-9`（ratio `*=` 累乘后与自身比）。样例 2（1 2 3，应为 No）失败。空 think（3 token）下两个编辑都没补上推理。
2. **astra abc388_b 2/2 通过**，代码是直接的逐 k 枚举 `max(T*(L+k))`，与 P100 模板版 astra 的翻盘一致（P100 268t，590 272t）。
3. **dw abc388_b 与 P100 同款崩法**：`L[i]` 里 L 是 `for T, L in snakes` 的 int 循环变量，`TypeError: 'int' object is not subscriptable`（P100 302t，590 306t）。
4. **与 P100 模板版 astra abc390_b 的关键差异**：P100 是 2048t 截断、代码块没闭合（0/3）；590 OpenAI 口径是 356t、EOS 正常结束、代码块在 step 352 闭合（1/3）。同一编辑、不同提示口径与硬件，截断行为不同；590 的失败是“写完了但写错”，不是“写不完”。

## 执行中的坑（已处理，两次）

- 后台启动的 venv python.exe 是个 launcher：它会再派生一个 `C:\Python311\python.exe` 子进程跑实际任务（父进程 CPU 0、空等，子进程干活；用最小 `-c "time.sleep(25)"` 复现并确认了父子关系）。前两次我误把子进程当成“服务端重放的重复进程”杀掉，导致父进程 EXIT:-1、run 在 feed/生成阶段夭折（两次：一次 gen step 64 后、一次 feed pos 0 后）。第三次起不再碰任何进程，四次运行全部一次跑完。教训：590 上凡是看到 venv python + `C:\Python311` python 成对出现，先查 ParentProcessId 再动手——父子关系是正常形态，不是重复启动。
- 另：同一时段另一 agent 的 jspace-approx `run_p1.py` 也是同样的 venv 父 + py311 子成对形态（P100 任务，未动）。

## 耗时（590，total = 加载 + 编辑核对 + prefill + 解码 bind + feed + 生成 + 评分）

| 运行 | feed | 生成 | total | 中位 ms/步 |
|---|---|---|---|---|
| astra abc390_b | 28.8 s / 344 步 | 31.8 s / 356t | 73.0 s | 81.6 |
| dw abc390_b | 28.7 s / 344 步 | 28.8 s / 323t | 69.9 s | 81.3 |
| astra abc388_b | 37.0 s / 437 步 | 24.6 s / 272t | 74.4 s | 82.5 |
| dw abc388_b | 37.1 s / 437 步 | 27.6 s / 306t | 77.6 s | 82.3 |

## 文件

- `step3-edited-decode-vk.py`（新，Step 3 解码图的编辑权重版；`step3-golden-decode-vk.py` 未动）+ `_patch_step3_edited.py`（生成它的补丁器，13 处替换，可复现）
- 每版产物：`step3-openai-{astra,dw}-{abc390_b,abc388_b}.{txt,npz}` + `-summary.json` / `-validation.json` / `-output.txt` / `-error.txt`；编辑后 prefill 对照 `step3-prefill-openai-{astra,dw}-{abc390_b,abc388_b}.npz`
- P100 未跑（任务要求只跑 590）；P100 对照数引自 `templated-edit-test.md`（Qwen 模板口径）与 `step3-golden.md`（590 OpenAI baseline）。
