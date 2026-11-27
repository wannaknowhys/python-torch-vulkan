
## 17. Step 3：黄金题 abc390_b 贪心解码 — 590 三版对照全部逐 token 复现基线（2026-11-27）

- **Verdict：PASS。** 详见 [step3-golden.md](sandbox://workspace/rx590-py-explore/step3-golden.md)。T=1 解码图一次建成、一次通过；三版（raw / Qwen 模板 / OpenAI 风格）全部逐 token 复现各自基线，无分歧。
- **解码图（新文件 `step3-golden-decode-vk.py`，`full-model-vk.py` 一字未改）**：单张常驻图 M=1，669 节点。Full 层每层 K/V 缓存叶 `[256, Tmax, 2]` + 当前 token K/V 以 concat 拼成 S/PV 最后一行（stale 缓存列 mask `-inf` 盖住）；每步后 host 把当前 K（rope 后）/V 写回缓存列。GDN 层每层独立 conv 历史叶 `[3, 6144]` + state 叶 `[128, 128, 16]`，每步后 host 写回（新 conv 历史 = conv_input 最后 3 行；新 state = fused GDN 输出 flat offset `2048*M` 处的 state 段 memcpy）。S 前 Qp/Kp 照样 `ggml_cont`。
- **验证（每版先 prefill 再逐 token 喂 prompt 对照）**：四次运行 Top-1 一致率全部 **1.0000、0 翻转**，logits max_abs max 1.101e-04（raw）/ 1.459e-04（Qwen）/ 1.385e-04（OpenAI 390）/ 1.116e-04（OpenAI 388）。
- **三版 abc390_b**：raw 257 token **3/3 PASS**，think close_step=3，与历史逐 token 全同（first_div=None，Top-256 overlap 均值 255.6/256，文本逐字相同）；Qwen 模板 823 token FAIL 1/3，think 全程缺席（closed=False），与 P100 基线文本逐字相同；OpenAI 风格 416 token FAIL 1/3，think 回来了但为空（`<think>\n</think>`，close_step=2，3 token），与 P100 基线逐 token 全同（first_div=None）。附带 abc388_b OpenAI 版：382 token FAIL 0/2，同样逐 token 全同。
- **第三版结论**：OpenAI 风格模板让 think 块回来了（两题 closed=True、close_step=2），但通过率没有比 Qwen 模板高（abc390_b 都是 1/3，abc388_b 都是 0/2）——两版失败原因逐字相同，都是生成代码 `a[i+1]/a[i] != a[i+1]/a[i]` 自比较恒假。
- **更正 golden-task-1.md §5.4**：历史 257 token 的终止实际是 EOS（末位 token 248044，历史 npz 与 590 run 一致），不是 BudgetForcer 的 code+16（forcer 停表点本该在 272）。
- **耗时**：590 中位 ~82 ms/步（~12.2 token/s）；total：raw 64.8 s、Qwen 115.8 s、OpenAI 390 78.4 s、OpenAI 388 83.8 s。解码 bind ~3.7 s。P100 OpenAI 基线是本任务新跑的（空闲时，baseline only，未抢卡）；Qwen 模板 P100 基线复用另一 agent 已完成的 run，未重复跑。
- **文件**：`step3-golden.md`、`step3-golden-decode-vk.py`、`compare_step3.py`、`openai-template-baseline.py` + `runs/openai-template-baseline/`、每版 `step3-{raw,qwen,openai}-abc390_b.{txt,npz}` + `-summary.json` / `-validation.json`、`step3-openai-abc388_b.{txt,npz}`、prefill 对照 `step3-prefill-*.npz`。
