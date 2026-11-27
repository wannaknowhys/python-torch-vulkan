## 18. Step 3 编辑权重版：astra_edit / dw_crit_signed_g4 在 590 上（OpenAI 风格模板，2026-11-27）

- **Verdict：4 次生成全部完成，无截断。** 详见 [step3-edited-weights-590.md](sandbox://workspace/rx590-py-explore/step3-edited-weights-590.md)。astra：abc390_b FAIL 1/3（356t）、abc388_b PASS 2/2（272t）；dw：abc390_b FAIL 1/3（323t）、abc388_b FAIL 0/2（306t，TypeError）。think 全部闭合 step 2（空 think，3 token），全部 EOS 正常结束。
- **编辑应用（内存中，`step3-edited-decode-vk.py`，原 Step 3 脚本未动）**：只动 L15/L19 mlp.down_proj 的 `ALL["Wd"]`（(3584, 1024) = HF.T）；astra 是值替换 `flat[idx]=BF16(val)`（L15 65260 条、L19 64928 条，P100 `apply_astra_weight_edit` 同款）；dw 是加法 `W += dW×1.0`（gamma=4.0，64 列非零，P100 `apply_npz_weight_edit` 同款）。每层交叉核对（vs safetensors 新加载重算）maxdiff 全部 0.000e+00；解码 feed 验证 Top-1 一致率全部 1.0000，logits max_abs ≤1.4e-04。
- **解读**：590 上两编辑都没把 OpenAI baseline（390 1/3、388 0/2）往上推；abc390_b 两版失败与 baseline 同类（ratio 自比较 `abs(ratio - ratio) > 1e-9` 恒假）；dw abc388_b 与 P100 同款 `TypeError: 'int' object is not subscriptable`；astra abc388_b 翻盘与 P100 一致。与 P100 模板版 astra abc390_b 的差异：P100 是 2048t 截断 0/3，590 是 356t 干净 EOS 结束 1/3——同一编辑、不同口径，截断行为不同。
- **执行坑**：venv python.exe 是 launcher，会派生 `C:\Python311` 子进程干活（父 CPU 0 空等）；前两次误杀子进程导致 run 夭折（EXIT:-1），之后不再碰进程，四次一次跑完。以后看到成对 python 先查 ParentProcessId。
- **文件**：`step3-edited-weights-590.md`、`step3-edited-decode-vk.py` + `_patch_step3_edited.py`、每版 `step3-openai-{astra,dw}-{abc390_b,abc388_b}.{txt,npz}` + `-summary.json` / `-validation.json` / `-output.txt`、编辑后 prefill `step3-prefill-openai-{astra,dw}-*.npz`。P100 未跑。

