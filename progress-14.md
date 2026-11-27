
## 14. CUDA 三方对照：P100 前向 vs CPU vs Vulkan（2026-11-27，用户授权 P100 运行）

- **Verdict：Vulkan 显著更差，不是同量级。** 详见 [cuda-vs-cpu-vk.md](sandbox://workspace/rx590-py-explore/cuda-vs-cpu-vk.md)。**Step 3 仍未启动，等用户定岔路（见末尾）。**
- **方法**：`cuda-full-model.py` 导入 `full-model-vk.py`（一字未改），复用同一份 torch 参考代码、同一权重（BF16→F32）、同一 token 序列（`default_rng(1234)` T=8 先抽、T=32 再抽、T=336 黄金题），只把设备换成 P100 CUDA；TF32 显式关闭（matmul/cudnn 均为 False），F32 是真 FP32。P100 跑前快照空闲（9 MiB / 0%），Step 2 期间占卡的 J_decode（PID 56108）已不在，无并跑。Vulkan 侧未重跑，复用 `diag-336-full-logits.npz`。
- **地基校验**：新鲜算的 CPU T=336 与 diag npz 的 ref hidden/logits 对比 max_abs **精确 0.0**——本轮 harness 与 Step 2 的 CPU 参考逐 bit 一致。
- **关键数字（T=336，tol 1e-2）**：CUDA-vs-CPU hidden 8.345e-06 / logits **8.214e-05**（全过）；VK-vs-CPU hidden 3.205e-03 / logits **1.379e-02**（复核与 Step 2 一致）；VK-vs-CUDA hidden 3.201e-03 / logits 1.377e-02（三角闭合，CUDA≈CPU）。倍数：hidden max_abs **384.1x**、hidden rms 188.5x、logits max_abs **167.9x**、logits rms 170.8x、logits mean_abs 167.3x。T=8/32：CUDA-vs-CPU logits 3.147e-05 / 4.041e-05，VK 上报值 2.211e-03 / 4.773e-03（约 70 倍 / 118 倍）。
- **增长模式不同**：CUDA-vs-CPU 随 T 基本平坦（logits 3.1e-05→4.0e-05→8.2e-05；逐位置分箱 2.67e-05→3.15e-05；dHf RMS 全程 ~7e-06）；VK 随 T/随位置/随深度累积（logits 2.2e-03→4.8e-03→1.38e-02；dHf RMS 6.65e-04→1.60e-03，2.4 倍）。CUDA-vs-CPU 最大误差 8.2e-05 且前 6 名全在 pos 44，阈值 >0.002 的元素为 0。
- **定位**：VK-vs-CUDA 最大误差与 VK-vs-CPU 同一位置/token（pos 327、tok 443，1.3769e-02；前 6 名逐项对应）。lm_head 隔离：CUDA 重算 vs 自身 logits 3.242e-05、vs ref 8.106e-05，VK 复核 4.005e-05（诊断值 4.01e-05）——lm_head 不是嫌疑对象，三方都不是。采样层：VK 在每一层都比 CUDA 大 88–384 倍（L3 379x → L23 384x），两方都随深度累积约 7 倍；注意采样层全是 full 层，18 个 GDN 层无采样点。
- **结论**：“1.38e-02 是平台间 F32 求和顺序的普遍水平”**已被证伪**——CUDA 同样换了求和顺序只能做到 8e-05。诊断的解释（24 层累积 + F32 求和顺序）作为全部解释不成立；它可能仍是机制的一部分，但缺一个约两个量级的额外误差源。
- **岔路更新（等用户定）**：(a) 有条件通过暂缓——其前提（超差只是普遍跨平台噪声）已不成立；**先查 (c)**（逐层定位：24 层都要，GDN 层另测；单算子探针：mul_mat / rms_norm / rope / softmax / GDN 融合算子；任何解释必须同时解释“为什么 CUDA 只有 8e-05”）。功能门仍全过（Top-1 全位置一致 1.0000，Top-5 5/5，末位 Top-1/Top-2 logit 间隔 0.8745；full-model.md §5 的 0.316 是同一事实的概率单位），所以 (a) 并非不能做，只是理由降级为“功能上暂时够用”——若用户仍选 (a)，Step 3 的逐 token 对照就是检验手段。
- **文件**：`cuda-full-model.py`、`cuda-full-model-output.txt`（末行 `CUDA_DONE`，退出码 0）、`cuda-prefill.npz`（432,805,692 字节）、`cuda-compare.py`、`cuda-compare-output.txt`（末行 `COMPARE_DONE`，退出码 0）、`cuda-preflight.py`（`PREFLIGHT_OK`）、`cuda-vs-cpu-vk.md`。
