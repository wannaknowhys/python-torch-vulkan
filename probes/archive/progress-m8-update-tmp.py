# temp: M8-only PROGRESS.md update (five surgical replacements, assert count==1 each)
import io

P = r"F:\Dev\rx590-py-explore\PROGRESS.md"
s = io.open(P, encoding="utf-8").read()

old_row = ("| M8 | 分解式 attention 前向 | — | ⏳ 待做，下一步 ② | "
           "MUL_MAT + SOFT_MAX + MUL_MAT(V)，避开 FLASH_ATTN 缺口；RoPE 前向已在参考清单里（ExecuTorch `RotaryEmbedding.cpp`，注意 interleaved vs Qwen rotate-half 约定） | — |")
new_row = ("| M8 | 分解式 attention 前向 + RoPE | 2026-11-26 | ✅ 跑通，`ALL_PASS=True` | "
           "RoPE 单独 seq 8/32/128 max_abs ≤2.4e-06（tol 1e-5），尾部 64..255 直通 diff 0.0；"
           "常驻全 attention 中位数 **2.49 / 3.52 / 6.40 ms**（warmup 3 + timed 10），max_abs 1.9e-05 / 1.7e-05 / 1.4e-05（tol 2e-3）；"
           "重建基线 40.52 / 42.41 / 45.64 ms，提速 16.3x / 12.0x / 7.1x；换输入重跑 X0 diff 0.0；"
           "两种 causal mask 都通（host 0/-inf 主路径 + diag_mask_inf 子进程探针 1.3e-05）。"
           "RoPE 结论：rotate-half（NEOX），rotary_dim 64，theta 1e7——三份参考印证，无岔路 | "
           "[attention-rope.md](sandbox://workspace/rx590-py-explore/attention-rope.md)，`attention-rope-vk.py` + `attention-rope-output.txt` |")

old_status = ("- **做到哪一步**：M7 完成。MLP 常驻版 seq 8/32/128 中位数 2.12 / 4.34 / 8.17 ms，全部 <10 ms；"
              "瓶颈已从传输转为 compute（传输只占 7–16%）。0.8B 所需的全部非 attention 算子（linear / RMSNorm / SiLU / SwiGLU / 全 MLP）"
              "前向+反向在 F32 下全通；FP16 路径只剩 RMSNorm 必须 F32；F16 权重常驻 MLP 已通。")
new_status = ("- **做到哪一步**：M8 完成。分解式 attention + RoPE 常驻版 seq 8/32/128 中位数 2.49 / 3.52 / 6.40 ms；"
              "瓶颈仍是 compute（传输只占 9–12%）。RoPE 约定已核实：rotate-half（NEOX），rotary_dim 64，theta 1e7，"
              "transformers / llama.cpp / ggml 三份参考印证，无岔路。GQA 广播是分组式（与 repeat_interleave 一致），Vulkan 端到端对照已证实。"
              "0.8B 全 attention 核心前向在 F32 下全通；M9 待补真实层的三处：q_proj 4096 chunk + sigmoid(gate)、QK-norm（RoPE 前）、仅 6 层 full_attention。")

old_next = ("- **下一步**：M8 分解式 attention 前向 → M9 0.8B 整层前向 → M10 整图 backward_expand 子进程探针 → M11 PrivateUse1 设备。")
new_next = ("- **下一步**：M9 0.8B 整层前向 → M10 整图 backward_expand 子进程探针 → M11 PrivateUse1 设备。")

old_hdr = "最后更新：2026-11-26（EST，M7 完成；N466 BP run 已完成、P100 空闲快照见 §2）。"
new_hdr = "最后更新：2026-11-26（EST，M8 完成；N466 BP run 已完成、P100 空闲快照见 §2）。"

old_c11 = ("11. **数据位置**：F: 只留 <100 MB 的结论产物；大体积 `.npz` 已迁到 O:（rollout-100 / step6-0.8B 的 `.npz` 在 F: 上是 0 个，在 O: 上是 100 / 36 个）。"
           "`verify_rx590.py` 的 F: 路径已过期（见 §5 D4）。")
new_c11 = (old_c11 + "\n12. **M8 发现的真实层三处差（M9 检查清单）**：q_proj 是 1024→4096 联合投影，按 head chunk 出 Q 与 gate，"
           "attention 输出进 o_proj 前乘 sigmoid(gate)；q_norm/k_norm 是每 head 256 维 RMSNorm，在 RoPE 之前；"
           "24 层里只有 6 层（3/7/11/15/19/23）是 full_attention，其余 18 层是 linear_attention。M8 的图是 attention 核心，不含这三处。")

for name, old, new in (("M8-row", old_row, new_row), ("status", old_status, new_status),
                       ("next", old_next, new_next), ("header", old_hdr, new_hdr),
                       ("constraint-12", old_c11, new_c11)):
    n = s.count(old)
    assert n == 1, f"{name}: count={n}"
    s = s.replace(old, new)
    print(f"replaced {name}: 1")

io.open(P, "w", encoding="utf-8", newline="").write(s)
print("PROGRESS.md updated, new bytes:", len(s.encode("utf-8")))
