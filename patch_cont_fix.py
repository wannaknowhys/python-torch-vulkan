"""One-off patch for the 2026-11-27 ggml_cont fix (diagnosis (c)).

NOTE (public staging): the fix is already applied in the three files
below; this script is kept as the record of what changed. Do not
re-run it -- it asserts "not already patched" and will fail on the
already-patched files.

In every full-attention graph builder that computes S = mul_mat(Kp, Qp),
Qp/Kp are ggml_permute views (non-contiguous, nb1=8192). ggml-vulkan's
generic mul_mat path (ggml_vk_mul_mat_q_f16) downcasts non-contiguous F32
inputs to FP16 before multiplying, injecting ~0.24-0.31 raw error into S.
Making Qp/Kp contiguous first (same ggml_cont practice as the existing
v_cont for V) keeps the mul_mat on the F32 path.

Files patched (identical 4-line block in each):
  full-model-vk.py      line ~416-419  (shared builder layer_graph_nodes;
                                        used by ResidentFullModel whole-graph
                                        AND by shoulder2shoulder-vk.py via fm)
  layer-forward-vk.py   line ~512-515  (M9 standalone single-layer script)
  attention-rope-vk.py  line ~349-352  (M8 standalone attention script)
Nothing else is changed: no weights, no RoPE, no GDN, no other op.
"""
import config  # local paths (see config.py)
import io

OLD = (
    "    Qp = b.ggml_permute(ctx, Qr, 0, 2, 1, 3)   # (256, M, 8)\n"
    "    Kp = b.ggml_permute(ctx, Kr, 0, 2, 1, 3)   # (256, M, 2)\n"
    "    Vp = b.ggml_permute(ctx, V3, 0, 2, 1, 3)   # (256, M, 2)\n"
    "    S = b.ggml_mul_mat(ctx, Kp, Qp)"
)
NEW = (
    "    Qp = b.ggml_permute(ctx, Qr, 0, 2, 1, 3)   # (256, M, 8)\n"
    "    Kp = b.ggml_permute(ctx, Kr, 0, 2, 1, 3)   # (256, M, 2)\n"
    "    Vp = b.ggml_permute(ctx, V3, 0, 2, 1, 3)   # (256, M, 2)\n"
    "    # FIX 2026-11-27 (diag (c)): make Qp/Kp contiguous before S.\n"
    "    # ggml-vulkan mul_mat_q_f16 downcasts non-contiguous F32 inputs to\n"
    "    # FP16 first (S raw error 0.24-0.31); same ggml_cont practice as v_cont.\n"
    "    Qp = b.ggml_cont(ctx, Qp)\n"
    "    Kp = b.ggml_cont(ctx, Kp)\n"
    "    S = b.ggml_mul_mat(ctx, Kp, Qp)"
)

FILES = [
    str(config.WORK_DIR / "full-model-vk.py"),
    str(config.WORK_DIR / "layer-forward-vk.py"),
    str(config.WORK_DIR / "attention-rope-vk.py"),
]

for path in FILES:
    with io.open(path, encoding="utf-8") as f:
        text = f.read()
    n = text.count(OLD)
    assert n == 1, f"{path}: expected exactly 1 match, found {n}"
    assert "FIX 2026-11-27 (diag (c))" not in text, f"{path}: already patched"
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text.replace(OLD, NEW))
    print(f"PATCHED {path} (1 site)")
print("PATCH_CONT_FIX_DONE")
