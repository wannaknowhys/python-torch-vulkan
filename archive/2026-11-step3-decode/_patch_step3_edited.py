"""Build step3-edited-decode-vk.py from step3-golden-decode-vk.py (original untouched).

Adds --edit {astra,dw} + apply_edit() (in-memory static edit of ALL[15/19]['Wd'],
L15/L19 mlp.down_proj, P100 math verbatim from step7-08b-causal.py, cross-checked
against a fresh safetensors load) and renames all outputs to include the edit
name so baseline prefill/outputs are never overwritten. Decode logic untouched.
"""
import re
from pathlib import Path

WORK = Path(r"F:\Dev\rx590-py-explore")
SRC = WORK / "step3-golden-decode-vk.py"
DST = WORK / "step3-edited-decode-vk.py"
src = SRC.read_text(encoding="utf-8")

APPLY_EDIT = '''
ASTRA_NPZ = BASE_DIR / "external" / "astra-0.8b" / "astra_edit" / "edit.npz"
P3_EDITS = Path(r"O:\\llm-info-geometry\\runs\\p3-edits.npz")


def _bf16_bits_to_f32(bits_u16):
    """BF16 bit pattern (uint16) -> float32, exact (bits << 16)."""
    return (bits_u16.astype(np.uint32) << 16).view(np.float32)


def _hf_down_proj(layer):
    """Fresh HF-orientation down_proj (1024, 3584) F32 from the safetensors file,
    independent of fm.load_all_weights (used only for the cross-check)."""
    from safetensors import safe_open
    sf = next(MODEL_DIR.glob("*.safetensors"))
    with safe_open(str(sf), framework="pt") as h:
        return h.get_tensor(
            f"model.language_model.layers.{layer}.mlp.down_proj.weight").float().numpy()


def apply_edit(ALL, edit):
    """Apply a static weight edit to ALL[15/19]['Wd'] in memory (process-local;
    no file is overwritten, original weights are reloaded fresh next run).

    Vulkan side ALL[L]['Wd'] is (3584, 1024) = HF down_proj (1024, 3584).T, F32.
    Math is verbatim the P100 side (llm-info-geometry/step7-08b-causal.py):
      astra: flat[idx] = bf16(val) on the HF (1024, 3584) weight, idx row-major
             (t0_* -> L15, t1_* -> L19); a VALUE REPLACEMENT, not additive.
      dw:    W += dW * (gamma / base_gamma), gamma = base_gamma = 4.0 -> scale 1.0,
             dW = dw_crit_signed_l{L}_dw (1024, 3584) F32 from p3-edits.npz.
    Each layer is cross-checked: edited ALL['Wd'].T vs the same edit recomputed
    from a fresh safetensors load (must be exactly 0.0); the run aborts otherwise.
    """
    if edit == "astra":
        ez = np.load(str(ASTRA_NPZ))
        for lnum, ik, vk in ((15, "t0_idx", "t0_val"), (19, "t1_idx", "t1_val")):
            idx = ez[ik].astype(np.int64)
            val = _bf16_bits_to_f32(ez[vk].astype(np.uint16))
            assert ALL[lnum]["Wd"].shape == (3584, 1024), ALL[lnum]["Wd"].shape
            w_before = np.ascontiguousarray(ALL[lnum]["Wd"].T)
            w_after = w_before.copy()
            w_after.reshape(-1)[idx] = val
            delta = w_after - w_before
            ALL[lnum]["Wd"] = np.ascontiguousarray(w_after.T)
            w_ref = _hf_down_proj(lnum)
            ref = w_ref.copy()
            ref.reshape(-1)[idx] = val
            maxdiff = float(np.abs(ALL[lnum]["Wd"].T - ref).max())
            n_dup = len(idx) - len(np.unique(idx))
            print(f"[edit:astra] L{lnum}: entries={len(idx)} dup_idx={n_dup} "
                  f"changed={(delta != 0).sum()} max|d|={float(np.abs(delta).max()):.6f} "
                  f"||d||_F={float(np.linalg.norm(delta)):.4f} "
                  f"crosscheck_maxdiff={maxdiff:.3e}", flush=True)
            assert maxdiff == 0.0, f"astra L{lnum} cross-check failed: {maxdiff}"
    elif edit == "dw":
        ez = np.load(str(P3_EDITS))
        for lnum in (15, 19):
            dw = ez[f"dw_crit_signed_l{lnum}_dw"].astype(np.float32) * (4.0 / 4.0)
            cols = ez[f"dw_crit_signed_l{lnum}_cols"]
            assert ALL[lnum]["Wd"].shape == (3584, 1024), ALL[lnum]["Wd"].shape
            w_before = np.ascontiguousarray(ALL[lnum]["Wd"].T)
            w_after = w_before + dw
            ALL[lnum]["Wd"] = np.ascontiguousarray(w_after.T)
            w_ref = _hf_down_proj(lnum)
            ref = w_ref + dw
            maxdiff = float(np.abs(ALL[lnum]["Wd"].T - ref).max())
            nz_cols = np.unique(np.where(np.any(dw != 0, axis=0))[0])
            print(f"[edit:dw] L{lnum}: gamma=4.0 scale=1.0 nnz={int((dw != 0).sum())}/{dw.size} "
                  f"nz_cols={len(nz_cols)} cols_match={bool(np.array_equal(nz_cols, np.sort(cols)))} "
                  f"max|dW|={float(np.abs(dw).max()):.6f} ||dW||_F={float(np.linalg.norm(dw)):.4f} "
                  f"crosscheck_maxdiff={maxdiff:.3e}", flush=True)
            assert maxdiff == 0.0, f"dw L{lnum} cross-check failed: {maxdiff}"
    else:
        raise ValueError(f"unknown edit {edit!r}")
    print(f"[edit] {edit} applied to L15/L19 mlp.down_proj (in-memory only)", flush=True)

'''

repls = [
    ('"""Step 3: greedy decode of golden task abc390_b (and optionally abc388_b) on RX 590.',
     '"""Step 3 (edited-weights variant): greedy decode of golden task abc390_b\n(and optionally abc388_b) on RX 590 with a static weight edit applied in memory.\nDecode graph / generation logic are verbatim step3-golden-decode-vk.py; only\n--edit handling, apply_edit(), and output filenames differ.'),
    ("def main():", APPLY_EDIT + "def main():"),
    ('    ap.add_argument("--task", default="abc390_b")',
     '    ap.add_argument("--task", default="abc390_b")\n'
     '    ap.add_argument("--edit", choices=["astra", "dw"], required=True,\n'
     '                    help="static weight edit: astra (MIT Astra rank-1, edit.npz) or "\n'
     '                         "dw (dw_crit_signed gamma=4.0, p3-edits.npz)")'),
    ('    print(f"[step3] mode={args.mode} task={args.task} prompt_len={P} Tmax={Tmax} "',
     '    print(f"[step3-edited] edit={args.edit} mode={args.mode} task={args.task} prompt_len={P} Tmax={Tmax} "'),
    ('    print(f"[step3] weights loaded text_params={text_params} load_s={(time.perf_counter() - t_start):.1f}", flush=True)',
     '    print(f"[step3] weights loaded text_params={text_params} load_s={(time.perf_counter() - t_start):.1f}", flush=True)\n'
     '    apply_edit(ALL, args.edit)'),
    ('    pre_path = WORK / f"step3-prefill-{args.mode}-{args.task}.npz"',
     '    pre_path = WORK / f"step3-prefill-{args.mode}-{args.edit}-{args.task}.npz"'),
    ('(WORK / f"step3-{args.mode}-{args.task}-validation.json")',
     '(WORK / f"step3-{args.mode}-{args.edit}-{args.task}-validation.json")'),
    ('    (WORK / f"step3-{args.mode}-{args.task}.txt").write_text(gen_text, encoding="utf-8")',
     '    (WORK / f"step3-{args.mode}-{args.edit}-{args.task}.txt").write_text(gen_text, encoding="utf-8")'),
    ('    np.savez(WORK / f"step3-{args.mode}-{args.task}.npz",',
     '    np.savez(WORK / f"step3-{args.mode}-{args.edit}-{args.task}.npz",'),
    ('    (WORK / f"step3-{args.mode}-{args.task}-summary.json").write_text(json.dumps({\n        "mode": args.mode, "task": args.task, "prompt_len": P, "pass": passed,',
     '    (WORK / f"step3-{args.mode}-{args.edit}-{args.task}-summary.json").write_text(json.dumps({\n        "mode": args.mode, "edit": args.edit, "task": args.task, "prompt_len": P, "pass": passed,'),
    ('    print(f"[step3] {\'PASS\' if passed else \'FAIL\'} {n_ok}/{n_tot} {n_new}t "',
     '    print(f"[step3-edited:{args.edit}] {\'PASS\' if passed else \'FAIL\'} {n_ok}/{n_tot} {n_new}t "'),
    ('    print("STEP3_DONE", flush=True)',
     '    print("STEP3_EDITED_DONE", flush=True)'),
]
out = src
for old, new in repls:
    n = out.count(old)
    assert n == 1, f"replacement not unique ({n}x): {old[:80]!r}"
    out = out.replace(old, new)
# validation json: add edit field too
old_v = '        "mode": args.mode, "task": args.task, "prompt_len": P, "top1_agree": agree,'
assert out.count(old_v) == 1
out = out.replace(old_v, '        "mode": args.mode, "edit": args.edit, "task": args.task, "prompt_len": P, "top1_agree": agree,')
DST.write_text(out, encoding="utf-8")
print("wrote", DST, len(out), "bytes; replacements:", len(repls) + 1)
