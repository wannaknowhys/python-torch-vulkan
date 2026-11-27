"""Compare 590 Step-3 outputs vs baselines (CPU numpy only, no GPU).
Usage: compare_step3.py <mode>  (raw|qwen|openai), task abc390_b.
  raw:    vs O: step6 history npz (top256_idx[:,0] = greedy gen ids) + F: txt.
  qwen:   vs runs/templated-edit-test/baseline/abc390_b.txt (re-tokenized; the
          P100 run saved no ids -- visible text is 821 tokens, n_new=823, so the
          last 2 tokens are special tokens not in the txt).
  openai: vs runs/openai-template-baseline/baseline/abc390_b.npz (exact gen_ids).
Prints: n tokens both sides, first divergence (index, vk id, ref id, top1/top2
prob gap at that step), Top-1 agreement, Top-256 overlap stats, text equality.
"""
import json, sys
from pathlib import Path
import numpy as np

WORK = Path(r"F:\Dev\rx590-py-explore")
BASE = Path(r"F:\Dev\llm-info-geometry")


def first_div(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if int(a[i]) != int(b[i]):
            return i
    if len(a) != len(b):
        return n
    return None


def main():
    mode = sys.argv[1]
    task = "abc390_b"
    vk = np.load(WORK / f"step3-{mode}-{task}.npz")
    vk_ids = vk["gen_ids"].astype(int)
    vk_text = str(vk["generated_text"])
    print(f"[{mode}] vk n_new={len(vk_ids)} passed={bool(vk['passed'])}")
    if mode == "raw":
        hist = np.load(r"O:\llm-info-geometry\runs\step6-Qwen3.5-0.8B-raw30\abc390_b.npz")
        ref_ids = hist["top256_idx"][:, 0].astype(int)
        ref_text = (BASE / "runs" / "step6-Qwen3.5-0.8B-raw30" / "abc390_b.txt").read_text(encoding="utf-8")
        print(f"[raw] history n_new={len(ref_ids)} (npz top256 rows) txt_bytes={len(ref_text.encode())}")
        d = first_div(vk_ids, ref_ids)
        print(f"[raw] first_divergence={d}")
        if d is not None and d < len(vk_ids) and d < len(ref_ids):
            p = vk["top256_probs"][d]
            print(f"[raw] at div step {d}: vk_id={vk_ids[d]} ref_id={ref_ids[d]} "
                  f"vk_top1_prob={p[0]:.4f} vk_top2_prob={p[1]:.4f} gap={p[0]-p[1]:.4f}")
            print(f"[raw] vk top5 idx={vk['top256_idx'][d][:5].tolist()} probs={np.round(p[:5], 4).tolist()}")
            hp = hist["top256_probs"][d]
            print(f"[raw] hist top5 idx={hist['top256_idx'][d][:5].tolist()} probs={np.round(hp[:5], 4).tolist()}")
        n = min(len(vk_ids), len(ref_ids))
        agree = float(np.mean(vk_ids[:n] == ref_ids[:n]))
        print(f"[raw] token_agree_first_{n}={agree:.4f}")
        m = min(len(vk_ids), len(ref_ids))
        ov = [len(set(vk["top256_idx"][i].tolist()) & set(hist["top256_idx"][i].tolist())) for i in range(m)]
        print(f"[raw] top256 overlap mean={np.mean(ov):.1f}/256 min={min(ov)} max={max(ov)}")
        pmax = [float(np.abs(vk["top256_probs"][i] - hist["top256_probs"][i]).max()) for i in range(m)]
        print(f"[raw] top256 prob maxdiff: max={max(pmax):.3e} median={float(np.median(pmax)):.3e}")
        print(f"[raw] text_equal={vk_text == ref_text}")
        if vk_text != ref_text:
            for j, (a, b) in enumerate(zip(vk_text, ref_text)):
                if a != b:
                    print(f"[raw] first text char diff at {j}: vk={vk_text[max(0,j-40):j+40]!r} ref={ref_text[max(0,j-40):j+40]!r}")
                    break
            else:
                print(f"[raw] text prefix equal, len vk={len(vk_text)} ref={len(ref_text)}")
    elif mode == "qwen":
        ref_text = (WORK / "runs" / "templated-edit-test" / "baseline" / "abc390_b.txt").read_text(encoding="utf-8")
        summ = json.loads((WORK / "runs" / "templated-edit-test" / "summary.json").read_text(encoding="utf-8"))
        row = [r for r in summ["rows"] if r["mode"] == "baseline" and r["task_id"] == task][0]
        print(f"[qwen] P100 baseline n_new={row['new_tokens']} pass={row['pass']} tests={row['tests_passed']} "
              f"closed={row['closed']} truncated={row['truncated']} (no ids saved; txt only)")
        print(f"[qwen] text_equal={vk_text == ref_text}")
        if vk_text != ref_text:
            for j, (a, b) in enumerate(zip(vk_text, ref_text)):
                if a != b:
                    print(f"[qwen] first text char diff at {j}: vk={vk_text[max(0,j-40):j+40]!r} ref={ref_text[max(0,j-40):j+40]!r}")
                    break
            else:
                print(f"[qwen] text prefix equal, len vk={len(vk_text)} ref={len(ref_text)}")
    elif mode == "openai":
        ref = np.load(WORK / "runs" / "openai-template-baseline" / "baseline" / "abc390_b.npz")
        ref_ids = ref["gen_ids"].astype(int)
        ref_text = str(ref["generated_text"])
        print(f"[openai] P100 baseline n_new={len(ref_ids)} passed={bool(ref['passed'])}")
        d = first_div(vk_ids, ref_ids)
        print(f"[openai] first_divergence={d}")
        if d is not None and d < len(vk_ids) and d < len(ref_ids):
            p = vk["top256_probs"][d]
            print(f"[openai] at div step {d}: vk_id={vk_ids[d]} ref_id={ref_ids[d]} "
                  f"vk_top1_prob={p[0]:.4f} vk_top2_prob={p[1]:.4f} gap={p[0]-p[1]:.4f}")
            print(f"[openai] vk top5 idx={vk['top256_idx'][d][:5].tolist()} probs={np.round(p[:5], 4).tolist()}")
            rp = ref["top256_probs"][d]
            print(f"[openai] ref top5 idx={ref['top256_idx'][d][:5].tolist()} probs={np.round(rp[:5], 4).tolist()}")
        n = min(len(vk_ids), len(ref_ids))
        print(f"[openai] token_agree_first_{n}={float(np.mean(vk_ids[:n] == ref_ids[:n])):.4f}")
        m = min(len(vk_ids), len(ref_ids))
        ov = [len(set(vk["top256_idx"][i].tolist()) & set(ref["top256_idx"][i].tolist())) for i in range(m)]
        print(f"[openai] top256 overlap mean={np.mean(ov):.1f}/256 min={min(ov)} max={max(ov)}")
        pmax = [float(np.abs(vk["top256_probs"][i] - ref["top256_probs"][i]).max()) for i in range(m)]
        print(f"[openai] top256 prob maxdiff: max={max(pmax):.3e} median={float(np.median(pmax)):.3e}")
        print(f"[openai] text_equal={vk_text == ref_text}")
        if vk_text != ref_text:
            for j, (a, b) in enumerate(zip(vk_text, ref_text)):
                if a != b:
                    print(f"[openai] first text char diff at {j}: vk={vk_text[max(0,j-40):j+40]!r} ref={ref_text[max(0,j-40):j+40]!r}")
                    break
            else:
                print(f"[openai] text prefix equal, len vk={len(vk_text)} ref={len(ref_text)}")
    print("COMPARE_DONE")


if __name__ == "__main__":
    main()
