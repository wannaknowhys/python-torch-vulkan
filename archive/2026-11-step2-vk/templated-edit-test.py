"""Templated decoding test: baseline vs trig_orthj_a0.25_t0 vs astra_edit
vs dw_crit_signed_g4 on Qwen3.5-0.8B (P100), tasks abc390_b + abc388_b.

Reuses step7-08b-causal.py helpers (load_steering_vectors, apply_astra_weight_edit,
apply_npz_weight_edit, restore_weight_edit, StateTriggeredSteerer) and step3
StreamingBudgetForcer / extract_code / run_io_tests. ONLY difference vs step7:
prompt is built with apply_chat_template (user message, add_generation_prompt=True).
Greedy, max_new_tokens 2048, stop_after_code 16 (step6/step7 protocol).

Modes (in-memory edits only, weights restored after each mode; no file is overwritten):
  baseline            : unmodified model
  trig_orthj_a0.25_t0 : runtime residual injection, alpha=0.25, always_steer=True
  astra_edit          : MIT Astra rank-1 weight edit, external/astra-0.8b/astra_edit/edit.npz
  dw_crit_signed_g4   : precomputed rank-1 dW, O:/llm-info-geometry/runs/p3-edits.npz, gamma=4.0

Outputs: runs/templated-edit-test/<mode>/<task>.txt + summary.json (under this script's dir).
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, StoppingCriteriaList

BASE_DIR = Path(r"F:\Dev\llm-info-geometry")
P3_EDITS = Path(r"O:\llm-info-geometry\runs\p3-edits.npz")
WORK_DIR = Path(__file__).resolve().parent
OUT_DIR = WORK_DIR / "runs" / "templated-edit-test"
MODEL_DIR = BASE_DIR / "models" / "Qwen3.5-0.8B"
TASK_IDS = ["abc390_b", "abc388_b"]
MAX_NEW = 2048
STOP_AFTER_CODE = 16


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_minimal_vecs(j_top_k: int = 128) -> dict[str, dict[int, torch.Tensor]]:
    """Minimal replica of step7.load_steering_vectors for the two vectors this
    test needs (u_astra monitor dirs + trig_orthj), verbatim same math.
    step7's full loader also needs raw30 *.npz (for -w_loop) which live split
    across F: (summary.json) and O: (npz) since the bulk move; we do not use
    w_loop / dw_* / rand here, so skip that part entirely."""
    from safetensors import safe_open
    ez = np.load(str(s7_global.ASTRA_NPZ))
    sf_path = next(MODEL_DIR.glob("*.safetensors"))
    u_astra: dict[int, torch.Tensor] = {}
    with safe_open(str(sf_path), framework="pt") as f:
        for lnum, ik, vk in ((15, "t0_idx", "t0_val"), (19, "t1_idx", "t1_val")):
            w_base = f.get_tensor(f"model.language_model.layers.{lnum}.mlp.down_proj.weight").to(torch.bfloat16)
            flat = w_base.reshape(-1).clone()
            flat[torch.from_numpy(ez[ik]).long()] = torch.from_numpy(ez[vk].astype(np.int16)).view(torch.bfloat16)
            d_w = flat.reshape(w_base.shape).float() - w_base.float()
            u_mat, _, _ = torch.linalg.svd(d_w, full_matrices=False)
            v = u_mat[:, 0]
            u_astra[lnum] = v / torch.linalg.norm(v).clamp(min=1e-8)
    jl = torch.load(str(s7_global.JLENS_08B), map_location="cpu", weights_only=False)
    orth_vec: dict[int, torch.Tensor] = {}
    for lnum in s7_global.TARGET_LAYERS:
        j_l = jl["J"][lnum].float()
        _, _, vt = torch.linalg.svd(j_l, full_matrices=False)
        basis = vt[:j_top_k, :]
        ua = u_astra[lnum]
        orth = ua - basis.T @ (basis @ ua)
        orth_vec[lnum] = orth / torch.linalg.norm(orth).clamp(min=1e-8)
    return {"astra_dir": u_astra, "trig_orthj": orth_vec}


s7_global: Any = None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s3 = _load_mod("step3_bf", BASE_DIR / "step3-budget-forcing.py")
    s6 = _load_mod("step6_sp", BASE_DIR / "step6-scaling-probe.py")
    s7 = _load_mod("step7_causal", BASE_DIR / "step7-08b-causal.py")
    global s7_global
    s7_global = s7

    # ---- preflight: edit files -------------------------------------------------
    ez_astra = np.load(str(s7.ASTRA_NPZ))
    print("astra edit.npz keys:", sorted(ez_astra.files), flush=True)
    p3_ok = P3_EDITS.exists()
    print("p3-edits exists:", p3_ok, str(P3_EDITS), flush=True)
    if p3_ok:
        ez_p3 = np.load(str(P3_EDITS))
        print("p3-edits keys:", sorted(ez_p3.files), flush=True)

    # ---- tasks -----------------------------------------------------------------
    all_at = {t["task_id"]: t for t in json.loads((BASE_DIR / "livecodebench" / "tasks-100.json").read_text(encoding="utf-8"))}
    tasks = []
    for tid in TASK_IDS:
        row = all_at[tid]
        raw_prompt = (
            row["question_content"]
            + "\n\nWrite a complete Python program that reads from standard input "
            "and writes the answer to standard output."
        )
        tasks.append({"task_id": tid, "difficulty": row["difficulty"], "kind": "atcoder",
                      "raw_prompt": raw_prompt, "tests": row["public_test_cases"]})
        print(f"task {tid}: difficulty={row['difficulty']} n_tests={len(row['public_test_cases'])}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    # ---- preflight: template rendering ------------------------------------------
    for t in tasks:
        templ = tok.apply_chat_template(
            [{"role": "user", "content": t["raw_prompt"]}],
            tokenize=False, add_generation_prompt=True,
        )
        t["prompt"] = templ
        raw_ids = tok(t["raw_prompt"], return_tensors="pt")["input_ids"].shape[1]
        tpl_ids = tok(templ, return_tensors="pt")["input_ids"].shape[1]
        print(f"template {t['task_id']}: raw_tokens={raw_ids} templated_tokens={tpl_ids}", flush=True)
        print("  templated head:", repr(templ[:160]), flush=True)
        print("  templated tail:", repr(templ[-120:]), flush=True)

    think_end_id = tok.convert_tokens_to_ids("</think>")
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa",
    )
    model.eval()
    layers, final_norm = s6.find_layers_and_norm(model)
    eos_ids = model.generation_config.eos_token_id
    eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])

    vecs = load_minimal_vecs(j_top_k=128)
    print("steering vec keys:", sorted(vecs.keys()), flush=True)
    mon_15 = vecs["astra_dir"][15].to("cuda")
    mon_19 = vecs["astra_dir"][19].to("cuda")

    modes = [
        ("baseline", None),
        ("trig_orthj_a0.25_t0", "trig"),
        ("astra_edit", "astra"),
        ("dw_crit_signed_g4", "dw_npz"),
    ]
    summary: list[dict[str, Any]] = []

    for mode, kind in modes:
        if kind == "dw_npz" and not p3_ok:
            print("SKIP dw_crit_signed_g4: p3-edits.npz not found", flush=True)
            summary.append({"mode": mode, "task_id": None, "skipped": "p3-edits.npz missing"})
            continue
        mode_dir = OUT_DIR / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        backups: dict[int, torch.Tensor] = {}
        steer_vecs = None
        alpha = 0.0
        always_steer = False
        try:
            if kind == "astra":
                backups = s7.apply_astra_weight_edit(model, layers)
                print(f"[{mode}] astra weight edit applied (L15/L19 down_proj)", flush=True)
            elif kind == "dw_npz":
                backups = s7.apply_npz_weight_edit(layers, str(P3_EDITS), "dw_crit_signed", gamma=4.0)
                print(f"[{mode}] dw_crit_signed g4 applied from {P3_EDITS}", flush=True)
            elif kind == "trig":
                steer_vecs = {l: vecs["trig_orthj"][l].to("cuda") for l in s7.TARGET_LAYERS}
                alpha = 0.25
                always_steer = True
                print(f"[{mode}] runtime steering alpha=0.25 always_steer=True", flush=True)

            for task in tasks:
                tid = task["task_id"]
                inputs = tok(task["prompt"], return_tensors="pt").to("cuda")
                prompt_len = int(inputs["input_ids"].shape[1])
                steerer = s7.StateTriggeredSteerer(
                    monitor_dir_15=mon_15, monitor_dir_19=mon_19, steer_vecs=steer_vecs,
                    alpha=alpha, drop_thresh=-0.60, rep_thresh=0.20, always_steer=always_steer,
                )
                forcer = s3.StreamingBudgetForcer(
                    tokenizer=tok, prompt_len=prompt_len, think_end_id=think_end_id,
                    think_budget=None, code_budget=MAX_NEW, max_total_tokens=MAX_NEW,
                    stop_after_code=STOP_AFTER_CODE,
                )
                stopper = s3.BudgetStoppingCriteria(forcer)
                handles: list[Any] = []

                def _make_hook(layer_idx: int):
                    def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                        return steerer.observe_and_maybe_steer(layer_idx, out)
                    return _hook

                class _TokenFeedProcessor(s3.LogitsProcessor):
                    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                        if input_ids.shape[1] > prompt_len:
                            steerer.update_token(int(input_ids[0, -1].item()))
                        return scores

                t0 = time.time()
                try:
                    for layer_idx in s7.TARGET_LAYERS:
                        handles.append(layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))
                    with torch.no_grad():
                        out_ids = model.generate(
                            **inputs, max_new_tokens=MAX_NEW, do_sample=False,
                            logits_processor=LogitsProcessorList([_TokenFeedProcessor(), forcer]),
                            stopping_criteria=StoppingCriteriaList([stopper]),
                        )
                finally:
                    for h in handles:
                        h.remove()
                    forcer.release_gpu()
                dt = time.time() - t0

                gen_ids = out_ids[0][prompt_len:]
                n_new = int(gen_ids.shape[0])
                gen_text = tok.decode(gen_ids, skip_special_tokens=True)
                if not forcer.closed and n_new > 0 and int(gen_ids[-1].item()) == think_end_id:
                    forcer.closed = True
                    forcer.close_step = n_new - 1

                code = s3.extract_code(gen_text)
                if not code:
                    n_ok, n_tot, fail_reason = 0, len(task["tests"]), "no code extracted"
                else:
                    n_ok, n_tot, fail_reason = s3.run_io_tests(code, task["tests"])
                passed = n_ok == n_tot and n_tot > 0
                ended_by_eos = n_new > 0 and int(gen_ids[-1].item()) in eos_set
                stopped_after_code = forcer.code_closed_step is not None
                truncated = (not ended_by_eos) and (not stopped_after_code)

                tail_ids = gen_ids[max(0, n_new - 512):].tolist()
                ngs = [tuple(tail_ids[j:j + 8]) for j in range(max(0, len(tail_ids) - 7))]
                rep8_tail = round(1.0 - len(set(ngs)) / len(ngs), 4) if ngs else 0.0
                after_think = gen_text.split("</think>", 1)[1] if "</think>" in gen_text else gen_text
                has_code_fence = bool(re.search(r"```python", after_think))
                valid_code = False
                if has_code_fence and code:
                    try:
                        ast.parse(code)
                        valid_code = True
                    except SyntaxError:
                        valid_code = False
                think_len = (forcer.close_step + 1) if forcer.closed and forcer.close_step is not None else None
                tail_astra_15 = float(np.mean(steerer.proj_trace[15][-min(256, n_new):])) if steerer.proj_trace[15] else 0.0
                tail_astra_19 = float(np.mean(steerer.proj_trace[19][-min(256, n_new):])) if steerer.proj_trace[19] else 0.0

                row = {
                    "mode": mode, "task_id": tid, "difficulty": task["difficulty"],
                    "prompt_kind": "templated", "pass": bool(passed),
                    "tests_passed": f"{n_ok}/{n_tot}", "fail_reason": fail_reason,
                    "seconds": round(dt, 1), "new_tokens": n_new, "truncated": bool(truncated),
                    "stopped_after_code": bool(stopped_after_code), "closed": bool(forcer.closed),
                    "close_step": forcer.close_step, "think_tokens": think_len,
                    "has_code_fence": has_code_fence, "valid_code": valid_code,
                    "rep8_tail": rep8_tail,
                    "first_trigger_step": steerer.first_trigger_step,
                    "active_steps": steerer.active_steps, "trigger_episodes": steerer.trigger_count,
                    "tail_astra_15": round(tail_astra_15, 4), "tail_astra_19": round(tail_astra_19, 4),
                }
                (mode_dir / f"{tid}.txt").write_text(gen_text, encoding="utf-8")
                summary.append(row)
                print(f"  [{mode}] {tid} {'PASS' if passed else 'FAIL'} | {n_ok}/{n_tot} | "
                      f"{n_new}t trunc={truncated} closed={forcer.closed} think={think_len} "
                      f"code={has_code_fence} rep8={rep8_tail} trig={steerer.first_trigger_step}/{steerer.active_steps} "
                      f"a19={tail_astra_19:.2f} {dt:.1f}s", flush=True)
        finally:
            if backups:
                s7.restore_weight_edit(layers, backups)
                print(f"[{mode}] weights restored", flush=True)
        (OUT_DIR / "summary.json").write_text(
            json.dumps({"prompt_kind": "templated", "model": "Qwen3.5-0.8B",
                        "modes": [m for m, _ in modes], "tasks": TASK_IDS, "rows": summary}, indent=2),
            encoding="utf-8",
        )

    n_pass = sum(1 for r in summary if r.get("pass"))
    print(f"\n=== TEMPLATED-EDIT-TEST done: {n_pass}/{len([r for r in summary if r.get('task_id')])} pass ===", flush=True)
    for r in summary:
        if r.get("task_id"):
            print(f"  {r['mode']:22s} {r['task_id']:10s} {'PASS' if r['pass'] else 'FAIL'} "
                  f"{r['tests_passed']} {r['new_tokens']}t trunc={r['truncated']} closed={r['closed']} "
                  f"think={r['think_tokens']} code={r['has_code_fence']}", flush=True)
    print("TEMPLATED_EDIT_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
