"""OpenAI-style ChatML template baseline on P100 (Qwen3.5-0.8B), abc390_b + abc388_b.

Prompt = Qwen apply_chat_template output (user message, add_generation_prompt=True)
with the trailing pre-placed empty think block '<think>\n\n</think>\n\n' stripped,
so the generation prompt ends at '<|im_start|>assistant\n' and the model decides
itself whether / how long to think. No system message (same as the Qwen-template
run -- structure unchanged, only the pre-placed think block removed).

Protocol (same as templated-edit-test.py baseline): greedy, max_new_tokens 2048,
StreamingBudgetForcer think_budget=None / code_budget=2048 / stop_after_code=16.
Baseline only, no edits, no steering. Saves per-task .txt + .npz (gen_ids +
top256, so the 590 run can compare token-by-token exactly) + summary.json.
"""
from __future__ import annotations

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
WORK_DIR = Path(__file__).resolve().parent
OUT_DIR = WORK_DIR / "runs" / "openai-template-baseline" / "baseline"
MODEL_DIR = BASE_DIR / "models" / "Qwen3.5-0.8B"
TASK_IDS = ["abc390_b", "abc388_b"]
MAX_NEW = 2048
STOP_AFTER_CODE = 16
THINK_SUFFIX = "<think>\n\n</think>\n\n"


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s3 = _load_mod("step3_bf", BASE_DIR / "step3-budget-forcing.py")
    all_at = {t["task_id"]: t for t in json.loads((BASE_DIR / "livecodebench" / "tasks-100.json").read_text(encoding="utf-8"))}
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    think_end_id = tok.convert_tokens_to_ids("</think>")
    tasks = []
    for tid in TASK_IDS:
        row = all_at[tid]
        raw_prompt = (row["question_content"]
            + "\n\nWrite a complete Python program that reads from standard input "
            "and writes the answer to standard output.")
        templ = tok.apply_chat_template([{"role": "user", "content": raw_prompt}],
                                        tokenize=False, add_generation_prompt=True)
        assert templ.endswith(THINK_SUFFIX), f"Qwen template tail changed: {templ[-80:]!r}"
        openai_prompt = templ[: -len(THINK_SUFFIX)]
        assert openai_prompt.endswith("<|im_start|>assistant\n"), repr(openai_prompt[-40:])
        tasks.append({"task_id": tid, "difficulty": row["difficulty"],
                      "prompt": openai_prompt, "tests": row["public_test_cases"]})
        print(f"task {tid}: qwen_tokens={len(tok(templ)['input_ids'])} openai_tokens={len(tok(openai_prompt)['input_ids'])}", flush=True)
        print(f"  openai tail: {openai_prompt[-60:]!r}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    eos_ids = model.generation_config.eos_token_id
    eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    print(f"generation_config eos_token_id={eos_ids!r} think_end_id={think_end_id}", flush=True)
    summary: list[dict[str, Any]] = []
    for task in tasks:
        tid = task["task_id"]
        inputs = tok(task["prompt"], return_tensors="pt").to("cuda")
        prompt_len = int(inputs["input_ids"].shape[1])
        forcer = s3.StreamingBudgetForcer(tokenizer=tok, prompt_len=prompt_len,
                                          think_end_id=think_end_id, think_budget=None,
                                          code_budget=MAX_NEW, max_total_tokens=MAX_NEW,
                                          stop_after_code=STOP_AFTER_CODE)
        stopper = s3.BudgetStoppingCriteria(forcer)
        t0 = time.time()
        try:
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs, max_new_tokens=MAX_NEW, do_sample=False,
                    logits_processor=LogitsProcessorList([forcer]),
                    stopping_criteria=StoppingCriteriaList([stopper]))
        finally:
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
        print(f"[baseline] {tid} {'PASS' if passed else 'FAIL'} | {n_ok}/{n_tot} | {n_new}t "
              f"trunc={truncated} closed={forcer.closed} think={forcer.close_step} "
              f"code={has_code_fence} rep8={rep8_tail} eos={ended_by_eos} "
              f"stopcode={stopped_after_code} {dt:.1f}s", flush=True)
        (OUT_DIR / f"{tid}.txt").write_text(gen_text, encoding="utf-8")
        np.savez(OUT_DIR / f"{tid}.npz",
                 gen_ids=gen_ids.cpu().numpy().astype(np.int32),
                 top256_probs=np.stack(forcer.top_probs) if forcer.top_probs else np.zeros((0, 256), np.float32),
                 top256_idx=np.stack(forcer.top_idx) if forcer.top_idx else np.zeros((0, 256), np.int32),
                 p_rest=np.array(forcer.p_rest, dtype=np.float32),
                 generated_text=np.array(gen_text), code=np.array(code), passed=np.bool_(passed))
        summary.append({"mode": "baseline", "task_id": tid, "difficulty": task["difficulty"],
                        "prompt_kind": "openai_chatml", "prompt": task["prompt"],
                        "pass": passed, "tests_passed": f"{n_ok}/{n_tot}", "fail_reason": fail_reason,
                        "seconds": round(dt, 1), "new_tokens": n_new, "truncated": truncated,
                        "stopped_after_code": stopped_after_code, "ended_by_eos": ended_by_eos,
                        "closed": forcer.closed, "close_step": forcer.close_step,
                        "think_tokens": (forcer.close_step + 1) if forcer.close_step is not None else None,
                        "has_code_fence": has_code_fence, "rep8_tail": rep8_tail,
                        "last_token_id": int(gen_ids[-1].item()) if n_new > 0 else None})
    (OUT_DIR.parent / "summary.json").write_text(json.dumps(
        {"prompt_kind": "openai_chatml", "model": "Qwen3.5-0.8B",
         "modes": ["baseline"], "tasks": TASK_IDS, "rows": summary}, indent=2, ensure_ascii=False), encoding="utf-8")
    n_pass = sum(1 for r in summary if r["pass"])
    print(f"=== OPENAI-TEMPLATE-BASELINE done: {n_pass}/{len(summary)} pass ===", flush=True)
    print("OPENAI_TEMPLATE_BASELINE_DONE", flush=True)


if __name__ == "__main__":
    main()
