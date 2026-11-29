"""Behavioral screening of Qwen3.5-0.8B BF16 GGUF on RX 590 via llama.cpp Vulkan.

Launches llama-server.exe on Vulkan0 (keeping CUDA/P100 untouched), streams raw
greedy completions matching step4/step6 prompts, records </think> closure step,
tail 8-gram repetition rate, code extraction, and test pass/fail results.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_GGUF = BASE_DIR / "models" / "Qwen3.5-0.8B-GGUF" / "Qwen3.5-0.8B-BF16.gguf"
DEFAULT_TOK_DIR = BASE_DIR / "models" / "Qwen3.5-0.8B"
DEFAULT_SERVER_BIN = Path(
    os.environ.get(
        "LLAMA_SERVER_BIN",
        r"F:\Dev\computer-use\llama-b10868-bin-win-vulkan-x64\llama-server.exe",
    )
)
DEFAULT_RUNNER = os.environ.get("AGY_RUN_BIN", r"F:\Dev\Antigravity\agy-run.exe")


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 90.0) -> None:
    """Poll llama-server /health until ready or raise on exit/timeout."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except (urllib.error.URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")


def stream_completion(
    base_url: str,
    prompt: str,
    max_new_tokens: int,
    stop_after_code: int,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int | None = None,
) -> dict[str, Any]:
    """Stream /completion from llama-server and mirror stop-after-code."""
    payload: dict[str, Any] = {
        "prompt": prompt,
        "temperature": temperature,
        "top_k": 1 if temperature <= 0.0 else 40,
        "top_p": 1.0 if temperature <= 0.0 else top_p,
        "repeat_penalty": 1.0,
        "n_predict": max_new_tokens,
        "stream": True,
        "cache_prompt": False,
    }
    if seed is not None:
        payload["seed"] = seed
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[str] = []
    n_tokens = 0
    closed = False
    close_step: int | None = None
    code_closed_step: int | None = None
    stopped_after_code = False
    stop_reason = "unknown"

    with urllib.request.urlopen(req, timeout=600.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            ev = json.loads(body)
            piece = ev.get("content", "")
            if piece:
                chunks.append(piece)
                n_tokens += max(1, len(ev.get("tokens", [])) or 1)
                text_now = "".join(chunks)
                if not closed and "</think>" in text_now:
                    closed = True
                    close_step = n_tokens - 1
                if (
                    stop_after_code > 0
                    and closed
                    and close_step is not None
                    and code_closed_step is None
                ):
                    after = text_now.split("</think>", 1)[1]
                    if re.search(r"```python\s*.*?```", after, re.DOTALL):
                        code_closed_step = n_tokens - 1
                if (
                    stop_after_code > 0
                    and code_closed_step is not None
                    and (n_tokens - code_closed_step - 1) >= stop_after_code
                ):
                    stopped_after_code = True
                    stop_reason = "stop_after_code"
                    break
            if ev.get("stop"):
                stop_reason = ev.get("stop_type", "stop")
                break

    return {
        "text": "".join(chunks),
        "n_chunks": n_tokens,
        "closed": closed,
        "close_step": close_step,
        "stopped_after_code": stopped_after_code,
        "stop_reason": stop_reason,
    }


def compute_tok_rep8(tok: Any, text: str, tail_len: int = 512) -> tuple[int, float]:
    """Compute token count and 8-gram repetition rate over the tail window."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    tail = ids[max(0, len(ids) - tail_len) :]
    if len(tail) < 8:
        return len(ids), 0.0
    ngrams = [tuple(tail[j : j + 8]) for j in range(len(tail) - 7)]
    return len(ids), round(1.0 - len(set(ngrams)) / len(ngrams), 4)


def load_tasks(suite: str, limit: int | None, task_ids: str | None = None) -> list[dict[str, Any]]:
    """Load held-out tasks matching step4 (leetcode) or AtCoder task suites."""
    if suite == "leetcode":
        s4 = _load_mod("step4_lc", BASE_DIR / "step4-leetcode-rollout.py")
        rows = s4.load_leetcode_tasks({"easy", "medium"}, None)
        tasks = [
            {
                "task_id": r["question_title"],
                "difficulty": r["difficulty"],
                "kind": "leetcode",
                "prompt": (
                    r["question_content"]
                    + "\n\nStarter code:\n"
                    + r["starter_code"]
                    + "\n\nWrite a complete Python solution implementing the Solution class above."
                ),
                "func_name": (
                    json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
                )["func_name"],
                "tests": json.loads(r["public_test_cases"]),
            }
            for r in rows
        ]
    elif suite in ("atcoder_rest", "atcoder_all"):
        seen: set[str] = set()
        if suite == "atcoder_rest":
            seen_summary = BASE_DIR / "runs" / "step6-Qwen3.5-0.8B-raw30" / "summary.json"
            if seen_summary.exists():
                seen = {r["task_id"] for r in json.loads(seen_summary.read_text(encoding="utf-8")).get("tasks", [])}
        all_rows = json.loads((BASE_DIR / "livecodebench" / "tasks-100.json").read_text(encoding="utf-8"))
        tasks = [
            {
                "task_id": r["task_id"],
                "difficulty": r["difficulty"],
                "kind": "atcoder",
                "prompt": (
                    r["question_content"]
                    + "\n\nWrite a complete Python program that reads from standard input "
                    + "and writes the answer to standard output."
                ),
                "tests": r["public_test_cases"],
            }
            for r in all_rows
            if r["task_id"] not in seen
        ]
    else:
        raise ValueError(f"Unknown suite: {suite}")

    if task_ids:
        want = {s.strip() for s in task_ids.split(",") if s.strip()}
        tasks = [t for t in tasks if t["task_id"] in want]
    return tasks[:limit] if limit is not None else tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=("leetcode", "atcoder_rest", "atcoder_all"), default="leetcode")
    ap.add_argument("--gguf", default=str(DEFAULT_GGUF))
    ap.add_argument("--server-bin", default=str(DEFAULT_SERVER_BIN))
    ap.add_argument("--runner", default=DEFAULT_RUNNER)
    ap.add_argument("--device", default="Vulkan0")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--stop-after-code", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--samples-per-task", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=20261125)
    ap.add_argument("--task-ids", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else BASE_DIR / "runs" / f"rx590-08b-{args.suite}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: list[dict[str, Any]] = []
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8")).get("tasks", [])
    done_pairs = {(r["task_id"], int(r.get("sample_idx", 0))) for r in summary}

    tasks = load_tasks(args.suite, args.limit, args.task_ids)
    s3 = _load_mod("step3_bf", BASE_DIR / "step3-budget-forcing.py")
    s4 = _load_mod("step4_lc", BASE_DIR / "step4-leetcode-rollout.py")
    tok = AutoTokenizer.from_pretrained(str(DEFAULT_TOK_DIR))

    cmd = []
    if args.runner and Path(args.runner).exists():
        cmd.append(args.runner)
    cmd.extend([
        args.server_bin,
        "-m", args.gguf,
        "-dev", args.device,
        "-ngl", "99",
        "-c", "4096",
        "-np", "1",
        "-sp",
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ])

    print(f"=== RX 590 screening ({args.suite}): {len(tasks)} tasks -> {out_dir} ===")
    print(f"Launching llama-server on {args.device} port {args.port}...")
    server_log = open(out_dir / "server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, text=True)
    base_url = f"http://127.0.0.1:{args.port}"

    multi_mode = args.samples_per_task > 1 or args.temperature > 0.0
    try:
        wait_server_ready(base_url, proc)
        print("llama-server ready.")
        for idx, task in enumerate(tasks):
            tid = task["task_id"]
            for s_idx in range(args.samples_per_task):
                if (tid, s_idx) in done_pairs:
                    continue
                seed = (args.seed_base + idx * 100 + s_idx) if multi_mode else None
                t0 = time.time()
                res = stream_completion(
                    base_url,
                    task["prompt"],
                    args.max_new_tokens,
                    args.stop_after_code,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=seed,
                )
                dt = time.time() - t0
                text = res["text"]
                n_tok, rep8 = compute_tok_rep8(tok, text)
                code = s3.extract_code(text)
                if not code:
                    n_ok, n_tot, fail_reason = 0, len(task["tests"]), "no code extracted"
                elif task["kind"] == "leetcode":
                    n_ok, n_tot, fail_reason = s4.run_functional_tests(code, task["func_name"], task["tests"])
                else:
                    n_ok, n_tot, fail_reason = s3.run_io_tests(code, task["tests"])
                passed = n_ok == n_tot and n_tot > 0
                truncated = (res["stop_reason"] == "limit") or (
                    not res["stopped_after_code"] and n_tok >= args.max_new_tokens - 4
                )
                has_code_fence = "```python" in (text.split("</think>", 1)[1] if "</think>" in text else text)

                row: dict[str, Any] = {
                    "task_id": tid,
                    "difficulty": task["difficulty"],
                    "pass": bool(passed),
                    "tests_passed": f"{n_ok}/{n_tot}",
                    "fail_reason": fail_reason,
                    "seconds": round(dt, 1),
                    "new_tokens": n_tok,
                    "tok_per_s": round(n_tok / dt, 2) if dt > 0 else 0.0,
                    "truncated": bool(truncated),
                    "stopped_after_code": bool(res["stopped_after_code"]),
                    "stop_reason": res["stop_reason"],
                    "closed": bool(res["closed"]),
                    "close_step": res["close_step"],
                    "has_code_fence": bool(has_code_fence),
                    "tok_rep8_tail": rep8,
                }
                if multi_mode:
                    row["sample_idx"] = s_idx
                    row["seed"] = seed
                    txt_name = f"{tid}__s{s_idx}.txt"
                else:
                    txt_name = f"{tid}.txt"
                (out_dir / txt_name).write_text(text, encoding="utf-8")
                summary.append(row)
                done_pairs.add((tid, s_idx))
                summary_path.write_text(
                    json.dumps({"mode": f"rx590_0.8B_{args.suite}", "tasks": summary}, indent=2),
                    encoding="utf-8",
                )
                tag_s = f"[s{s_idx}] " if multi_mode else ""
                print(
                    f"  [{idx + 1}/{len(tasks)}] {tag_s}{tid} ({task['difficulty']}) "
                    f"{'PASS' if passed else 'FAIL'} | {n_tok}t ({row['tok_per_s']:.1f} t/s) "
                    f"trunc={truncated} close={res['close_step']} rep8={rep8:.3f}"
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        server_log.close()

    n_pass = sum(1 for r in summary if r["pass"])
    n_trunc = sum(1 for r in summary if r["truncated"])
    print(f"\n=== RX590 {args.suite} done: {len(summary)} tasks | pass={n_pass} trunc={n_trunc} ===")


if __name__ == "__main__":
    main()
