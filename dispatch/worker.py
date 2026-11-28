"""Dispatch worker (Step 5h, DESIGN.md section 2(i) / section 3.6).

One worker process per device. The worker IS the arena holder: it loads
the model once, prepares the decode graph once at max Tmax, and reuses
the backend + buffer across tasks (reset() between tasks, no unprepare).
It pulls task rows from the queue (dispatch.queue.claim), runs each
through the gated job's run_one_task, and records done/failed.

Chunked prefill only: the resident prefill would need a second copy of
the weights next to the held decode graph, so the worker always steps
the prompt through decode_step (--prefill-chunk, default 512 from
jobs/gated/config.py). The resident path stays available to the one-off
job (jobs/run_gated.py), which frees the graph between tasks.

The worker never learns what a parameter or a task means: it applies
the run dict to the job's args namespace (run_gated._apply_run_dict)
and runs the task id it was given. All job semantics live in the job.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Repos (the worker lives in python-torch-vulkan, next to the research repo).
BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO = BACKEND_DIR.parent / "llm-info-geometry"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(BACKEND_DIR))

from core import tasks as core_tasks  # noqa: E402
from core import vectors as core_vectors  # noqa: E402

import jobs.run_gated as run_gated  # noqa: E402
import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from dispatch import queue as dispatch_queue  # noqa: E402


class Worker:
    """Arena holder for one backend."""

    def __init__(self, *, backend_name: str, worker_id: str,
                 tmax: int = 2816, chunk_size: int = 512,
                 db_path: Path | str = dispatch_queue.DEFAULT_DB,
                 max_buffer_mib: int = 4095):
        self.backend_name = backend_name
        self.worker_id = worker_id
        self.tmax = int(tmax)
        self.chunk_size = int(chunk_size)
        self.db_path = Path(db_path)
        self.max_buffer_mib = int(max_buffer_mib)
        self.job_cfg = run_gated.load_job_config()
        self.backend_dir = Path(self.job_cfg.BACKEND_DIR)
        self.tok: Any = None
        self.backend: Any = None
        self.steer_vecs: dict[int, np.ndarray] = {}
        self.dw_orthj19: np.ndarray | None = None
        self.vecs_full: dict[str, Any] | None = None
        self.u_astra: dict[int, np.ndarray] | None = None
        self.s4: Any = None
        self._tasks100: dict[str, dict[str, Any]] | None = None
        self._conn = None

    # -- arena --------------------------------------------------------------
    def start(self) -> None:
        """Load the model + vectors once; bind the decode graph once."""
        if self.backend_name == "vulkan":
            # Size the ggml Vulkan buffer pool before the backend loads.
            os.environ["GGML_VK_FORCE_MAX_BUFFER_SIZE"] = str(
                self.max_buffer_mib * 1024 * 1024)
        self.tok = AutoTokenizer.from_pretrained(str(self.job_cfg.MODEL_DIR))
        from backends import get_backend  # noqa: E402
        if self.backend_name == "vulkan":
            vectors_path = Path(self.job_cfg.VECTORS_DEFAULT)
            self.steer_vecs, self.dw_orthj19 = core_vectors.load_gated_vectors(
                vectors_path)
            print(f"[worker {self.worker_id}] vectors {vectors_path}", flush=True)
        else:
            self.vecs_full = core_vectors.build_steering_vectors(
                self.job_cfg.MODEL_DIR, self.job_cfg.ASTRA_NPZ,
                self.job_cfg.JLENS_08B, self.job_cfg.RAW30_DIR, j_top_k=128)
            to_np = lambda v: np.asarray(v, dtype=np.float32)  # noqa: E731
            self.steer_vecs = {15: to_np(self.vecs_full["trig_orthj"][15]),
                               19: to_np(self.vecs_full["trig_orthj"][19])}
            self.dw_orthj19 = to_np(self.vecs_full["dw_orthj"][19])
            self.u_astra = {15: to_np(self.vecs_full["astra_dir"][15]),
                            19: to_np(self.vecs_full["astra_dir"][19])}
            self.s4 = run_gated._load_module(
                "step4_lc", REPO / "step4-leetcode-rollout.py")
            print(f"[worker {self.worker_id}] vectors built from "
                  f"{self.job_cfg.RAW30_DIR}", flush=True)
        self.backend = get_backend(self.backend_name, self.backend_dir)
        self.backend.load(self.job_cfg.MODEL_DIR, config=self.job_cfg)
        # Bind the decode graph once at max Tmax (the arena). The runner
        # skips prepare() when prepared_tmax already covers the task.
        self.backend.prepare(self.tmax)
        print(f"[worker {self.worker_id}] backend={self.backend_name} "
              f"prepared tmax={self.tmax} (prepared_tmax="
              f"{self.backend.prepared_tmax})", flush=True)
        self._conn = dispatch_queue.connect(self.db_path)

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # -- one task -------------------------------------------------------------
    def _args_for(self, run: dict[str, Any]) -> argparse.Namespace:
        args = run_gated.build_parser().parse_args([])
        run_gated._apply_run_dict(args, run)
        # The worker always runs on its own backend. The run's "backend"
        # is only a queue hint (backend_hint / claim preference), not an
        # instruction: a row stolen by another backend's worker must run
        # on THAT worker's backend, or the gate conventions and output
        # writer would mismatch the backend the worker actually holds.
        args.device = self.backend_name
        # Provenance for the per-task summary (the job's main sets this
        # after loading vectors; the worker loads them in start()).
        args.vectors = str(self.job_cfg.VECTORS_DEFAULT)
        # Worker rule: chunked prefill only (see module docstring).
        args.no_prefill = False
        args.prefill_chunk = int(run.get("prefill_chunk", self.chunk_size))
        return args

    def _row_for(self, args: argparse.Namespace,
                 task_id: str) -> tuple[dict[str, Any], list[int]]:
        """Task record + prompt ids, same branching as the job's main."""
        if args.device == "vulkan":
            if self._tasks100 is None:
                self._tasks100 = core_tasks.load_tasks100(REPO)
            row = self._tasks100[task_id]
            return row, run_gated.build_prompts(self.tok, row)[args.mode]
        selected = core_tasks.select_tasks(args.suite, None, task_id, REPO)
        row = selected[0]
        return row, [int(x) for x in
                     self.tok(row["prompt"], return_tensors=None)["input_ids"]]

    def run_task_row(self, task_row: dict[str, Any]) -> str:
        """Run one claimed queue row; returns the result path."""
        run = json.loads(task_row["run_json"] or "{}")
        if run.get("job") == "sample":
            # Sampling survey (Step 1b): the sample job owns its own path
            # (args, prompts, outputs). This branch is transitional -- Step 6
            # Phase 1 (IoC) replaces it with a proper job interface; the
            # gated path below is untouched.
            import jobs.sample as sample_job  # noqa: E402
            return sample_job.run_task_row(self, task_row)
        if run.get("job") == "patch":
            # Activation patching (Step 5): the patch job owns its own path
            # (args, prompts, outputs). This branch is transitional -- Step 6
            # Phase 1 (IoC) replaces it with a proper job interface; the
            # gated path below is untouched.
            import jobs.patch as patch_job  # noqa: E402
            return patch_job.run_task_row(self, task_row)
        if run.get("job") == "randprompt":
            # Random-prompt DMD screen: the randprompt job owns its own
            # path (args, prompts, outputs). Transitional -- Step 6
            # Phase 1 (IoC) replaces it with a proper job interface; the
            # gated path below is untouched.
            import jobs.randprompt as randprompt_job  # noqa: E402
            return randprompt_job.run_task_row(self, task_row)
        if run.get("job") == "capture":
            # Residual capture (Step 2): the capture job owns its own path
            # (args, prompts, outputs). This branch is transitional -- Step 6
            # Phase 1 (IoC) replaces it with a proper job interface; the
            # gated path below is untouched.
            import jobs.capture as capture_job  # noqa: E402
            return capture_job.run_task_row(self, task_row)
        task_id = task_row["task_id"]
        args = self._args_for(run)
        args.task = task_id
        row, prompt_ids = self._row_for(args, task_id)
        out_dir = run_gated.resolve_out_dir(args, self.backend_dir, [task_id])
        out_dir.mkdir(parents=True, exist_ok=True)
        summ = run_gated.run_one_task(
            self.backend, self.tok, row, task_id, prompt_ids, args, out_dir,
            self.steer_vecs, self.dw_orthj19, self.job_cfg, s4=self.s4,
            vecs_full=self.vecs_full, u_astra=self.u_astra)
        if summ.get("status") != "done":
            # Validation fail / error: the queue records it as failed (the
            # per-task validation json on disk keeps the evidence).
            raise RuntimeError(
                f"task {task_id} ended with status {summ.get('status')}: "
                f"{summ.get('error', summ.get('fail_reason', ''))}")
        if args.device == "vulkan":
            # run_one_task wrote the per-task summary itself.
            return str(out_dir / f"{args.strategy}-{task_id}-summary.json")
        # cuda/cpu: the job's main loop owns the run summary.json; the
        # worker appends this task's row itself (same fields, same tag).
        from core import output as core_output  # noqa: E402
        tag = core_output.step7_tag(
            run_gated.CUDA_MODE, args.alpha, args.strategy,
            args.exit, args.exit_steps, 2.0, False)
        summary_path = out_dir / "summary.json"
        rows = core_output.read_summary_rows(summary_path)
        if summ.get("status") == "done":
            rows.append(summ.pop("step7_row"))
            core_output.write_step7_summary(summary_path, tag,
                                            args.strategy, rows)
        return str(summary_path)

    # -- main loop ------------------------------------------------------------
    def serve(self, *, once: bool = False, max_tasks: int | None = None) -> int:
        """Pull + run until the queue is empty (or once / max_tasks)."""
        n_done = 0
        n_failed = 0
        while True:
            if max_tasks is not None and n_done + n_failed >= max_tasks:
                break
            task_row = dispatch_queue.claim(self._conn, self.worker_id,
                                            self.backend_name)
            if task_row is None:
                print(f"[worker {self.worker_id}] queue empty", flush=True)
                break
            t0 = time.perf_counter()
            print(f"[worker {self.worker_id}] claimed row {task_row['id']} "
                  f"task={task_row['task_id']} strategy={task_row['strategy']} "
                  f"backend_hint={task_row['backend_hint']}", flush=True)
            try:
                result_path = self.run_task_row(task_row)
                dispatch_queue.mark_done(self._conn, task_row["id"], result_path)
                n_done += 1
                print(f"[worker {self.worker_id}] done row {task_row['id']} "
                      f"-> {result_path} ({time.perf_counter() - t0:.1f}s)",
                      flush=True)
            except Exception as exc:  # noqa: BLE001 - record and continue
                dispatch_queue.mark_failed(self._conn, task_row["id"], repr(exc))
                n_failed += 1
                print(f"[worker {self.worker_id}] FAILED row {task_row['id']}: "
                      f"{exc!r}", flush=True)
            if once:
                break
        print(f"[worker {self.worker_id}] served done={n_done} failed={n_failed}",
              flush=True)
        return n_done
