"""Generic dispatch worker (Step 6 Phase 3, T1 IoC).

One worker per device; a child of the supervisor (dispatch/run.py). It
holds ONE backend (the arena: model loaded once, decode graph prepared
once at start, reset-only between tasks) and runs the tasks the supervisor
assigns it over a localhost TCP socket (JSON lines).

The worker is generic: it never imports a job package (guard rule 3).
Each job implements the JobRunner protocol (dispatch/job_runner.py) in
its own runner module; the worker loads the runners by dotted path
(--job-runner, default: all five jobs), asks each runner to prepare its
per-worker context (tokenizer, vectors, job config -- the runner's own
dataclass, e.g. GatedJobContext), and passes that context through
unchanged. The only thing the worker reads off a context is the generic
``ctx.job_cfg`` (every runner's context carries its job config): it needs
``job_cfg.MODEL_DIR`` to load the backend and passes the config through
to ``backend.load``. Job-specific fields (the gated steering vectors and
their companions) never appear here (design Tweak 1).

Run from the backend repo (the supervisor spawns it this way; it also
works by hand against a running supervisor):

    python -m dispatch.worker --worker-id vulkan-1 --backend vulkan
    python -m dispatch.worker --worker-id cuda-1 --backend cuda

The worker exits when the supervisor closes the connection (shutdown) or
the socket breaks; the supervisor requeues its in-flight row and
restarts it. It never exits on an empty queue -- the supervisor owns the
queue, so the worker waits for more work.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

from dispatch.job_runner import JobRunner, load_runner, parse_runner_specs  # noqa: E402

BACKEND_DIR = Path(__file__).resolve().parents[1]

DEFAULT_RUNNERS = (
    "gated=jobs.gated.runner:GatedRunner",
    "sample=jobs.sample_runner:SampleRunner",
    "patch=jobs.patch_runner:PatchRunner",
    "randprompt=jobs.randprompt_runner:RandpromptRunner",
    "capture=jobs.capture_runner:CaptureRunner",
)


class _RowDeclined(Exception):
    """Claim-time decline: the row does not fit this worker's ctx_max.

    Not a failure: serve() reports it as a decline and the supervisor
    offers the row to another device (or runs the placement fallbacks).
    """

    def __init__(self, reason: str, *, required_ctx: int, ctx_max: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.required_ctx = int(required_ctx)
        self.ctx_max = int(ctx_max)


def is_oom_error(exc: BaseException) -> bool:
    """True when an exception looks like an out-of-memory failure (6g).

    The backends raise different types, so this is message /
    class-name based (the worker never imports a backend module):
    - torch.OutOfMemoryError (class name "OutOfMemoryError") and any
      exception whose message says "out of memory" (torch CUDA OOM);
    - host MemoryError;
    - ggml allocation failures raise RuntimeError("... returned NULL")
      (ggml_backend_alloc_ctx_tensors / ggml_init / ggml_new_tensor_*).
    Anything else (a wiring bug, a non-finite-logits error, a
    validation failure, a ggml graph-compute failure) is NOT an OOM
    and is reported as failed, not migrated.
    """
    if isinstance(exc, MemoryError):
        return True
    if type(exc).__name__ in ("OutOfMemoryError", "CUDAOutOfMemoryError"):
        return True
    msg = str(exc).lower()
    if "out of memory" in msg:
        return True
    if "returned null" in msg and ("ggml" in msg or "alloc" in msg
                                  or "tensor" in msg):
        return True
    return False


class Worker:
    """One backend, one arena, driven by the supervisor over IPC."""

    def __init__(
        self,
        *,
        backend_name: str,
        worker_id: str,
        runners: dict[str, JobRunner],
        ctx: int = 2816,
        u_batch: int = 512,
        max_buffer_mib: int = 4095,
        supervisor_host: str = "127.0.0.1",
        supervisor_port: int = 8765,
    ) -> None:
        self.backend_name = backend_name
        self.worker_id = worker_id
        self._runners = dict(runners)
        self.ctx = ctx
        self.u_batch = u_batch
        self.max_buffer_mib = max_buffer_mib
        self.supervisor_host = supervisor_host
        self.supervisor_port = supervisor_port
        self.backend: Any = None
        self._ctx_max: int | None = None
        self._probe_bytes: int | None = None
        self._effective_bytes_per_token: int | None = None
        self._ctxs: dict[str, Any] = {}
        self._sock: socket.socket | None = None
        self._f: Any = None

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Load the backend (arena) + prepare the default runner, then connect.

        Phase 6d order: load -> startup probe (single-alloc ceiling) ->
        measure the effective bytes/token (vulkan differential binds) ->
        formula ctx_max -> bind at the configured ctx -> connect.
        """
        if self.backend_name == "vulkan":
            os.environ["GGML_VK_FORCE_MAX_BUFFER_SIZE"] = str(
                self.max_buffer_mib * 1024 * 1024
            )
        default_name = "gated" if "gated" in self._runners else next(iter(self._runners))
        default_ctx = self._ctx_for(default_name, self._runners[default_name])
        job_cfg = default_ctx.job_cfg  # generic: every runner ctx carries it
        # Lazy: keeps `import dispatch.worker` importable from any cwd (the
        # package __init__ re-exports Worker; backends/ needs BACKEND_DIR).
        from backends import get_backend  # noqa: E402
        self.backend = get_backend(self.backend_name, BACKEND_DIR)
        self.backend.load(job_cfg.MODEL_DIR, config=job_cfg)
        self._probe_bytes = self._startup_probe()
        self._effective_bytes_per_token = self._measure_effective_rate()
        self._ctx_max = self._formula_ctx_max()
        self._bind_with_degrade()
        print(
            f"[worker {self.worker_id}] backend={self.backend_name} prepared ctx={self.ctx} (prepared_ctx={self.backend.prepared_ctx}) ctx_max={self._ctx_max}",
            flush=True,
        )
        self._connect()

    # -- Phase 6d: effective rate + formula ctx_max + startup probe ------
    def _formula_ctx_max(self):
        # ctx_max from the design formula (backends.base.compute_ctx_max),
        # written in CUDA mode: free is defined as excluding weights, so
        # the backend reports free_excluding_weights_bytes() (vulkan
        # weights are resident from load() since Step 7, so free already
        # excludes them; torch free already excludes them). The divisor
        # is the measured effective
        # bytes/token when the backend measured one, else the exact
        # kv_bytes_per_token. Backends that cannot report device memory
        # (cpu) fall back to the configured ctx; the fallback is printed,
        # not silent.
        from backends.base import compute_ctx_max, ctx_max_reserve_bytes  # noqa: E402
        try:
            free_excl = int(self.backend.free_excluding_weights_bytes())
            if self._effective_bytes_per_token is not None:
                kv_effective = int(self._effective_bytes_per_token)
            else:
                kv_effective = int(self.backend.kv_bytes_per_token)
        except NotImplementedError as exc:
            print(f"[worker {self.worker_id}] ctx_max: backend cannot report memory ({exc}); using configured ctx={self.ctx}", flush=True)
            return int(self.ctx)
        reserve = ctx_max_reserve_bytes(free_excl)
        ctx_max = compute_ctx_max(free_excl, kv_effective)
        print(f"[worker {self.worker_id}] ctx_max formula: free_excl={free_excl} reserve={reserve} kv_effective={kv_effective} ctx_max={ctx_max}", flush=True)
        if ctx_max <= 0:
            raise RuntimeError(f"formula ctx_max={ctx_max} <= 0 (free_excl={free_excl} reserve={reserve} kv_effective={kv_effective}); refusing to start")
        return int(ctx_max)

    def _startup_probe(self):
        # Phase 6d (Q1): the single-allocation probe NO LONGER feeds the
        # ctx formula. Its roles are the u_batch / single-chunk ceiling
        # and a sanity check that the largest single tensor the backend
        # needs fits under the cap: the embed leaf (vocab x hidden x
        # 4 bytes, about 0.95 GiB for this model). Probe errors print
        # and pass; the probe never refuses startup.
        try:
            probe_bytes = int(self.backend.probe_max_single_alloc_bytes())
        except NotImplementedError as exc:
            print(f"[worker {self.worker_id}] probe: not supported ({exc})", flush=True)
            return None
        except Exception as exc:
            print(f"[worker {self.worker_id}] probe: failed ({type(exc).__name__}: {exc}); continuing without a probe ceiling", flush=True)
            return None
        embed_bytes = int(self.backend.vocab_size) * int(self.backend.hidden_size) * 4
        fits = probe_bytes >= embed_bytes
        print(f"[worker {self.worker_id}] probe: max_single_alloc={probe_bytes} embed_leaf={embed_bytes} fits={fits}", flush=True)
        if not fits:
            print(f"[worker {self.worker_id}] probe: WARNING max single alloc {probe_bytes} is below the embed leaf {embed_bytes}; binds will fail", flush=True)
        return int(probe_bytes)

    def _measure_effective_rate(self):
        # Phase 6d (Q3): differential measurement, vulkan only. Torch
        # returns None (KV exact from config) and cpu is not measured.
        # A failed measurement prints and falls back to kv_bytes_per_token;
        # it never refuses startup (the formula stays usable, optimistic
        # on vulkan -- the bind ladder and the decline protocol still
        # protect the run).
        try:
            rate = self.backend.measure_effective_bytes_per_token()
        except NotImplementedError as exc:
            print(f"[worker {self.worker_id}] measure: not supported ({exc})", flush=True)
            return None
        except Exception as exc:
            print(f"[worker {self.worker_id}] measure: failed ({type(exc).__name__}: {exc}); falling back to kv_bytes_per_token", flush=True)
            return None
        if rate is None:
            print(f"[worker {self.worker_id}] measure: not needed (kv exact); using kv_bytes_per_token", flush=True)
            return None
        print(f"[worker {self.worker_id}] measure: effective_bytes_per_token={int(rate)}", flush=True)
        return int(rate)

    def _reprobe_after_oom(self):
        # Phase 6d (Q4): re-probe ONLY on OOM -- re-measure the effective
        # rate and recompute ctx_max from current free, then tell the
        # supervisor the new ctx_max (best effort: before connect there
        # is no supervisor to tell yet; the hello carries the fresh
        # value). Never raises: on any failure the old ctx_max stands.
        try:
            self._effective_bytes_per_token = self._measure_effective_rate()
            self._ctx_max = self._formula_ctx_max()
        except Exception as exc:
            print(f"[worker {self.worker_id}] re-probe after OOM failed ({type(exc).__name__}: {exc}); keeping ctx_max={self._ctx_max}", flush=True)
            return
        print(f"[worker {self.worker_id}] re-probed after OOM: ctx_max={self._ctx_max}", flush=True)
        if self._f is not None:
            try:
                self._send({"type": "ctx_max", "ctx_max": int(self._ctx_max)})
                self._recv()  # ack (None means the supervisor went away)
            except (OSError, ValueError):
                pass

    def _bind_with_degrade(self):
        # Bind the arena at the configured ctx; if that does not fit,
        # re-probe (Q4) and retry once at the recomputed ctx_max, then
        # fail loudly.
        try:
            self.backend.prepare(self.ctx)
            return
        except Exception as exc:
            print(f"[worker {self.worker_id}] prepare(ctx={self.ctx}) failed ({type(exc).__name__}: {exc})", flush=True)
        self._reprobe_after_oom()
        if self._ctx_max is not None and 0 < self._ctx_max < self.ctx:
            print(f"[worker {self.worker_id}] degrading: retrying prepare() at re-probed ctx_max={self._ctx_max}", flush=True)
            self.backend.prepare(self._ctx_max)
            self.ctx = int(self._ctx_max)
            print(f"[worker {self.worker_id}] degraded bind OK at ctx={self.ctx}", flush=True)
            return
        raise RuntimeError(f"prepare(ctx={self.ctx}) failed and no smaller re-probed ctx_max to degrade to (ctx_max={self._ctx_max})")


    def close(self) -> None:
        if self._f is not None:
            try:
                self._f.close()
            except OSError:
                pass
            self._f = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self.backend is not None:
            self.backend.close()
            self.backend = None

    # -- supervisor IPC -----------------------------------------------------

    def _connect(self) -> None:
        self._sock = socket.create_connection(
            (self.supervisor_host, self.supervisor_port), timeout=30
        )
        self._f = self._sock.makefile("rwb")
        self._send({
            "type": "hello",
            "worker_id": self.worker_id,
            "backend": self.backend_name,
            "ctx_max": int(self._ctx_max) if self._ctx_max is not None else int(self.ctx),
            "effective_bytes_per_token": self._effective_bytes_per_token,
        })
        msg = self._recv()
        if msg is None or msg.get("type") != "welcome":
            raise RuntimeError(
                f"supervisor did not welcome {self.worker_id}: {msg!r}"
            )
        print(
            f"[worker {self.worker_id}] connected to supervisor "
            f"{self.supervisor_host}:{self.supervisor_port}",
            flush=True,
        )

    def _send(self, msg: dict[str, Any]) -> None:
        assert self._f is not None
        self._f.write((json.dumps(msg) + "\n").encode("utf-8"))
        self._f.flush()

    def _recv(self) -> dict[str, Any] | None:
        assert self._f is not None
        line = self._f.readline()
        if not line:
            return None
        return json.loads(line.decode("utf-8"))

    # -- one task -----------------------------------------------------------

    def _ctx_for(self, job: str, runner: JobRunner) -> Any:
        """The runner's prepared context (lazy; the default is eager in start())."""
        if job not in self._ctxs:
            print(f"[worker {self.worker_id}] preparing runner {job!r} ...", flush=True)
            self._ctxs[job] = runner.prepare(self.backend_name, BACKEND_DIR)
        return self._ctxs[job]

    def run_task_row(
        self, row: dict[str, Any]
    ) -> tuple[str, dict[str, Any] | None]:
        """Run one supervisor-assigned row.

        Returns (result path, TaskState dict). The state is the job's
        updated task_state from the summary (or None if the job did
        not report one); serve() sends it back to the supervisor with
        the done outcome.
        """
        run = row["run"]
        job = str(run.get("job", "gated"))
        runner = self._runners.get(job)
        if runner is None:
            raise RuntimeError(
                f"unknown job {job!r} for row {row['id']} (no runner "
                f"registered; registered: {sorted(self._runners)})"
            )
        task_id = row["task_id"]
        ctx = self._ctx_for(job, runner)
        args = runner.build_args(run)
        # The worker always runs on its own backend. The row's "backend"
        # is a hard field (Phase 6d): the supervisor only offers a row
        # to a worker whose backend matches or is in its accepted list,
        # so this assignment is a consistency check, not a fallback.
        args.device = self.backend_name
        args.task = task_id
        # Worker rule: chunked prefill only (no saved-prefill reuse).
        args.no_prefill = False
        args.u_batch = int(run.get("u_batch", self.u_batch))
        # Placement fallback note (Phase 6d): the supervisor records it
        # on the row when the row was placed via a fallback; the job
        # copies it into the per-task summary.
        note = row.get("fallback_note")
        if note:
            args.placement_note = str(note)
        # Phase 6e: TaskState rides on the row as an opaque JSON dict
        # (the supervisor never reads its fields -- guard rule 7); the
        # worker passes it through on args, following the
        # placement_note pattern. The job deserializes it, updates it,
        # and returns it in the summary.
        args.task_state = row.get("task_state")
        # Phase 6g: mid-run progress reports. The job (gated) calls
        # this every progress_every generated tokens with a TaskState
        # dict snapshot; the supervisor stores it opaquely on the row
        # (see the "progress" message type), so a dead worker's row
        # is requeued WITH its last-known state. Best effort only --
        # a lost report just means the supervisor holds an older
        # state; it must never kill the task.
        def _report_progress(state_dict: dict[str, Any]) -> None:
            try:
                self._send({"type": "progress", "row_id": row["id"],
                            "task_state": state_dict})
                self._recv()  # ack (None means the supervisor went away)
            except (AssertionError, OSError, ValueError):
                pass

        args.on_progress = _report_progress
        row_data, prompt_ids = runner.load_row(ctx, args, task_id)
        # Claim-time decline (Phase 6d fallback -- dispatch-time placement
        # is primary): the supervisor places by max_new alone when the
        # run carries no prompt length; the worker knows the true prompt
        # length now. Declining raises _RowDeclined, which serve() turns
        # into a decline message (no failure, no attempt burned).
        max_new = int(getattr(args, "max_new", 2048) or 2048)
        required_ctx = len(prompt_ids) + max_new
        ctx_max = self._ctx_max if self._ctx_max is not None else int(self.ctx)
        if required_ctx > ctx_max:
            raise _RowDeclined(
                f"required ctx {required_ctx} (prompt {len(prompt_ids)} + max_new {max_new}) exceeds ctx_max {ctx_max}",
                required_ctx=required_ctx,
                ctx_max=int(ctx_max),
            )
        summary, result_path = runner.run(
            ctx, self.backend, row_data, task_id, prompt_ids, args
        )
        return str(result_path), summary.get("task_state")


    # -- main loop ----------------------------------------------------------

    def serve(self) -> int:
        """Ask for work until the supervisor closes the connection."""
        n_done = 0
        n_failed = 0
        while True:
            try:
                self._send({"type": "ready"})
                msg = self._recv()
            except (OSError, ValueError):
                print(
                    f"[worker {self.worker_id}] supervisor connection lost; exiting",
                    flush=True,
                )
                break
            if msg is None:
                print(
                    f"[worker {self.worker_id}] supervisor closed the "
                    f"connection; exiting",
                    flush=True,
                )
                break
            if msg.get("type") == "wait":
                time.sleep(1.0)
                continue
            if msg.get("type") == "shutdown":
                print(
                    f"[worker {self.worker_id}] supervisor asked to shut "
                    f"down; exiting",
                    flush=True,
                )
                break
            if msg.get("type") != "task":
                print(
                    f"[worker {self.worker_id}] unexpected message "
                    f"{msg.get('type')!r}; ignoring",
                    flush=True,
                )
                continue
            row = msg["row"]
            t0 = time.perf_counter()
            row_id = row["id"]
            row_task = row["task_id"]
            row_strategy = row["strategy"]
            row_backend = row.get("backend", "")
            print(
                f"[worker {self.worker_id}] claimed row {row_id} "
                f"task={row_task} strategy={row_strategy} "
                f"backend={row_backend}",
                flush=True,
            )
            try:
                result_path, task_state = self.run_task_row(row)
                outcome: dict[str, Any] = {
                    "type": "done",
                    "row_id": row["id"],
                    "result_path": result_path,
                }
                if task_state is not None:
                    outcome["task_state"] = task_state
                n_done += 1
                ok = True
            except _RowDeclined as exc:
                outcome = {
                    "type": "decline",
                    "row_id": row["id"],
                    "reason": exc.reason,
                    "ctx_max": exc.ctx_max,
                    "required_ctx": exc.required_ctx,
                }
                ok = False
                print(f"[worker {self.worker_id}] DECLINED row {row_id}: {exc.reason}", flush=True)
            except Exception as exc:  # noqa: BLE001 - record and continue
                if is_oom_error(exc):
                    # Phase 6g (Q4): mid-task OOM -- re-probe (refresh
                    # the probe + ctx_max from current free, and report
                    # the new ctx_max to the supervisor) and then exit
                    # deliberately. The supervisor sees the broken
                    # connection, requeues the row WITH its last-known
                    # TaskState, and restarts this worker; the next
                    # worker resumes from tokens. Exiting (rather than
                    # reporting failed) is the migration path: a fresh
                    # backend on restart is more robust than
                    # continuing on a backend that just OOM'd. No
                    # outcome is sent for this row -- the supervisor
                    # treats the EOF as a worker death.
                    print(f"[worker {self.worker_id}] OOM mid-row {row['id']}: "
                          f"{exc!r}; re-probing and exiting to migrate", flush=True)
                    self._reprobe_after_oom()
                    print(f"[worker {self.worker_id}] exiting after OOM "
                          f"(supervisor will migrate row {row['id']})", flush=True)
                    break
                outcome = {
                    "type": "failed",
                    "row_id": row["id"],
                    "error": repr(exc),
                }
                n_failed += 1
                ok = False
                print(f"[worker {self.worker_id}] FAILED row {row['id']}: {exc!r}", flush=True)
            try:
                self._send(outcome)
                self._recv()  # ack (None means the supervisor went away)
            except (OSError, ValueError):
                print(
                    f"[worker {self.worker_id}] supervisor connection lost "
                    f"while reporting; exiting",
                    flush=True,
                )
                break
            if ok:
                print(
                    f"[worker {self.worker_id}] done row {row['id']} "
                    f"-> {result_path} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        print(
            f"[worker {self.worker_id}] served done={n_done} failed={n_failed}",
            flush=True,
        )
        return n_done


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generic dispatch worker (one per device; supervisor child)."
    )
    ap.add_argument("--backend", choices=["vulkan", "cuda", "cpu"], required=True,
                    help="backend this worker holds (also its claim preference)")
    ap.add_argument("--worker-id", required=True,
                    help="worker name (e.g. vulkan-1)")
    ap.add_argument("--job-runner", action="append", default=None,
                    metavar="NAME=PATH",
                    help="runner for a job ('name=module:Class' or "
                         "'module:Class' = gated); repeatable; default: all "
                         "five jobs")
    ap.add_argument("--ctx", type=int, default=2816,
                    help="decode-graph ctx the arena binds once (default 2816, "
                         "covers the pilot max 2789)")
    ap.add_argument("--u-batch", type=int, default=512,
                    help="chunked-prefill u_batch (default 512)")
    ap.add_argument("--max-buffer-mib", type=int, default=4095,
                    help="ggml Vulkan single-buffer cap in MiB (default 4095)")
    ap.add_argument("--supervisor-host", default="127.0.0.1",
                    help="supervisor host (default 127.0.0.1)")
    ap.add_argument("--supervisor-port", type=int, default=8765,
                    help="supervisor port (default 8765)")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    try:
        specs = parse_runner_specs(args.job_runner or list(DEFAULT_RUNNERS))
    except ValueError as exc:
        print(f"[worker] {exc}", file=sys.stderr)
        return 2
    try:
        runners = {name: load_runner(dotted) for name, dotted in specs.items()}
    except (ImportError, AttributeError, TypeError) as exc:
        print(f"[worker] cannot load runner: {exc}", file=sys.stderr)
        return 2
    worker = Worker(
        backend_name=args.backend,
        worker_id=args.worker_id,
        runners=runners,
        ctx=args.ctx,
        u_batch=args.u_batch,
        max_buffer_mib=args.max_buffer_mib,
        supervisor_host=args.supervisor_host,
        supervisor_port=args.supervisor_port,
    )
    try:
        worker.start()
        worker.serve()
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())