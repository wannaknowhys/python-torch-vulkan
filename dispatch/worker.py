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

    python -m dispatch.worker --worker-id vulkan-1 --backend vulkan --pool pool-590
    python -m dispatch.worker --worker-id cuda-1 --backend cuda --pool pool-cuda-cpu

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


class Worker:
    """One backend, one arena, driven by the supervisor over IPC."""

    def __init__(
        self,
        *,
        backend_name: str,
        worker_id: str,
        pool: str = "default",
        runners: dict[str, JobRunner],
        ctx: int = 2816,
        u_batch: int = 512,
        max_buffer_mib: int = 4095,
        supervisor_host: str = "127.0.0.1",
        supervisor_port: int = 8765,
    ) -> None:
        self.backend_name = backend_name
        self.worker_id = worker_id
        self.pool = pool
        self._runners = dict(runners)
        self.ctx = ctx
        self.u_batch = u_batch
        self.max_buffer_mib = max_buffer_mib
        self.supervisor_host = supervisor_host
        self.supervisor_port = supervisor_port
        self.backend: Any = None
        self._ctx_max: int | None = None
        self._probe_ctx_max: int | None = None
        self._ctxs: dict[str, Any] = {}
        self._sock: socket.socket | None = None
        self._f: Any = None

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Load the backend (arena) + prepare the default runner, then connect."""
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
        self._ctx_max = self._formula_ctx_max()
        self._probe_ctx_max = self._startup_probe()
        self._bind_with_degrade()
        print(
            "[worker %s] backend=%s prepared ctx=%d (prepared_ctx=%s) ctx_max=%d" % (self.worker_id, self.backend_name, self.ctx, self.backend.prepared_ctx, self._ctx_max),
            flush=True,
        )
        self._connect()

    # -- Phase 6c: formula ctx_max + startup probe + bind degrade ------
    def _formula_ctx_max(self):
        # ctx_max from the design formula (backends.base.compute_ctx_max).
        # Backends that cannot report device memory (cpu) fall back to the
        # configured ctx; the fallback is printed, not silent.
        from backends.base import compute_ctx_max, ctx_max_reserve_bytes  # noqa: E402
        try:
            free_mib, _total_mib = self.backend.free_mib()
            free_bytes = int(free_mib * 1048576)
            weights_bytes = int(self.backend.weights_bytes)
            kv_bytes = int(self.backend.kv_bytes_per_token)
        except NotImplementedError as exc:
            print("[worker %s] ctx_max: backend cannot report memory (%s); using configured ctx=%d" % (self.worker_id, exc, self.ctx), flush=True)
            return int(self.ctx)
        reserve = ctx_max_reserve_bytes(free_bytes)
        ctx_max = compute_ctx_max(free_bytes, weights_bytes, kv_bytes)
        print("[worker %s] ctx_max formula: free_bytes=%d weights_bytes=%d reserve_bytes=%d kv_bytes_per_token=%d ctx_max=%d" % (self.worker_id, free_bytes, weights_bytes, reserve, kv_bytes, ctx_max), flush=True)
        if ctx_max <= 0:
            raise RuntimeError("formula ctx_max=%d <= 0 (free=%d weights=%d reserve=%d kv=%d); refusing to start" % (ctx_max, free_bytes, weights_bytes, reserve, kv_bytes))
        return int(ctx_max)

    def _startup_probe(self):
        # Cross-check: the same formula with the probe max-single-alloc
        # in place of free bytes. Prints both numbers + relative diff.
        # No threshold, never refuses startup; probe errors print and pass.
        from backends.base import compute_ctx_max  # noqa: E402
        try:
            probe_bytes = int(self.backend.probe_max_single_alloc_bytes())
        except NotImplementedError as exc:
            print("[worker %s] probe: not supported (%s)" % (self.worker_id, exc), flush=True)
            return None
        except Exception as exc:
            print("[worker %s] probe: failed (%s: %s); continuing with formula ctx_max" % (self.worker_id, type(exc).__name__, exc), flush=True)
            return None
        try:
            weights_bytes = int(self.backend.weights_bytes)
            kv_bytes = int(self.backend.kv_bytes_per_token)
        except NotImplementedError as exc:
            print("[worker %s] probe: cannot read weights/kv (%s)" % (self.worker_id, exc), flush=True)
            return None
        probe_ctx = compute_ctx_max(probe_bytes, weights_bytes, kv_bytes)
        rel = (probe_ctx - self._ctx_max) / float(self._ctx_max) if self._ctx_max else 0.0
        print("[worker %s] ctx_max probe: probe_bytes=%d probe_ctx_max=%d formula_ctx_max=%d rel_diff=%.4f" % (self.worker_id, probe_bytes, probe_ctx, self._ctx_max, rel), flush=True)
        return int(probe_ctx)

    def _bind_with_degrade(self):
        # Bind the arena at the configured ctx; if that does not fit,
        # retry once at the formula ctx_max, then fail loudly.
        try:
            self.backend.prepare(self.ctx)
            return
        except Exception as exc:
            print("[worker %s] prepare(ctx=%d) failed (%s: %s)" % (self.worker_id, self.ctx, type(exc).__name__, exc), flush=True)
        if self._ctx_max is not None and 0 < self._ctx_max < self.ctx:
            print("[worker %s] degrading: retrying prepare() at formula ctx_max=%d" % (self.worker_id, self._ctx_max), flush=True)
            self.backend.prepare(self._ctx_max)
            self.ctx = int(self._ctx_max)
            print("[worker %s] degraded bind OK at ctx=%d" % (self.worker_id, self.ctx), flush=True)
            return
        raise RuntimeError("prepare(ctx=%d) failed and no smaller formula ctx_max to degrade to (ctx_max=%s)" % (self.ctx, self._ctx_max))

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
            "pool": self.pool,
            "ctx_max": int(self._ctx_max) if self._ctx_max is not None else int(self.ctx),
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

    def run_task_row(self, row: dict[str, Any]) -> str:
        """Run one supervisor-assigned row; returns the result path."""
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
        # The worker always runs on its own backend. The run's "backend"
        # is only a queue hint (backend_hint / claim preference), not an
        # instruction: a row stolen by another backend's worker must run
        # on THAT worker's backend, or the gate conventions and output
        # writer would mismatch the backend the worker actually holds.
        args.device = self.backend_name
        args.task = task_id
        # Worker rule: chunked prefill only (no saved-prefill reuse).
        args.no_prefill = False
        args.u_batch = int(run.get("u_batch", self.u_batch))
        row_data, prompt_ids = runner.load_row(ctx, args, task_id)
        _summary, result_path = runner.run(
            ctx, self.backend, row_data, task_id, prompt_ids, args
        )
        return str(result_path)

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
            print(
                f"[worker {self.worker_id}] claimed row {row['id']} "
                f"task={row['task_id']} strategy={row['strategy']} "
                f"backend_hint={row['backend_hint']}",
                flush=True,
            )
            try:
                result_path = self.run_task_row(row)
                outcome: dict[str, Any] = {
                    "type": "done",
                    "row_id": row["id"],
                    "result_path": result_path,
                }
                n_done += 1
                ok = True
            except Exception as exc:  # noqa: BLE001 - record and continue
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
    ap.add_argument("--pool", default="default",
                    help="pool this worker belongs to (default: default)")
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
        pool=args.pool,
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
