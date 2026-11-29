"""In-memory supervisor (Step 6 Phase 6d, design section 8.6).

One supervisor process holds ONE global queue and supervises one worker
subprocess per device. Workers are children: they talk to the supervisor
over a localhost TCP socket (JSON lines, one message per line) and NEVER
open the SQLite queue file or any shared queue state (guard rule 10).
The supervisor never touches a GPU or a model; it only holds the queue,
pairs tasks to workers, and restarts dead workers.

Phase 6d removed pools: there is one global queue, not one queue per
pool. A row carries a hard "backend" field (from the generator's
Cartesian product); a worker may run a row only when the row's backend
matches its own backend or is in its accepted-backends list (given at
spawn via --accept; default: its own backend only). Cross-backend
backup is per-worker acceptance now, not pool membership: e.g. the CPU
worker accepts [cpu, cuda] so CPU can back up CUDA.

Protocol (each message is one JSON object, one line):
  worker -> supervisor:
    {"type": "hello", "worker_id", "backend", "ctx_max",
     "effective_bytes_per_token"}
        register; reply {"type": "welcome"}.
    {"type": "ready"}
        ask for work; reply {"type": "task", "row": {...}} (the row is
        marked running for this worker), {"type": "wait"} (nothing fits
        right now; ask again in a second), or {"type": "shutdown"}.
    {"type": "done", "row_id", "result_path"} /
    {"type": "failed", "row_id", "error"}
        report the outcome; reply {"type": "ack"}.
    {"type": "decline", "row_id", "reason", "ctx_max", "required_ctx"}
        claim-time decline (the row does not fit this worker's ctx_max):
        the row is requeued, the decline is recorded in declined_by,
        no failure is marked and no attempt is burned; reply {"type": "ack"}.
    {"type": "ctx_max", "ctx_max"}
        the worker re-probed after an OOM and reports its new ctx_max;
        reply {"type": "ack"}.
  client -> supervisor (one-shot connections, e.g. jobs/supervisor_client.py):
    {"type": "enqueue", "rows": [...]} -> {"type": "enqueued", "ids": [...]}
    {"type": "status"} -> {"type": "status", "workers": [...],
                           "queue": n, "running": [...],
                           "completed": n, "failed": n}
    {"type": "shutdown"} -> {"type": "bye"} (the supervisor exits).

Row dict (in-memory only): id, suite, task_id, strategy, exit,
backend, run, status (queued/running/done/failed), worker,
attempts, result_path, error, declined_by (list of {worker_id, reason,
ctx_max, required_ctx, time}), first_declined_at, fallback (None or
the applied stage), fallback_note (placement-fallback history, copied
into the task summary).

Placement is dispatch-time: the supervisor knows every worker's ctx_max
(hello + ctx_max updates, with the measured effective bytes/token from
Phase 6d) and pairs tasks to workers by required ctx (prompt length +
max_new when the run carries a prompt length, else max_new as a lower
bound). A row that cannot fit a worker is declined for that worker and
stays queued; the decline records worker id + reason + ctx_max at the
time. Claim-time decline is only a fallback for a worker that finds a
row un-runnable after loading it.

Fallbacks: a row declined by every connected worker that accepts its
backend, with the first decline older than FALLBACK_GRACE_S (a late
worker may still arrive and take it), is placed via fallbacks in order:
chunked prefill (set the run's u_batch), then reduce max_new (halve,
down to FALLBACK_MIN_MAX_NEW). Each fallback clears declined_by and
requeues the row; the note is recorded on the row and copied into the
task summary. When max_new cannot be reduced further, the row is marked
failed with the reason -- the declines themselves never fail a row.

Failure handling: a worker death is known the moment its socket closes
(EOF) -- its in-flight row is requeued to the FRONT of the global queue
immediately (attempts + 1) and the worker is restarted (same spec, 2 s
delay, max 3 restarts per supervisor run -- a poison-loop guard). The
1-hour stale-claim timeout is retired entirely. A supervisor crash loses
the queue (pure memory, design Q3): re-enqueue from the generator
(deterministic, cheap); in-flight tasks restart from scratch.
"""


from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_RESTARTS = 3  # per worker per supervisor run (poison-loop guard)
RESTART_DELAY_S = 2.0
ACCEPT_TIMEOUT_S = 0.5
SHUTDOWN_WAIT_S = 10.0
FALLBACK_GRACE_S = 60.0  # wait after the first decline before fallbacks, so a late worker can still take the row
FALLBACK_MIN_MAX_NEW = 256  # reducing max_new below this is meaningless; the row fails instead


class Supervisor:
    """Holds the in-memory queues and supervises one worker per device."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        worker_specs: list[dict[str, str]],
        runner_specs: list[tuple[str, str]],
        ctx: int = 2816,
        u_batch: int = 512,
        max_buffer_mib: int = 4095,
        backend_dir: Path,
        research_dir: Path,
        drain: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self._worker_specs = list(worker_specs)
        self.runner_specs = list(runner_specs)
        self.ctx = ctx
        self.u_batch = u_batch
        self.max_buffer_mib = max_buffer_mib
        self.backend_dir = Path(backend_dir)
        self.research_dir = Path(research_dir)
        self.drain = drain
        self._lock = threading.Lock()
        self._queue: deque[dict[str, Any]] = deque()
        self._workers: dict[str, dict[str, Any]] = {}
        self._rows: dict[int, dict[str, Any]] = {}
        self._next_id = 1
        self._completed = 0
        self._failed = 0
        self._stop = threading.Event()
        self._did_shutdown = False
        self._listener: socket.socket | None = None

    # -- serving ------------------------------------------------------------

    def serve(self) -> int:
        """Listen, spawn the workers, and supervise until stopped."""
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind((self.host, self.port))
        self._listener.listen(16)
        self._listener.settimeout(ACCEPT_TIMEOUT_S)
        print(
            f"[supervisor] listening on {self.host}:{self.port} "
            f"(workers: {', '.join(s['worker_id'] for s in self._worker_specs)}; "
            f"drain={self.drain})",
            flush=True,
        )
        for spec in self._worker_specs:
            self._spawn_worker(spec)
        accept_t = threading.Thread(target=self._accept_loop, daemon=True)
        accept_t.start()
        try:
            while not self._stop.is_set():
                if self.drain and self._drain_ready():
                    print(
                        f"[supervisor] drain: {self._completed} completed, "
                        f"{self._failed} failed, queues empty, no worker busy "
                        f"-- exiting",
                        flush=True,
                    )
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("[supervisor] Ctrl-C; shutting down", flush=True)
        finally:
            self.shutdown()
        return 0

    def _accept_loop(self) -> None:
        assert self._listener is not None
        while not self._stop.is_set():
            try:
                conn, _addr = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break  # listener closed -> shutdown
            t = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
            t.start()

    def shutdown(self) -> None:
        """Stop accepting, close worker connections, terminate stragglers."""
        if self._did_shutdown:
            return
        self._did_shutdown = True
        self._stop.set()
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        with self._lock:
            conns = [
                info["conn"]
                for info in self._workers.values()
                if info.get("conn") is not None
            ]
            procs = [
                (wid, info["proc"])
                for wid, info in self._workers.items()
                if info.get("proc") is not None
            ]
        for conn in conns:
            try:
                conn.close()  # workers see EOF and exit
            except OSError:
                pass
        deadline = time.time() + SHUTDOWN_WAIT_S
        for wid, proc in procs:
            try:
                proc.wait(timeout=max(0.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                print(
                    f"[supervisor] worker {wid} (pid={proc.pid}) did not "
                    f"exit; terminating",
                    flush=True,
                )
                proc.terminate()
        for wid, proc in procs:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                print(
                    f"[supervisor] worker {wid} (pid={proc.pid}) did not "
                    f"terminate; killing",
                    flush=True,
                )
                proc.kill()
                proc.wait(timeout=5.0)
        print("[supervisor] shutdown complete", flush=True)

    # -- workers (spawn / register / death) ---------------------------------

    def _spawn_worker(self, spec: dict[str, str]) -> None:
        if self._stop.is_set():
            return
        worker_id = spec["worker_id"]
        cmd = [
            sys.executable, "-m", "dispatch.worker",
            "--worker-id", worker_id,
            "--backend", spec["backend"],
            "--supervisor-host", self.host,
            "--supervisor-port", str(self.port),
            "--ctx", str(self.ctx),
            "--u-batch", str(self.u_batch),
            "--max-buffer-mib", str(self.max_buffer_mib),
        ]
        for name, dotted in self.runner_specs:
            cmd += ["--job-runner", f"{name}={dotted}"]
        env = dict(os.environ)
        pythonpath = [str(self.research_dir), str(self.backend_dir)]
        if env.get("PYTHONPATH"):
            pythonpath.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
        proc = subprocess.Popen(cmd, cwd=str(self.backend_dir), env=env)
        with self._lock:
            info = self._workers.setdefault(worker_id, {"spec": spec})
            info["proc"] = proc
            info["pid"] = proc.pid
        backend = spec["backend"]
        print(
            f"[supervisor] spawned worker {worker_id} "
            f"(backend={backend} pid={proc.pid})",
            flush=True,
        )

    def _register_worker(
        self, msg: dict[str, Any], conn: socket.socket
    ) -> str | None:
        """Register a hello. Returns the worker_id, or None for a duplicate
        hello (a second process claiming an already-connected worker_id --
        the venv python spawns a system-python shadow of every worker, so
        duplicates are expected; the duplicate connection is closed and the
        registered worker keeps serving)."""
        worker_id = str(msg["worker_id"])
        with self._lock:
            old = self._workers.get(worker_id)
            if old is not None and old.get("connected") and old.get("conn") is not None:
                print(
                    f"[supervisor] duplicate hello for {worker_id}; "
                    "closing duplicate connection",
                    flush=True,
                )
                return None
            backend = str(msg.get("backend", ""))
            info = self._workers.setdefault(
                worker_id,
                {"spec": {
                    "worker_id": worker_id,
                    "backend": backend,
                    "accepted_backends": [backend],
                }},
            )
            info["worker_id"] = worker_id
            info["conn"] = conn
            info["backend"] = backend
            # Accepted backends come from the spawn spec (run.py --accept);
            # a hand-started worker accepts its own backend only.
            spec = info.get("spec") or {}
            accepted = spec.get("accepted_backends") or [backend]
            info["accepted_backends"] = list(accepted)
            info["ctx_max"] = int(msg.get("ctx_max", 0))
            rate = msg.get("effective_bytes_per_token")
            info["effective_bytes_per_token"] = int(rate) if rate is not None else None
            info["connected"] = True
            info["busy"] = False
            info["current_row_id"] = None
        be = info["backend"]
        acc = info["accepted_backends"]
        cx = info["ctx_max"]
        eff = info["effective_bytes_per_token"]
        print(
            f"[supervisor] worker {worker_id} connected "
            f"(backend={be} accepts={acc} "
            f"ctx_max={cx} effective_bytes_per_token={eff})",
            flush=True,
        )
        return worker_id


    def _worker_died(self, worker_id: str) -> None:
        """EOF on a worker's connection: requeue its row, restart it."""
        with self._lock:
            info = self._workers.get(worker_id)
            if info is None:
                return
            info["conn"] = None
            info["connected"] = False
            row_id = info.get("current_row_id")
            if row_id is not None:
                row = self._rows.get(row_id)
                if row is not None and row["status"] == "running":
                    row["attempts"] += 1
                    self._requeue_front(row)
                    task_id = row["task_id"]
                    attempts = row["attempts"]
                    print(
                        f"[supervisor] worker {worker_id} died mid-row "
                        f"{row_id} ({task_id}); requeued to front "
                        f"(attempts={attempts})",
                        flush=True,
                    )
                info["current_row_id"] = None
            info["busy"] = False
            restarts = int(info.get("restarts", 0))
            if restarts < MAX_RESTARTS and not self._stop.is_set():
                info["restarts"] = restarts + 1
                print(
                    f"[supervisor] restarting {worker_id} "
                    f"(restart {restarts + 1}/{MAX_RESTARTS}) "
                    f"in {RESTART_DELAY_S}s",
                    flush=True,
                )
                timer = threading.Timer(
                    RESTART_DELAY_S, self._spawn_worker, args=[info["spec"]]
                )
                timer.daemon = True
                timer.start()
            else:
                print(
                    f"[supervisor] worker {worker_id} will NOT be restarted "
                    f"(restarts={restarts}, max={MAX_RESTARTS}); its rows "
                    f"stay queued",
                    flush=True,
                )

    # -- connections --------------------------------------------------------

    @staticmethod
    def _read_msg(f: Any) -> dict[str, Any] | None:
        line = f.readline()
        if not line:
            return None
        return json.loads(line.decode("utf-8"))

    @staticmethod
    def _send_msg(f: Any, msg: dict[str, Any]) -> None:
        f.write((json.dumps(msg) + "\n").encode("utf-8"))
        f.flush()

    def _handle_conn(self, conn: socket.socket) -> None:
        worker_id: str | None = None
        try:
            f = conn.makefile("rwb")
            first = self._read_msg(f)
            if first is None:
                return
            if first.get("type") == "hello":
                if "worker_id" not in first:
                    self._send_msg(f, {"type": "error", "error": "hello without worker_id"})
                    return
                worker_id = self._register_worker(first, conn)
                if worker_id is None:
                    # Duplicate hello (see _register_worker): close this
                    # connection; worker_id stays None so the finally block
                    # does NOT report the registered worker as dead.
                    self._send_msg(f, {"type": "error", "error": "duplicate worker_id"})
                    return
                self._send_msg(f, {"type": "welcome"})
                while not self._stop.is_set():
                    msg = self._read_msg(f)
                    if msg is None:
                        break  # EOF -> worker died
                    try:
                        reply = self._handle_worker_message(worker_id, msg)
                    except Exception as exc:  # noqa: BLE001 - a handler bug must not kill the worker
                        traceback.print_exc()
                        print(
                            f"[supervisor] worker message handler failed: {exc!r}",
                            flush=True,
                        )
                        reply = {"type": "error", "error": repr(exc)}
                    if reply is not None:
                        self._send_msg(f, reply)
            else:
                # One-shot client connection (enqueue / status / shutdown).
                reply = self._handle_client_message(first)
                self._send_msg(f, reply)
                if first.get("type") == "shutdown":
                    self._stop.set()
        except (OSError, ValueError) as exc:
            print(f"[supervisor] connection error: {exc!r}", flush=True)
        finally:
            if worker_id is not None:
                self._worker_died(worker_id)
            try:
                conn.close()
            except OSError:
                pass

    def _handle_worker_message(
        self, worker_id: str, msg: dict[str, Any]
    ) -> dict[str, Any] | None:
        mtype = msg.get("type")
        with self._lock:
            info = self._workers.get(worker_id)
            if info is None:
                return {"type": "shutdown"}  # unknown worker; exit
            if mtype == "ready":
                if self._stop.is_set():
                    return {"type": "shutdown"}
                row = self._pick_row(info)
                if row is None:
                    self._apply_fallbacks_locked()
                    return {"type": "wait"}
                row["status"] = "running"
                row["worker"] = worker_id
                info["busy"] = True
                info["current_row_id"] = row["id"]
                row_id = row["id"]
                row_task = row["task_id"]
                row_strategy = row["strategy"]
                row_backend = row["backend"]
                row_attempts = row["attempts"]
                print(
                    f"[supervisor] row {row_id} ({row_task}, "
                    f"strategy={row_strategy}, "
                    f"backend={row_backend}) -> {worker_id} "
                    f"(attempts={row_attempts})",
                    flush=True,
                )
                return {"type": "task", "row": row}
            if mtype == "done":
                row = self._rows.get(int(msg["row_id"]))
                if row is not None and row["status"] == "running":
                    row["status"] = "done"
                    row["result_path"] = msg.get("result_path")
                    # Phase 6e: the worker reports the task's final
                    # TaskState back with the result. It is stored
                    # opaquely (a JSON dict); the supervisor never
                    # reads its fields (guard rule 7).
                    if msg.get("task_state") is not None:
                        row["task_state"] = msg["task_state"]
                    self._completed += 1
                    print(
                        f"[supervisor] row {row['id']} ({row['task_id']}) done "
                        f"-> {row['result_path']} (completed={self._completed})",
                        flush=True,
                    )
                info["busy"] = False
                info["current_row_id"] = None
                return {"type": "ack"}
            if mtype == "progress":
                row = self._rows.get(int(msg["row_id"]))
                if row is not None and row["status"] == "running":
                    # Phase 6g: the worker reports the task's current
                    # TaskState mid-run. Stored opaquely (a JSON dict);
                    # the supervisor never reads its fields (guard
                    # rule 7). If this worker dies, the row is requeued
                    # WITH this last-known state, so the next worker
                    # resumes from tokens instead of from scratch.
                    if msg.get("task_state") is not None:
                        row["task_state"] = msg["task_state"]
                return {"type": "ack"}
            if mtype == "failed":
                row = self._rows.get(int(msg["row_id"]))
                if row is not None and row["status"] == "running":
                    row["status"] = "failed"
                    row["error"] = str(msg.get("error", ""))
                    self._failed += 1
                    print(
                        f"[supervisor] row {row['id']} ({row['task_id']}) FAILED: "
                        f"{row['error'][:200]} (failed={self._failed})",
                        flush=True,
                    )
                info["busy"] = False
                info["current_row_id"] = None
                return {"type": "ack"}
            if mtype == "decline":
                row = self._rows.get(int(msg["row_id"]))
                if row is not None and row["status"] == "running" and row.get("worker") == worker_id:
                    self._record_decline(row, worker_id, str(msg.get("reason", "does not fit")),
                                         int(msg.get("ctx_max", info.get("ctx_max", 0))),
                                         int(msg.get("required_ctx", 0)))
                    row_id = row["id"]
                    row_task = row["task_id"]
                    row_attempts = row["attempts"]
                    row["status"] = "queued"
                    row["worker"] = None
                    self._requeue_front(row)
                    print(
                        f"[supervisor] row {row_id} ({row_task}) declined by {worker_id}; "
                        f"requeued (attempts={row_attempts})",
                        flush=True,
                    )
                    self._apply_fallbacks_locked()
                info["busy"] = False
                info["current_row_id"] = None
                return {"type": "ack"}
            if mtype == "ctx_max":
                new_ctx_max = int(msg.get("ctx_max", 0))
                info["ctx_max"] = new_ctx_max
                print(f"[supervisor] worker {worker_id} re-probed: ctx_max={new_ctx_max}", flush=True)
                return {"type": "ack"}
            print(f"[supervisor] unknown message from {worker_id}: {mtype!r}", flush=True)
            return {"type": "ack"}

    def _handle_client_message(self, msg: dict[str, Any]) -> dict[str, Any]:
        mtype = msg.get("type")
        if mtype == "enqueue":
            rows = msg.get("rows") or []
            with self._lock:
                ids = self._enqueue_locked(rows)
            print(f"[supervisor] enqueued {len(ids)} row(s): {ids}", flush=True)
            return {"type": "enqueued", "ids": ids}
        if mtype == "status":
            with self._lock:
                return {"type": "status", **self._status_locked()}
        if mtype == "shutdown":
            return {"type": "bye"}
        return {"type": "error", "error": f"unknown message type {mtype!r}"}

    # -- queues / placement -------------------------------------------------

    def _enqueue_locked(self, rows: list[dict[str, Any]]) -> list[int]:
        """Assign ids and append rows to the global queue. Caller holds the lock."""
        ids: list[int] = []
        accepted_by_any: set[str] = set()
        for spec in self._worker_specs:
            accepted_by_any.update(spec.get("accepted_backends") or [spec["backend"]])
        for info in self._workers.values():
            accepted_by_any.update(info.get("accepted_backends") or [])
        for r in rows:
            backend = str(r.get("backend") or r.get("backend_hint") or "")
            row = {
                "id": self._next_id,
                "suite": str(r.get("suite", "")),
                "task_id": str(r.get("task_id", "")),
                "strategy": str(r.get("strategy", "")),
                "exit": str(r.get("exit", "recover")),
                "backend": backend,
                "run": dict(r.get("run") or {}),
                # Phase 6e: the generator attaches a fresh TaskState to
                # the row; carry the opaque JSON dict through (the
                # supervisor never reads its fields -- guard rule 7).
                # Without this the state is dropped at enqueue and the
                # supervisor holds nothing until the worker reports back.
                "task_state": r.get("task_state"),
                "status": "queued",
                "worker": None,
                "attempts": 0,
                "result_path": None,
                "error": None,
                "declined_by": [],
                "first_declined_at": None,
                "fallback": None,
                "fallback_note": None,
            }
            self._next_id += 1
            self._rows[row["id"]] = row
            self._queue.append(row)
            ids.append(row["id"])
            if not backend:
                row_id = row["id"]
                row_task = row["task_id"]
                print(
                    f"[supervisor] WARNING: row {row_id} ({row_task}) has no backend field; "
                    "it will stay queued until a worker is offered it by hand",
                    flush=True,
                )
            elif backend not in accepted_by_any:
                # Phase 6d: a row whose backend no worker accepts would sit
                # queued forever; say so loudly at enqueue time instead of
                # silently.
                row_id = row["id"]
                row_task = row["task_id"]
                print(
                    f"[supervisor] WARNING: row {row_id} ({row_task}) has backend {backend!r}, "
                    f"which no worker accepts; it will stay queued until a worker accepting {backend} connects",
                    flush=True,
                )
        return ids


    def _pick_row(self, w: dict[str, Any]) -> dict[str, Any] | None:
        """Oldest fitting row in the global queue: exact backend match
        first, then accepted-backend backup. Caller holds the lock."""
        wid = w["worker_id"]
        ctx_max = int(w.get("ctx_max", 0))
        backend = w["backend"]
        accepted = list(w.get("accepted_backends") or [backend])
        for row in list(self._queue):
            if row["backend"] != backend:
                continue
            if self._declined_by(row, wid, ctx_max):
                continue
            if self._fits(row, w):
                self._queue.remove(row)
                return row
        for row in list(self._queue):
            if row["backend"] == backend:
                continue
            if row["backend"] not in accepted:
                continue
            if self._declined_by(row, wid, ctx_max):
                continue
            if self._fits(row, w):
                self._queue.remove(row)
                return row
        return None

    def _fits(self, row: dict[str, Any], w: dict[str, Any]) -> bool:
        """Dispatch-time ctx check (Phase 6d): required ctx is prompt_len
        + max_new when the run carries a prompt length, else max_new as
        a lower bound. A row that cannot fit is declined for this worker
        (recorded in declined_by with reason + ctx_max) and stays queued."""
        run = row["run"]
        max_new = run.get("max_new") or 2048
        prompt_len = run.get("prompt_len")
        if prompt_len is not None:
            required = int(prompt_len) + int(max_new)
        else:
            required = int(max_new)
        ctx_max = int(w.get("ctx_max", 0))
        if required > ctx_max:
            reason = f"required ctx {required} > ctx_max {ctx_max}"
            self._record_decline(row, w["worker_id"], reason, ctx_max, required)
            row_id = row["id"]
            row_task = row["task_id"]
            wid = w["worker_id"]
            print(f"[supervisor] row {row_id} ({row_task}) does not fit {wid} ({reason}); declined", flush=True)
            return False
        return True

    def _record_decline(self, row: dict[str, Any], worker_id: str, reason: str,
                        ctx_max: int, required_ctx: int) -> None:
        """Append (or refresh) a decline entry. Caller holds the lock."""
        now = time.time()
        for entry in row["declined_by"]:
            if entry["worker_id"] == worker_id:
                entry["reason"] = reason
                entry["ctx_max"] = int(ctx_max)
                entry["required_ctx"] = int(required_ctx)
                entry["time"] = now
                break
        else:
            row["declined_by"].append({
                "worker_id": worker_id,
                "reason": reason,
                "ctx_max": int(ctx_max),
                "required_ctx": int(required_ctx),
                "time": now,
            })
        if row.get("first_declined_at") is None:
            row["first_declined_at"] = now

    def _declined_by(self, row: dict[str, Any], worker_id: str, ctx_max: int) -> bool:
        """True when the worker's decline still stands: it declined the
        row at a ctx_max at least as large as its current one. A worker
        whose ctx_max GREW since the decline (re-probe, restart) is
        offered the row again."""
        for entry in row["declined_by"]:
            if entry["worker_id"] == worker_id and int(entry["ctx_max"]) >= int(ctx_max):
                return True
        return False

    def _accepting_workers(self, backend: str) -> list[dict[str, Any]]:
        """Connected workers that accept this backend. Caller holds the lock."""
        out = []
        for info in self._workers.values():
            if not info.get("connected"):
                continue
            accepted = info.get("accepted_backends") or [info.get("backend")]
            if backend in accepted:
                out.append(info)
        return out

    def _apply_fallbacks_locked(self) -> None:
        """Placement fallbacks for rows no connected accepting worker can
        fit. Caller holds the lock. A row becomes eligible when every
        connected worker accepting its backend has a standing decline
        AND the first decline is older than FALLBACK_GRACE_S (a late
        worker may still arrive and take it). Fallback order: chunked
        prefill, then reduce max_new; exhausted rows fail with the
        reason (the declines themselves never fail a row)."""
        now = time.time()
        for row in list(self._queue):
            if row["status"] != "queued":
                continue
            accepting = self._accepting_workers(row["backend"])
            if not accepting:
                continue
            if any(not self._declined_by(row, info["worker_id"], int(info.get("ctx_max", 0))) for info in accepting):
                continue
            first = row.get("first_declined_at")
            if first is None or now - float(first) < FALLBACK_GRACE_S:
                continue
            self._apply_fallback_locked(row)

    def _apply_fallback_locked(self, row: dict[str, Any]) -> None:
        """One fallback stage for an unplaceable row. Caller holds the lock."""
        stage = row.get("fallback")
        run = row["run"]
        declines = "; ".join(
            f"{d['worker_id']} (required ctx {d['required_ctx']} > ctx_max {d['ctx_max']})"
            for d in row["declined_by"]
        )
        row_id = row["id"]
        row_task = row["task_id"]
        if stage is None:
            run["u_batch"] = int(self.u_batch)
            row["fallback"] = "chunked-prefill"
            note = f"placement fallback: chunked prefill (u_batch={self.u_batch}) after decline by {declines}"
            self._note_fallback(row, note)
            print(f"[supervisor] row {row_id} ({row_task}): {note}; requeued", flush=True)
        else:
            old_max_new = int(run.get("max_new") or 2048)
            if old_max_new <= FALLBACK_MIN_MAX_NEW:
                self._fail_unplaceable(row, declines)
                return
            new_max_new = max(old_max_new // 2, FALLBACK_MIN_MAX_NEW)
            run["max_new"] = new_max_new
            row["fallback"] = "reduced-max-new"
            note = f"placement fallback: max_new {old_max_new}->{new_max_new} after decline by {declines}"
            self._note_fallback(row, note)
            print(f"[supervisor] row {row_id} ({row_task}): {note}; requeued", flush=True)
        row["declined_by"] = []
        row["first_declined_at"] = None
        self._queue.remove(row)
        self._queue.appendleft(row)

    def _note_fallback(self, row: dict[str, Any], note: str) -> None:
        """Accumulate the fallback note; the worker copies it into the summary."""
        prev = row.get("fallback_note")
        row["fallback_note"] = (prev + "; " + note) if prev else note

    def _fail_unplaceable(self, row: dict[str, Any], declines: str) -> None:
        """No worker can fit the row even after fallbacks: mark failed."""
        if row in self._queue:
            self._queue.remove(row)
        row["status"] = "failed"
        row["error"] = f"no worker can fit this row after placement fallbacks ({row.get('fallback_note')}); declines: {declines}"
        self._failed += 1
        row_id = row["id"]
        row_task = row["task_id"]
        err = row["error"]
        print(f"[supervisor] row {row_id} ({row_task}) FAILED: {err[:200]} (failed={self._failed})", flush=True)


    def _requeue_front(self, row: dict[str, Any]) -> None:
        """Return a row to the FRONT of the global queue. Caller holds the lock."""
        row["status"] = "queued"
        row["worker"] = None
        self._queue.appendleft(row)

    def _status_locked(self) -> dict[str, Any]:
        """Snapshot for the status message. Caller holds the lock."""
        return {
            "workers": [
                {
                    "worker_id": wid,
                    "backend": info.get("backend"),
                    "accepted_backends": list(info.get("accepted_backends") or []),
                    "ctx_max": info.get("ctx_max"),
                    "effective_bytes_per_token": info.get("effective_bytes_per_token"),
                    "connected": bool(info.get("connected")),
                    "busy": bool(info.get("busy")),
                    "current_row_id": info.get("current_row_id"),
                    "pid": info.get("pid"),
                }
                for wid, info in sorted(self._workers.items())
            ],
            "queue": len(self._queue),
            "running": [
                r["id"] for r in self._rows.values() if r["status"] == "running"
            ],
            "completed": self._completed,
            "failed": self._failed,
            # Phase 6e: the TaskStates the supervisor currently holds
            # (opaque JSON dicts, keyed by row id). Empty after a
            # supervisor restart -- the queue and its states live only
            # in this process's memory (Q3).
            "task_states": {
                r["id"]: r["task_state"]
                for r in self._rows.values()
                if r.get("task_state") is not None
            },
        }


    def _drain_ready(self) -> bool:
        """--drain: at least one row finished, queues empty, no worker busy."""
        with self._lock:
            if self._completed + self._failed == 0:
                return False
            if len(self._queue) > 0:
                return False
            return not any(info.get("busy") for info in self._workers.values())