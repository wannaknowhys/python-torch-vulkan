"""In-memory supervisor (Step 6 Phase 3, design section 8.6).

One supervisor process holds the queues (one per pool) and supervises one
worker subprocess per device. Workers are children: they talk to the
supervisor over a localhost TCP socket (JSON lines, one message per line)
and NEVER open the SQLite queue file or any shared queue state (guard
rule 10). The supervisor never touches a GPU or a model; it only holds
queues, pairs tasks to workers, and restarts dead workers.

Protocol (each message is one JSON object, one line):
  worker -> supervisor:
    {"type": "hello", "worker_id", "backend", "pool", "ctx_max"}
        register; reply {"type": "welcome"}.
    {"type": "ready"}
        ask for work; reply {"type": "task", "row": {...}} (the row is
        marked running for this worker), {"type": "wait"} (nothing fits
        right now; ask again in a second), or {"type": "shutdown"}.
    {"type": "done", "row_id", "result_path"} /
    {"type": "failed", "row_id", "error"}
        report the outcome; reply {"type": "ack"}.
  client -> supervisor (one-shot connections, e.g. jobs/supervisor_client.py):
    {"type": "enqueue", "rows": [...]} -> {"type": "enqueued", "ids": [...]}
    {"type": "status"} -> {"type": "status", "workers": [...],
                           "queues": {...}, "running": [...],
                           "completed": n, "failed": n}
    {"type": "shutdown"} -> {"type": "bye"} (the supervisor exits).

Row dict (in-memory only): id, suite, task_id, strategy, exit,
backend_hint, run, pool, status (queued/running/done/failed), worker,
attempts, result_path, error, declined_by (worker ids that cannot fit it).

Placement is dispatch-time: the supervisor knows every worker's ctx_max
and pairs tasks to workers by required ctx (Phase 6d refines this with
per-task prompt lengths; rows do not carry prompt_len yet, so the Phase 3
check uses max_new as a lower bound -- a task whose max_new alone exceeds
a worker's ctx_max can never fit there). Claim-time decline is only a
fallback for a worker that finds a row un-runnable.

Failure handling: a worker death is known the moment its socket closes
(EOF) -- its in-flight row is requeued to the FRONT of its pool queue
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


class Supervisor:
    """Holds the in-memory queues and supervises one worker per device."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        worker_specs: list[dict[str, str]],
        runner_specs: list[tuple[str, str]],
        tmax: int = 2816,
        chunk_size: int = 512,
        max_buffer_mib: int = 4095,
        backend_dir: Path,
        research_dir: Path,
        drain: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self._worker_specs = list(worker_specs)
        self.runner_specs = list(runner_specs)
        self.tmax = tmax
        self.chunk_size = chunk_size
        self.max_buffer_mib = max_buffer_mib
        self.backend_dir = Path(backend_dir)
        self.research_dir = Path(research_dir)
        self.drain = drain
        self._lock = threading.Lock()
        self._queues: dict[str, deque[dict[str, Any]]] = {}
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
            "--pool", spec["pool"],
            "--supervisor-host", self.host,
            "--supervisor-port", str(self.port),
            "--tmax", str(self.tmax),
            "--chunk", str(self.chunk_size),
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
        print(
            f"[supervisor] spawned worker {worker_id} "
            f"(backend={spec['backend']} pool={spec['pool']} pid={proc.pid})",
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
            info = self._workers.setdefault(
                worker_id,
                {"spec": {
                    "worker_id": worker_id,
                    "backend": str(msg.get("backend", "")),
                    "pool": str(msg.get("pool", "default")),
                }},
            )
            info["worker_id"] = worker_id
            info["conn"] = conn
            info["backend"] = str(msg.get("backend", ""))
            info["pool"] = str(msg.get("pool", "default"))
            info["ctx_max"] = int(msg.get("ctx_max", 0))
            info["connected"] = True
            info["busy"] = False
            info["current_row_id"] = None
        print(
            f"[supervisor] worker {worker_id} connected "
            f"(backend={info['backend']} pool={info['pool']} "
            f"ctx_max={info['ctx_max']})",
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
                    print(
                        f"[supervisor] worker {worker_id} died mid-row "
                        f"{row_id} ({row['task_id']}); requeued to front of "
                        f"{row['pool']} (attempts={row['attempts']})",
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
                    f"(restarts={restarts}, max={MAX_RESTARTS}); its pool "
                    f"keeps the rows",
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
                    return {"type": "wait"}
                row["status"] = "running"
                row["worker"] = worker_id
                info["busy"] = True
                info["current_row_id"] = row["id"]
                print(
                    f"[supervisor] row {row['id']} ({row['task_id']}, "
                    f"strategy={row['strategy']}, "
                    f"backend_hint={row['backend_hint']}) -> {worker_id} "
                    f"(attempts={row['attempts']})",
                    flush=True,
                )
                return {"type": "task", "row": row}
            if mtype == "done":
                row = self._rows.get(int(msg["row_id"]))
                if row is not None and row["status"] == "running":
                    row["status"] = "done"
                    row["result_path"] = msg.get("result_path")
                    self._completed += 1
                    print(
                        f"[supervisor] row {row['id']} ({row['task_id']}) done "
                        f"-> {row['result_path']} (completed={self._completed})",
                        flush=True,
                    )
                info["busy"] = False
                info["current_row_id"] = None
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
        """Assign ids + pools and append rows. Caller holds the lock."""
        ids: list[int] = []
        known_pools = {s["pool"] for s in self._worker_specs}
        for r in rows:
            row = {
                "id": self._next_id,
                "suite": str(r.get("suite", "")),
                "task_id": str(r.get("task_id", "")),
                "strategy": str(r.get("strategy", "")),
                "exit": str(r.get("exit", "recover")),
                "backend_hint": str(r.get("backend_hint", "")),
                "run": dict(r.get("run") or {}),
                "pool": self._pool_for_row(r),
                "status": "queued",
                "worker": None,
                "attempts": 0,
                "result_path": None,
                "error": None,
                "declined_by": [],
            }
            self._next_id += 1
            self._rows[row["id"]] = row
            self._queues.setdefault(row["pool"], deque()).append(row)
            ids.append(row["id"])
            if row["pool"] not in known_pools:
                # Phase 6a: a row in a pool with no worker would sit queued
                # forever; say so loudly at enqueue time instead of silently.
                print(
                    "[supervisor] WARNING: row %s (%s) is in pool %r, "
                    "which has no worker in --workers; it will stay "
                    "queued until a worker of that pool connects"
                    % (row["id"], row["task_id"], row["pool"]),
                    flush=True,
                )
        return ids

    def _pool_for_row(self, r: dict[str, Any]) -> str:
        """A row's pool: explicit, else its backend_hint's pool, else default."""
        if r.get("pool"):
            return str(r["pool"])
        hint = str(r.get("backend_hint", ""))
        if hint:
            for info in self._workers.values():
                if info.get("backend") == hint:
                    return str(info.get("pool", "default"))
            for spec in self._worker_specs:  # workers may not have connected yet
                if spec["backend"] == hint:
                    return spec["pool"]
        return "default"

    def _pick_row(self, w: dict[str, Any]) -> dict[str, Any] | None:
        """Oldest fitting row in the worker's pool: backend match first,
        then within-pool stealing. Caller holds the lock."""
        q = self._queues.get(w["pool"])
        if not q:
            return None
        for row in q:
            if (
                row["backend_hint"] == w["backend"]
                and w["worker_id"] not in row["declined_by"]
                and self._fits(row, w)
            ):
                q.remove(row)
                return row
        for row in q:
            if (
                w["worker_id"] not in row["declined_by"]
                and self._fits(row, w)
            ):
                q.remove(row)
                return row
        return None

    def _fits(self, row: dict[str, Any], w: dict[str, Any]) -> bool:
        """Dispatch-time ctx check (Phase 3: max_new as the lower bound --
        rows do not carry prompt_len yet; Phase 6d refines this). A row
        that cannot fit is declined for this worker and stays queued."""
        run = row["run"]
        max_new = run.get("max_new") or 2048
        prompt_len = run.get("prompt_len")
        if prompt_len is not None:
            required = int(prompt_len) + int(max_new)
        else:
            required = int(max_new)
        if required > int(w.get("ctx_max", 0)):
            if w["worker_id"] not in row["declined_by"]:
                row["declined_by"].append(w["worker_id"])
                print(
                    f"[supervisor] row {row['id']} ({row['task_id']}) does "
                    f"not fit {w['worker_id']} (needs ctx>={required}, "
                    f"ctx_max={w.get('ctx_max')}); declined",
                    flush=True,
                )
            return False
        return True

    def _requeue_front(self, row: dict[str, Any]) -> None:
        """Return a row to the FRONT of its pool queue. Caller holds the lock."""
        row["status"] = "queued"
        row["worker"] = None
        self._queues.setdefault(row["pool"], deque()).appendleft(row)

    def _status_locked(self) -> dict[str, Any]:
        """Snapshot for the status message. Caller holds the lock."""
        return {
            "workers": [
                {
                    "worker_id": wid,
                    "backend": info.get("backend"),
                    "pool": info.get("pool"),
                    "ctx_max": info.get("ctx_max"),
                    "connected": bool(info.get("connected")),
                    "busy": bool(info.get("busy")),
                    "current_row_id": info.get("current_row_id"),
                    "pid": info.get("pid"),
                }
                for wid, info in sorted(self._workers.items())
            ],
            "queues": {pool: len(q) for pool, q in sorted(self._queues.items())},
            "running": [
                r["id"] for r in self._rows.values() if r["status"] == "running"
            ],
            "completed": self._completed,
            "failed": self._failed,
        }

    def _drain_ready(self) -> bool:
        """--drain: at least one row finished, queues empty, no worker busy."""
        with self._lock:
            if self._completed + self._failed == 0:
                return False
            if any(len(q) > 0 for q in self._queues.values()):
                return False
            return not any(info.get("busy") for info in self._workers.values())
