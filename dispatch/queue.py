"""SQLite task queue (Step 5h, DESIGN.md section 2(i) / section 3.6).

The dispatcher stays generic: it knows suites, task ids, strategies,
exits and backend hints as opaque strings, and NEVER learns what a
parameter means or what a task is. The generator (jobs/configs/) resolves
suites to task ids and writes one row per (run, task); the workers claim
rows, run them, and record the result path. One worker per device pulls
tasks; a worker with no matching task steals the oldest queued row for
any backend (work stealing).

Schema (F:\\Dev\\dispatch-queue.db, one table):
  tasks(id, suite, task_id, strategy, exit, backend_hint, status, worker,
        attempts, result_path, run_json, error, created_at, claimed_at,
        finished_at)
Statuses: queued -> claimed -> done | failed. A claim older than
STALE_CLAIM_S is requeued (worker died); attempts counts claims.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_DB = Path(r"F:\Dev\dispatch-queue.db")
STALE_CLAIM_S = 3600  # a claim older than this is presumed dead and requeued

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    suite TEXT NOT NULL,
    task_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    exit TEXT NOT NULL DEFAULT 'recover',
    backend_hint TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    worker TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    result_path TEXT,
    run_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    created_at REAL NOT NULL,
    claimed_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_tasks_status_backend
    ON tasks (status, backend_hint, id);
"""


def connect(db_path: Path | str = DEFAULT_DB) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def enqueue_task(conn: sqlite3.Connection, *, suite: str, task_id: str,
                 strategy: str, exit: str = "recover", backend_hint: str,
                 run: dict[str, Any] | None = None) -> int:
    """Insert one (run, task) row; returns its id. Duplicate (run, task)
    rows are allowed -- the generator is responsible for not enqueueing
    the same run twice (it writes runs.jsonl as its record)."""
    cur = conn.execute(
        "INSERT INTO tasks (suite, task_id, strategy, exit, backend_hint,"
        " status, run_json, created_at) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)",
        (suite, task_id, strategy, exit, backend_hint,
         json.dumps(run or {}), time.time()))
    conn.commit()
    return int(cur.lastrowid)


def enqueue_runs(conn: sqlite3.Connection, runs: list[dict[str, Any]],
                 task_ids_for: Any) -> list[int]:
    """Enqueue generator runs: one row per (run, task).

    ``task_ids_for`` maps a run dict to its task-id list (the generator
    owns suite resolution -- the queue never learns what a suite is).
    Returns the inserted row ids."""
    ids: list[int] = []
    for run in runs:
        for task_id in task_ids_for(run):
            ids.append(enqueue_task(
                conn, suite=str(run.get("suite", "")),
                task_id=task_id, strategy=str(run.get("strategy", "")),
                exit=str(run.get("exit", "recover")),
                backend_hint=str(run.get("backend", "")),
                run=run))
    return ids


def requeue_stale(conn: sqlite3.Connection,
                  stale_s: float = STALE_CLAIM_S) -> int:
    """Return long-claimed rows to queued (worker presumed dead)."""
    cutoff = time.time() - stale_s
    cur = conn.execute(
        "UPDATE tasks SET status='queued', worker=NULL, claimed_at=NULL,"
        " attempts=attempts+1 WHERE status='claimed' AND claimed_at < ?",
        (cutoff,))
    conn.commit()
    return int(cur.rowcount)


def claim(conn: sqlite3.Connection, worker: str, backend_hint: str,
          stale_s: float = STALE_CLAIM_S) -> dict[str, Any] | None:
    """Claim the oldest queued row: prefer the worker's backend, else
    steal the oldest queued row for any backend. Atomic (one transaction);
    returns the row dict or None when the queue is empty."""
    requeue_stale(conn, stale_s)
    with conn:
        row = conn.execute(
            "SELECT * FROM tasks WHERE status='queued' AND backend_hint=?"
            " ORDER BY id LIMIT 1", (backend_hint,)).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT * FROM tasks WHERE status='queued'"
                " ORDER BY id LIMIT 1").fetchone()
        if row is None:
            return None
        cur = conn.execute(
            "UPDATE tasks SET status='claimed', worker=?, claimed_at=?,"
            " attempts=attempts+1 WHERE id=? AND status='queued'",
            (worker, time.time(), row["id"]))
        if cur.rowcount == 0:
            return None  # another worker claimed it first; caller retries
    row = conn.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone()
    return dict(row) if row else None


def mark_done(conn: sqlite3.Connection, task_row_id: int,
              result_path: str | None = None) -> None:
    conn.execute(
        "UPDATE tasks SET status='done', result_path=?, finished_at=?"
        " WHERE id=?", (result_path, time.time(), task_row_id))
    conn.commit()


def mark_failed(conn: sqlite3.Connection, task_row_id: int,
                error: str) -> None:
    conn.execute(
        "UPDATE tasks SET status='failed', error=?, finished_at=?"
        " WHERE id=?", (error, time.time(), task_row_id))
    conn.commit()


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute(
        "SELECT status, COUNT(*) AS n FROM tasks GROUP BY status").fetchall()
    return {r["status"]: int(r["n"]) for r in rows}


def list_tasks(conn: sqlite3.Connection, status: str | None = None,
               limit: int = 50) -> list[dict[str, Any]]:
    if status is None:
        rows = conn.execute(
            "SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM tasks WHERE status=? ORDER BY id DESC LIMIT ?",
            (status, limit)).fetchall()
    return [dict(r) for r in rows]
