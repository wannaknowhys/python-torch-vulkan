"""Dispatch worker CLI (Step 5h).

One worker per device; run from the backend repo:

    python -m dispatch.run --backend vulkan --worker-id vulkan-1
    python -m dispatch.run --backend cuda --worker-id cuda-1 --once
    python -m dispatch.run --backend cpu --worker-id cpu-1 --max-tasks 4

The worker claims queued rows (preferring its own backend, stealing
otherwise), runs them through the gated job, and records done/failed.
It exits when the queue is empty. Start one per device; the queue is
the only coordination (no central scheduler process).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from dispatch import queue as dispatch_queue  # noqa: E402
from dispatch.worker import Worker  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Dispatch worker (one per device).")
    ap.add_argument("--backend", choices=["vulkan", "cuda", "cpu"], required=True,
                    help="backend this worker holds (also its claim preference)")
    ap.add_argument("--worker-id", required=True,
                    help="worker name recorded on claimed rows (e.g. vulkan-1)")
    ap.add_argument("--tmax", type=int, default=2816,
                    help="decode-graph Tmax the arena binds once (default 2816,"
                         " covers the pilot max 2789)")
    ap.add_argument("--chunk", type=int, default=512,
                    help="chunked-prefill chunk size (default 512)")
    ap.add_argument("--db", type=Path, default=dispatch_queue.DEFAULT_DB,
                    help="queue db path (default F:\\Dev\\dispatch-queue.db)")
    ap.add_argument("--max-buffer-mib", type=int, default=4095,
                    help="ggml Vulkan single-buffer cap in MiB (default 4095)")
    ap.add_argument("--once", action="store_true",
                    help="run a single claimed task, then exit")
    ap.add_argument("--max-tasks", type=int, default=None,
                    help="stop after this many tasks (done + failed)")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    worker = Worker(backend_name=args.backend, worker_id=args.worker_id,
                    tmax=args.tmax, chunk_size=args.chunk,
                    db_path=args.db, max_buffer_mib=args.max_buffer_mib)
    try:
        worker.start()
        worker.serve(once=args.once, max_tasks=args.max_tasks)
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
