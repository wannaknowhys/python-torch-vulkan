"""SQLite dispatcher (Step 5h): queue + one worker per device.

The dispatcher is generic -- it never learns about parameters or tasks.
The generator writes rows (dispatch.queue.enqueue_runs); workers claim
them (dispatch.worker.Worker) and record done/failed.
"""

from dispatch import queue  # noqa: F401
from dispatch.worker import Worker  # noqa: F401

__all__ = ["queue", "Worker"]
