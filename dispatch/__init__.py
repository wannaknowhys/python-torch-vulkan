"""In-memory dispatcher (Step 6 Phase 3): supervisor + one worker per device.

The supervisor (dispatch.supervisor.Supervisor, entry dispatch/run.py)
holds the queues in memory (one per pool); workers
(dispatch.worker.Worker) are its children and talk to it over a
localhost socket. The SQLite queue module is legacy: it keeps
its history (F:\\Dev\\dispatch-queue.db) but nothing on the new path
imports it (guard rule 10).
"""

from dispatch.supervisor import Supervisor  # noqa: F401
from dispatch.worker import Worker  # noqa: F401

__all__ = ["Supervisor", "Worker"]
