"""Supervisor entry (Step 6 Phase 6d, design section 8.6).

One supervisor process holds the in-memory global queue and supervises
one worker subprocess per device (see dispatch/supervisor.py). Start it
from the backend repo:

    python -m dispatch.run --workers vulkan-1 cuda-1 cpu-1
    python -m dispatch.run --workers vulkan-1 --drain
    python -m dispatch.run --workers vulkan-1 cuda-1 cpu-1 --accept cpu-1:cpu,cuda

--workers takes one entry per device: "<backend>-<name>"
(e.g. "cuda-1"); the backend is the prefix before the first "-".
One worker per device; one worker holds one backend. A worker runs only
rows whose backend matches its own or is in its accepted-backends list
(--accept WORKER:backend,backend; default: its own backend only).

--research-dir is the llm-info-geometry checkout (the runners live
there); it comes from the LLM_INFO_GEOMETRY_DIR environment variable
first, then --research-dir, then the sibling checkout next to this repo
(with a deprecation warning -- set the env var or the flag).

--job-runner is repeatable ("name=module:Class", or "module:Class" for
gated) and is forwarded verbatim to every worker; the default is all
five jobs (gated, sample, patch, randprompt, capture). --drain exits
once at least one row finished and every queue is empty and no worker
is busy. Enqueue rows with: python -m jobs.generator ... --enqueue
(the generator talks to the supervisor over the same socket).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from dispatch.job_runner import parse_runner_specs  # noqa: E402
from dispatch.supervisor import DEFAULT_HOST, DEFAULT_PORT, Supervisor  # noqa: E402
from dispatch.worker import DEFAULT_RUNNERS  # noqa: E402


def _parse_worker_spec(spec: str) -> dict[str, str]:
    """"<backend>-<name>" -> {worker_id, backend} (Phase 6d: no pools)."""
    if "@" in spec:
        raise ValueError(
            f"bad --workers entry {spec!r}: '@pool' was removed in Phase 6d; "
            "use --accept WORKER:backend,backend for cross-backend backup"
        )
    name = spec
    backend = name.split("-", 1)[0]
    if backend not in ("vulkan", "cuda", "cpu"):
        raise ValueError(
            f"bad --workers entry {spec!r}: backend must be vulkan/cuda/cpu"
        )
    if not name:
        raise ValueError(
            f"bad --workers entry {spec!r}: expected '<backend>-<name>'"
        )
    return {"worker_id": name, "backend": backend}


def _parse_accept_entries(entries: list[str] | None, worker_specs: list[dict]) -> None:
    """--accept WORKER:backend,backend -> per-worker accepted_backends.

    Mutates worker_specs in place (each spec gains "accepted_backends").
    Default (no --accept entry): the worker accepts its own backend only.
    A worker always accepts its own backend, even if --accept omits it.
    """
    by_id = {s["worker_id"]: s for s in worker_specs}
    for s in worker_specs:
        s["accepted_backends"] = [s["backend"]]
    for entry in entries or []:
        if ":" not in entry:
            raise ValueError(
                f"bad --accept entry {entry!r}: expected 'WORKER:backend,backend'"
            )
        worker_id, backends = entry.split(":", 1)
        if worker_id not in by_id:
            raise ValueError(
                f"bad --accept entry {entry!r}: unknown worker {worker_id!r} "
                f"(workers: {sorted(by_id)})"
            )
        accepted = [b.strip() for b in backends.split(",") if b.strip()]
        if not accepted or any(b not in ("vulkan", "cuda", "cpu") for b in accepted):
            raise ValueError(
                f"bad --accept entry {entry!r}: backends must be vulkan/cuda/cpu"
            )
        own = by_id[worker_id]["backend"]
        if own not in accepted:
            accepted = [own] + accepted
        by_id[worker_id]["accepted_backends"] = accepted


def _resolve_research_dir(flag: Path | None) -> Path:
    """Research dir: LLM_INFO_GEOMETRY_DIR env first, then --research-dir,
    then the sibling checkout (deprecated). Fails loudly when missing."""
    env = os.environ.get("LLM_INFO_GEOMETRY_DIR")
    if env:
        p = Path(env)
        if not p.is_dir():
            raise SystemExit(
                f"LLM_INFO_GEOMETRY_DIR is set but not a directory: {env}"
            )
        return p
    if flag is not None:
        if not flag.is_dir():
            raise SystemExit(f"--research-dir is not a directory: {flag}")
        return flag
    p = BACKEND_DIR.parent / "llm-info-geometry"
    if not p.is_dir():
        raise SystemExit(
            "research dir not found: set LLM_INFO_GEOMETRY_DIR or "
            f"--research-dir (sibling fallback {p} does not exist)"
        )
    print(
        f"[run] WARNING: research dir from sibling fallback {p}; set "
        f"LLM_INFO_GEOMETRY_DIR or --research-dir instead",
        flush=True,
    )
    return p


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Supervisor: in-memory queues + one worker per device."
    )
    ap.add_argument("--workers", nargs="+", required=True,
                    metavar="NAME",
                    help="one entry per device, e.g. "
                         "vulkan-1 cuda-1 cpu-1")
    ap.add_argument("--accept", action="append", default=None,
                    metavar="WORKER:BACKEND,BACKEND",
                    help="cross-backend backup: worker accepts these "
                         "backends in addition to its own, e.g. "
                         "--accept cpu-1:cpu,cuda; default: each worker "
                         "accepts its own backend only")
    ap.add_argument("--research-dir", type=Path, default=None,
                    help="llm-info-geometry checkout (default: "
                         "LLM_INFO_GEOMETRY_DIR env, else sibling checkout)")
    ap.add_argument("--job-runner", action="append", default=None,
                    metavar="NAME=PATH",
                    help="runner for a job ('name=module:Class' or "
                         "'module:Class' = gated); repeatable, forwarded to "
                         "every worker; default: all five jobs")
    ap.add_argument("--supervisor-host", default=DEFAULT_HOST,
                    help=f"supervisor host (default {DEFAULT_HOST})")
    ap.add_argument("--supervisor-port", type=int, default=DEFAULT_PORT,
                    help=f"supervisor port (default {DEFAULT_PORT})")
    ap.add_argument("--ctx", type=int, default=2816,
                    help="decode-graph ctx the workers' arenas bind once "
                         "(default 2816, covers the pilot max 2789)")
    ap.add_argument("--u-batch", type=int, default=512,
                    help="chunked-prefill u_batch (default 512)")
    ap.add_argument("--max-buffer-mib", type=int, default=4095,
                    help="ggml Vulkan single-buffer cap in MiB (default 4095)")
    ap.add_argument("--drain", action="store_true",
                    help="exit once at least one row finished and every "
                         "queue is empty and no worker is busy")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    try:
        worker_specs = [_parse_worker_spec(s) for s in args.workers]
    except ValueError as exc:
        print(f"[run] {exc}", file=sys.stderr)
        return 2
    ids = [s["worker_id"] for s in worker_specs]
    if len(set(ids)) != len(ids):
        print(f"[run] duplicate worker ids in --workers: {args.workers}", file=sys.stderr)
        return 2
    try:
        _parse_accept_entries(args.accept, worker_specs)
    except ValueError as exc:
        print(f"[run] {exc}", file=sys.stderr)
        return 2
    research_dir = _resolve_research_dir(args.research_dir)
    try:
        runner_specs = parse_runner_specs(args.job_runner or list(DEFAULT_RUNNERS))
    except ValueError as exc:
        print(f"[run] {exc}", file=sys.stderr)
        return 2
    supervisor = Supervisor(
        host=args.supervisor_host,
        port=args.supervisor_port,
        worker_specs=worker_specs,
        runner_specs=list(runner_specs.items()),
        ctx=args.ctx,
        u_batch=args.u_batch,
        max_buffer_mib=args.max_buffer_mib,
        backend_dir=BACKEND_DIR,
        research_dir=research_dir,
        drain=args.drain,
    )
    return supervisor.serve()


if __name__ == "__main__":
    raise SystemExit(main())
