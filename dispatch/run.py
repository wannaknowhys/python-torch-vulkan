"""Supervisor entry (Step 6 Phase 3, design section 8.6).

One supervisor process holds the in-memory queues (one per pool) and
supervises one worker subprocess per device (see dispatch/supervisor.py).
Start it from the backend repo:

    python -m dispatch.run --workers vulkan-1@pool-590 cuda-1@pool-cuda-cpu cpu-1@pool-cuda-cpu
    python -m dispatch.run --workers vulkan-1 --drain

--workers takes one entry per device: "<backend>-<name>[@<pool>]"
(e.g. "cuda-1@pool-cuda-cpu"); the backend is the prefix before the
first "-"; the pool defaults to "default". One worker per device; one
worker holds one backend; pool membership is per worker, given at spawn.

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
    """"<backend>-<name>[@<pool>]" -> {worker_id, backend, pool}."""
    if "@" in spec:
        name, pool = spec.split("@", 1)
    else:
        name, pool = spec, "default"
    backend = name.split("-", 1)[0]
    if backend not in ("vulkan", "cuda", "cpu"):
        raise ValueError(
            f"bad --workers entry {spec!r}: backend must be vulkan/cuda/cpu"
        )
    if not name or not pool:
        raise ValueError(
            f"bad --workers entry {spec!r}: expected '<backend>-<name>[@<pool>]'"
        )
    return {"worker_id": name, "backend": backend, "pool": pool}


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
                    metavar="NAME[@POOL]",
                    help="one entry per device, e.g. "
                         "vulkan-1@pool-590 cuda-1@pool-cuda-cpu "
                         "cpu-1@pool-cuda-cpu")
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
    ap.add_argument("--tmax", type=int, default=2816,
                    help="decode-graph Tmax the workers' arenas bind once "
                         "(default 2816, covers the pilot max 2789)")
    ap.add_argument("--chunk", type=int, default=512,
                    help="chunked-prefill chunk size (default 512)")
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
        tmax=args.tmax,
        chunk_size=args.chunk,
        max_buffer_mib=args.max_buffer_mib,
        backend_dir=BACKEND_DIR,
        research_dir=research_dir,
        drain=args.drain,
    )
    return supervisor.serve()


if __name__ == "__main__":
    raise SystemExit(main())
