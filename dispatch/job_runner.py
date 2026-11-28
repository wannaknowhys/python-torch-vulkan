"""JobRunner protocol (Step 6 Phase 3, T1 IoC).

The dispatch worker is generic: it never imports a job package
(guard rule 3). Each job implements this protocol in its own runner module
(jobs/<job>/runner.py); the worker loads the runner by dotted path, asks it
to prepare a per-worker context once, and then passes that context through
unchanged for every task.

The context is opaque to dispatch: the protocol only ever types it as
``Any``. The worker reads exactly one generic field off it --
``ctx.job_cfg`` (every runner's context carries its job config) -- because
it needs ``job_cfg.MODEL_DIR`` to load the backend and passes the config
through to ``backend.load``. Job-specific fields (the gated steering
vectors and their companions) live in the runner's own context dataclass
and never appear in dispatch/ (design Tweak 1).

At most four methods (design section 3.1):

    prepare(backend_name, backend_dir) -> ctx
        Build the per-worker context once: tokenizer, vectors, scorer,
        job config. Called eagerly for the default runner at worker start
        (so the backend can load), lazily for the other runners on the
        first row of that job type. The worker guarantees prepare() runs
        before build_args() on the same runner.
    build_args(run) -> argparse.Namespace
        Turn one merged run dict (from jobs/generator.py) into the job's
        args namespace (parser defaults + run keys win). The worker then
        applies its own overrides (args.device = its backend,
        args.no_prefill = False, args.prefill_chunk, args.task).
    load_row(ctx, args, task_id) -> (row, prompt_ids)
        Resolve one task id to its task record + prompt token ids.
    run(ctx, backend, row, task_id, prompt_ids, args) -> (summary, result_path)
        Run the one task on the worker's already-loaded backend and return
        the per-task summary dict + the result path the supervisor records.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any, Protocol


class JobRunner(Protocol):
    """One job's side of the worker contract (see the module docstring)."""

    def prepare(self, backend_name: str, backend_dir: Path) -> Any:
        """Build the per-worker context (tokenizer, vectors, job config)."""
        ...

    def build_args(self, run: dict[str, Any]) -> argparse.Namespace:
        """Turn a merged run dict into the job's args namespace."""
        ...

    def load_row(
        self, ctx: Any, args: argparse.Namespace, task_id: str
    ) -> tuple[dict[str, Any], list[int]]:
        """Resolve a task id to (task record, prompt token ids)."""
        ...

    def run(
        self,
        ctx: Any,
        backend: Any,
        row: dict[str, Any],
        task_id: str,
        prompt_ids: list[int],
        args: argparse.Namespace,
    ) -> tuple[dict[str, Any], Path]:
        """Run one task on the loaded backend; return (summary, result_path)."""
        ...


def load_runner(dotted: str) -> JobRunner:
    """Instantiate a runner from a dotted path.

    Accepted forms: ``jobs.gated.runner:GatedRunner`` or
    ``jobs.gated.runner.GatedRunner``. Raises loudly on a bad path -- a
    misconfigured runner must fail at worker start, not on the first task.
    """
    if ":" in dotted:
        module_name, class_name = dotted.rsplit(":", 1)
    else:
        module_name, _, class_name = dotted.rpartition(".")
        if not module_name or not class_name:
            raise ImportError(
                f"bad runner path {dotted!r}: expected "
                f"'module:Class' or 'module.Class'"
            )
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls()


def parse_runner_specs(values: list[str]) -> dict[str, str]:
    """Parse repeatable --job-runner values into {job name: dotted path}.

    Each value is ``name=module:Class`` or a bare ``module:Class`` (which
    means the gated job). Later values win on a repeated name.
    """
    specs: dict[str, str] = {}
    for value in values:
        if "=" in value:
            name, dotted = value.split("=", 1)
        else:
            name, dotted = "gated", value
        name = name.strip()
        dotted = dotted.strip()
        if not name or not dotted:
            raise ValueError(
                f"bad --job-runner value {value!r}: expected "
                f"'name=module:Class' or 'module:Class'"
            )
        specs[name] = dotted
    return specs
