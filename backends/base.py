"""Backend interface (Step 5, DESIGN.md section 2(i) + REFACTOR-PLAN section 3.3).

A backend is a dumb driver: it loads the model, runs one prefill, runs one
decode step at a time, reads back hidden states, and applies a steering delta
that the job hands it. It never imports core and never decides anything:
the gate / steering decision lives in core.strategy and the run loop
lives in the job (jobs/run_gated.py via core.forward). The job is the only
place that imports both core and backends.

Only numpy crosses the boundary: prefill / decode_step return numpy arrays,
set_steer takes a numpy array (or None). No torch tensor / ggml graph object
leaves a backend.

Lifecycle (job order matters on the 590 -- see VulkanBackend):
    load(model_dir)          # device open + weights (host RAM for vulkan)
    prefill(prompt_ids)      # resident prefill, BEFORE prepare() on vulkan:
                             # the resident graph and the decode graph each
                             # hold a full copy of the weights, so they must
                             # never be alive at the same time on the 590.
    prepare(ctx)            # bind the decode graph (vulkan); no-op on torch
    decode_step(tok, pos)    # one step; the job drives feed + generation
    reset()                  # clear caches between tasks (arena worker reuse)
    close()                  # free device state

Chunked prefill is NOT a backend method: the mechanism lives in
core.forward (it steps the prompt through decode_step in chunks) and the
job decides the chunk size. A backend only needs decode_step for that.

Gate-input convention (the two backends genuinely differ, preserved here):
  * vulkan: gate_h19 is the STEERED L19 residual (the sampled pointer sits
    after the steer ADD node, exactly as step3-gated-decode-vk.py did).
    Pre-trigger the leaf is zero so the gate sees clean values; post-trigger
    the value carries the +alpha*(v_orthj19 . dw_orthj19) ~= +0.18 offset
    noted in that file.
  * torch: gate_h19 is the UNSTEERED L19 residual (the hook reads it before
    applying the delta, exactly as step7's StateTriggeredSteerer did).
The job feeds gate_h19 to core.strategy.steer_hook as-is.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

STEER_LAYERS_DEFAULT = (15, 19)
GATE_LAYER_DEFAULT = 19
SAMPLED_LAYERS_DEFAULT = (3, 7, 11, 15, 19, 23)


def load_model_metadata(model_dir: Path | str) -> dict[str, Any]:
    """Read intrinsic model metadata from config.json + tokenizer_config.json.

    Returns a dict with ``eos_ids``, ``sampled_layers``, ``hidden_size``,
    ``vocab_size``, and ``think_end_id`` (all empty/None if absent).
    """
    mdir = Path(model_dir)
    eos_list: list[int] = []
    sampled_layers: list[int] = []
    hidden_size: int | None = None
    vocab_size: int | None = None
    think_end_id: int | None = None

    cfg_path = mdir / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tcfg = raw_cfg.get("text_config") or raw_cfg
        raw_eos = tcfg.get("eos_token_id", raw_cfg.get("eos_token_id"))
        if isinstance(raw_eos, int):
            eos_list.append(int(raw_eos))
        elif isinstance(raw_eos, list):
            for x in raw_eos:
                if int(x) not in eos_list:
                    eos_list.append(int(x))
        ltypes = tcfg.get("layer_types") or []
        sampled_layers = [i for i, t in enumerate(ltypes) if t == "full_attention"]
        if tcfg.get("hidden_size") is not None:
            hidden_size = int(tcfg["hidden_size"])
        if tcfg.get("vocab_size") is not None:
            vocab_size = int(tcfg["vocab_size"])

    tok_cfg_path = mdir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tconf = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        decoder = tconf.get("added_tokens_decoder") or {}
        content_to_id = {
            info.get("content"): int(tid)
            for tid, info in decoder.items()
            if isinstance(info, dict) and info.get("content")
        }
        tok_eos = tconf.get("eos_token")
        if isinstance(tok_eos, dict):
            tok_eos = tok_eos.get("content")
        if isinstance(tok_eos, str) and tok_eos in content_to_id:
            tid = content_to_id[tok_eos]
            if tid not in eos_list:
                eos_list.append(tid)
        if "</think>" in content_to_id:
            think_end_id = content_to_id["</think>"]

    return {
        "eos_ids": tuple(eos_list),
        "sampled_layers": tuple(sampled_layers),
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "think_end_id": think_end_id,
    }

MIB = 1048576
CTX_MAX_RESERVE_MIB = 512

# Differential-measurement probe binds (Phase 6d, Q3): the effective
# bytes/token is measured by binding at these two ctx values and reading
# the free-memory difference. 2816 is the configured arena ctx; 20000 is
# large enough for the slope to dominate free-reading noise, small enough
# to bind on the 590 (its arena is about 3.7 GiB there).
MEASURE_CTX_LO = 2816
MEASURE_CTX_HI = 20000


def ctx_max_reserve_bytes(free_bytes):
    # Headroom (design section 8.3 mechanism 4, Q2): max(512 MiB, 10% free).
    return max(CTX_MAX_RESERVE_MIB * MIB, int(free_bytes) // 10)


def compute_ctx_max(free_excluding_weights_bytes, kv_effective_bytes_per_token):
    # ctx_max = (free_excluding_weights - reserve) // kv_effective, floored.
    # The formula is written in CUDA mode (Phase 6d, Q2): free is DEFINED
    # as excluding weights (the torch convention -- torch weights are
    # resident after load(), so free_mib() already excludes them). Vulkan
    # weights are resident too since the Step 7 load/prepare split, so
    # no backend needs a normalization in free_excluding_weights_bytes()
    # anymore; the formula itself has no weights term. kv_effective is
    # the measured
    # effective bytes/token (KV + intermediates, Phase 6d Q3) on vulkan,
    # or the exact kv_bytes_per_token on torch. May be <= 0 when nothing
    # fits; the caller treats that as a hard fail.
    free_excl = int(free_excluding_weights_bytes)
    reserve = ctx_max_reserve_bytes(free_excl)
    return (free_excl - reserve) // int(kv_effective_bytes_per_token)


class NonFiniteLogitsError(RuntimeError):
    """Logits with a non-finite (NaN / +-inf) entry left a backend.

    Raised by check_logits_finite() from a backend's decode_step().
    A non-finite logit means the forward itself broke -- e.g. the ggml
    Vulkan soft_max_large max-reduction bug (2026-11-29): the row max
    came out -inf and exp(-inf - (-inf)) = NaN, so all 248,320 logits
    were NaN at the first decode step. That must fail the task loudly
    here, never silently complete with garbage tokens.
    """


def check_logits_finite(logits, *, backend_name, tok_id, pos):
    """Fail loudly on the first non-finite logit from a decode step.

    Called by every backend's decode_step() -- the single choke point
    every fed token passes through (prompt feed, chunked prefill,
    generation) -- so a future backend/numerics bug cannot silently
    produce tokens. Cheap: one isfinite pass over the (V,) logits.
    Raises NonFiniteLogitsError; returns None when all finite.
    """
    arr = np.asarray(logits)
    bad = ~np.isfinite(arr)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return
    first = int(np.argmax(bad))
    raise NonFiniteLogitsError(
        f"{backend_name}: non-finite logits at tok={tok_id} pos={pos}: "
        f"{n_bad}/{arr.size} entries non-finite "
        f"(first at index {first}, value {arr.flat[first]!r})"
    )


@dataclass
class PrefillResult:
    """One full-prompt forward: logits + sampled hidden per layer.

    `logits` is the full (P, V) float32 reference -- present for the
    resident prefill (and the saved-npz path, which the job builds). It is
    None for the chunked-prefill path, where materialising (P, V) would
    cost ~2.8 GB at P=2789 for a reference that is the feed itself: there
    `logits_last` (the last position's logits, which start generation)
    and the per-position `sampled` are what the job needs.
    """

    logits: np.ndarray | None  # (P, V) float32, or None (chunked path)
    sampled: dict[int, np.ndarray]  # layer -> (P, H) float32
    logits_last: np.ndarray  # (V,) float32, last prompt position
    cache_warm: bool = False  # True only if the decode cache is already warm
    # (chunked-prefill path: the prompt was stepped through decode_step,
    # so the job must NOT replay the feed -- see core.forward).


@dataclass
class StepResult:
    """One decode step: logits + sampled hidden + the gate input."""

    logits: np.ndarray  # (V,) float32, logits AFTER feeding (tok_id, pos)
    sampled: dict[int, np.ndarray]  # layer -> (H,) float32, POST-steer
    gate_h19: np.ndarray | None = None  # (H,) float32, backend gate input
    # (vulkan: steered h19; torch: unsteered h19 -- see module docstring).


class Backend(ABC):
    """Minimal per-device driver (REFACTOR-PLAN section 3.3)."""

    name: str = "?"
    sampled_layers: tuple[int, ...] = SAMPLED_LAYERS_DEFAULT
    steer_layers: tuple[int, ...] = STEER_LAYERS_DEFAULT
    gate_layer: int = GATE_LAYER_DEFAULT
    hidden_size: int = 1024
    vocab_size: int = 248320
    eos_ids: tuple[int, ...] = ()

    @abstractmethod
    def load(self, model_dir: Path | str, config: Any = None) -> None:
        """Open the device and load weights. No graph is bound yet."""
        raise NotImplementedError

    @abstractmethod
    def prepare(self, ctx: int) -> None:
        """Bind the decode graph for sequences up to ctx positions.

        Idempotent and monotonic: calling prepare() again with a ctx no
        larger than the bound one is a no-op (the arena worker prepares
        once at max ctx and reuses the graph); a larger ctx rebinds.
        Backends with no fixed-size graph (torch) implement this as a
        no-op and say so; the cache grows dynamically there.
        """
        raise NotImplementedError

    @property
    def prepared_ctx(self) -> int | None:
        """ctx of the currently bound decode graph, or None.

        The forward framework skips prepare() when this is already >=
        the needed ctx (arena reuse). Backends with no fixed-size graph
        (torch) report the largest ctx prepare() was called with: the
        cache grows dynamically, so the number is a capacity claim, not
        a bound graph."""
        return None

    @property
    def kv_bytes_per_token(self):
        # KV-cache bytes per sequence position (K and V together, all
        # layers that keep a per-position cache): 2 * n_full_layers *
        # kv_heads * head_dim * dtype_bytes. DeltaNet layers keep
        # fixed-size recurrent state, so they contribute 0 per token.
        # Derived from the loaded model config; raises before load().
        raise NotImplementedError("%s does not report kv_bytes_per_token" % self.name)

    @property
    def weights_bytes(self):
        # Weight bytes the decode graph holds in device memory. Derived
        # from the loaded model; raises before load().
        raise NotImplementedError("%s does not report weights_bytes" % self.name)

    def free_excluding_weights_bytes(self):
        # Device free bytes with weights excluded -- the ctx_max
        # formula's free (Phase 6d, Q2). Torch: free_mib() already
        # excludes the resident weights. Vulkan (since Step 7): the
        # weights are resident from load() (WeightStore), so free
        # already excludes them and no subtraction is needed.
        # Raises when the backend cannot report memory.
        raise NotImplementedError(f"{self.name} does not report device memory")

    def measure_effective_bytes_per_token(self, ctx_lo=MEASURE_CTX_LO, ctx_hi=MEASURE_CTX_HI):
        # Differential measurement (Phase 6d, Q3): bind at two ctx values,
        # read free after each, return (free_lo - free_hi) // (ctx_hi -
        # ctx_lo) -- KV + intermediates per token, no hardcoded constant.
        # The base returns None: backends whose KV cost is exact from
        # config (torch) do not measure and use kv_bytes_per_token.
        # Vulkan overrides this. Runs BEFORE the first real bind; the
        # worker rebinds at the configured ctx afterwards.
        return None

    def probe_max_single_alloc_bytes(self, rounds=10):
        # Largest single tensor allocation the backend grants (bisect
        # over rounds attempts), in bytes. Phase 6d (Q1): the probe no
        # longer feeds the ctx formula -- it is the u_batch /
        # single-chunk ceiling, plus a sanity check that the largest
        # single tensor the backend needs fits under the cap. No
        # threshold and never a startup failure (the worker catches
        # everything here).
        # Backends without a device allocator raise NotImplementedError.
        raise NotImplementedError("%s does not support a single-allocation probe" % self.name)

    @abstractmethod
    def prefill(self, prompt_ids: list[int]) -> PrefillResult:
        """One full-prompt forward; returns logits + sampled per layer."""
        raise NotImplementedError

    @abstractmethod
    def decode_step(self, tok_id: int, pos: int) -> StepResult:
        """Feed one token at absolute position pos; returns logits + sampled.

        The backend writes back whatever cache/state the next step needs
        before returning (vulkan: K/V + GDN state; torch: past_key_values).
        """
        raise NotImplementedError

    @abstractmethod
    def set_steer(self, layer: int, vec_or_zero: np.ndarray | None) -> None:
        """Set the steering delta ADDED at `layer` (last position only).

        `vec_or_zero` is the already-scaled delta (alpha * v_orthj) as a
        float32 (H,) array; None (or a zero vector) means steering off at
        that layer. Torch backends apply it in a hook; the ggml backend
        tensor_sets its steer leaf.
        """
        raise NotImplementedError

    def set_steer_all(self, deltas: dict[int, np.ndarray | None]) -> None:
        """Set the steering delta for every steered layer at once."""
        for layer in self.steer_layers:
            self.set_steer(layer, deltas.get(layer))

    def set_patch(self, layer: int, state: np.ndarray | None,
                  mask: np.ndarray | None = None) -> None:
        """Set a one-step residual REPLACEMENT at `layer` (last position only).

        `state` is the replacement residual as a float32 (H,) array; None
        means patch off at that layer. When `mask` (bool (H,)) is given,
        only the masked coordinates are replaced (the rest keep the
        backend's own residual) -- the top-k neuron patch. The patch takes
        precedence over the steering delta at the same layer (replace wins
        over add); the gate input is still the pre-patch residual.
        Backends that cannot replace a residual (ggml) raise
        NotImplementedError; the patch job runs on torch only.
        """
        raise NotImplementedError(f"{self.name} does not support set_patch")

    @abstractmethod
    def reset(self) -> None:
        """Clear per-task state (caches, conv state, steer leaves) so the
        next task can reuse the loaded model and bound graph."""
        raise NotImplementedError

    @abstractmethod
    def unprepare(self) -> None:
        """Free the decode graph bound by prepare(), keeping the loaded
        model so the next task can prefill + prepare again.

        The one-off job calls this after each task (the vulkan resident
        graph's intermediates overlap the decode arena, so the resident
        prefill of the next task cannot run while a decode graph is
        bound; the weights themselves are shared via the WeightStore
        since Step 7). The arena worker does NOT call this between
        tasks -- it prepares once at max ctx and reuses the graph via
        reset(). Torch backends implement this as a no-op."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Free device state (buffers, contexts, hooks, model)."""
        raise NotImplementedError

    def free_mib(self) -> tuple[float, float]:
        """(free, total) device memory in MiB, if the backend can report it."""
        raise NotImplementedError(f"{self.name} does not report device memory")
