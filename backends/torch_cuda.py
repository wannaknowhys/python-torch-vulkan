"""Torch backend (Step 5): P100 CUDA + CPU share one manual-loop driver.

Wraps step7-08b-causal-strategy.py's torch path (AutoModelForCausalLM +
StateTriggeredSteerer hooks) behind backends.base.Backend. This module
never imports core: the gate / strategy state machine and the run loop
live in the job; this backend only loads the model, runs forwards, reads
back hidden states, and applies the steering delta the job hands it.

What changed vs step7:
  * model.generate() is replaced by a manual loop (prefill + one-token
    decode_step with past_key_values), because the Backend interface is
    one step at a time. With think_budget=None (step7's usage) the
    StreamingBudgetForcer never modifies scores -- it only records
    top-256 / tracks close / code-closed state -- so greedy generate and
    the manual loop sample the same tokens; the stop rules now live in
    the job's CodingStopPolicy (core.forward), which mirrors the forcer.
  * The gate is no longer evaluated in the hook: the hook captures the
    UNSTEERED L19 residual as gate_h19 (exactly as step7's
    observe_and_maybe_steer read it before applying the delta) and the
    POST-steer residual as sampled (exactly as step7's sample hook
    recorded it after observe_and_maybe_steer returned). The job feeds
    gate_h19 to core.strategy and sets the next step's delta via
    set_steer().
  * prefill() DISCARDS its KV cache: the framework's feed loop replays
    the prompt through decode_step (building the cache from scratch and
    validating each position against the prefill reference), exactly
    like the 590 decode graph warms its caches during feed. This keeps
    the framework identical across backends; the extra prefill forward
    is one forward per task.
  * In always mode the prefill forward still steers only its LAST
    position (step7 behaviour); the vulkan resident prefill never steers
    (590 behaviour). The difference is documented in backends/base.py.

Model load is identical to step7: torch_dtype float16, device_map cuda,
attn_implementation sdpa. CPU (torch_cpu.py) is the same class with
device cpu + float32 -- the 0.8B FP32 eager path from the step8 / GRPO
CPU recompute.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from .base import Backend, PrefillResult, StepResult

SAMPLED_LAYERS = (3, 7, 11, 15, 19, 23)


def _find_layers_and_norm(model: Any) -> tuple[Any, Any]:
    """Locate decoder layers + final RMSNorm (verbatim step6-scaling-probe.py
    find_layers_and_norm, for 24-layer 0.8B / 32-layer 4B Qwen3.5)."""
    for chain in (("model", "language_model"), ("model",), ("language_model",), ()):
        cur = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "layers") and len(cur.layers) >= 16:
            return cur.layers, getattr(cur, "norm", None)
    raise RuntimeError(f"Could not locate decoder layers on {type(model).__name__}")


class TorchBackend(Backend):
    """Manual-loop torch driver; subclassed by CudaBackend / CpuBackend."""

    device: str = "cuda"
    torch_dtype: Any = torch.float16

    def __init__(self):
        self._model: Any = None
        self._layers: Any = None
        self._final_norm: Any = None
        self._handles: list[Any] = []
        self._cap: dict[int, np.ndarray] = {}
        self._gate_h19: np.ndarray | None = None
        self._deltas: dict[int, torch.Tensor | None] = {}
        self._patches: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
        self._cache: Any = None

    # -- hooks --------------------------------------------------------------
    def _make_hook(self, layer_idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            is_tup = isinstance(out, tuple)
            tensor = out[0] if is_tup else out
            # Gate input: the UNSTEERED last-position residual (step7 read
            # it before applying this step's steering).
            if layer_idx == self.gate_layer:
                self._gate_h19 = (
                    tensor[0, -1, :].detach().float().cpu().numpy().copy()
                )
            patch = self._patches.get(layer_idx)
            if patch is not None:
                # Patch: REPLACE the last-position residual (replace wins
                # over the steering delta). Masked: only masked coords.
                patch_state, patch_mask = patch
                new_tensor = tensor.clone()
                if patch_mask is not None:
                    new_tensor[:, -1, :] = torch.where(
                        patch_mask, patch_state, new_tensor[:, -1, :])
                else:
                    new_tensor[:, -1, :] = patch_state
                out = (new_tensor,) + out[1:] if is_tup else new_tensor
                tensor = new_tensor
            else:
                delta = self._deltas.get(layer_idx)
                if delta is not None and layer_idx in self.steer_layers:
                    # Steer the last position only (prefill: last prompt
                    # position; decode: the single position) -- step7 rule.
                    new_tensor = tensor.clone()
                    new_tensor[:, -1, :] = new_tensor[:, -1, :] + delta
                    out = (new_tensor,) + out[1:] if is_tup else new_tensor
                    tensor = new_tensor
            # Sampled: POST-steer (step7's sample hook ran after
            # observe_and_maybe_steer returned).
            if tensor.shape[1] == 1:
                self._cap[layer_idx] = (
                    tensor[0, -1, :].detach().float().cpu().numpy().copy()
                )
            else:
                self._cap[layer_idx] = (
                    tensor[0].detach().float().cpu().numpy().copy()
                )
            return out

        return _hook

    # -- lifecycle ----------------------------------------------------------
    def load(self, model_dir: Path | str, config: Any = None) -> None:
        if self.device == "cuda":
            if not torch.cuda.is_available() or "sm_60" not in torch.cuda.get_arch_list():
                raise RuntimeError("CUDA sm_60 (Tesla P100) is unavailable")
        self._model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=self.torch_dtype,
            device_map=self.device,
            attn_implementation="sdpa",
        )
        self._model.eval()
        layers, final_norm = _find_layers_and_norm(self._model)
        self._layers, self._final_norm = layers, final_norm
        last_layer_idx = len(layers) - 1
        for layer_idx in SAMPLED_LAYERS:
            mod = (
                final_norm
                if (layer_idx == last_layer_idx and final_norm is not None)
                else layers[layer_idx]
            )
            self._handles.append(mod.register_forward_hook(self._make_hook(layer_idx)))
        self.sampled_layers = SAMPLED_LAYERS
        print(f"[torch-{self.name}] model loaded on {self.device} "
              f"dtype={self.torch_dtype} layers={len(layers)}", flush=True)

    def prepare(self, tmax: int) -> None:
        # No-op by design: torch has no fixed-size graph; the KV cache
        # grows dynamically, so there is nothing to bind at tmax.
        return None

    def prefill(self, prompt_ids: list[int]) -> PrefillResult:
        if self._model is None:
            raise RuntimeError("prefill() before load()")
        ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        self._cap = {}
        self._gate_h19 = None
        with torch.no_grad():
            out = self._model(input_ids=ids, use_cache=True)
        # The cache is deliberately DISCARDED (see module docstring): the
        # framework's feed loop replays the prompt through decode_step.
        self._cache = None
        logits = out.logits[0].detach().float().cpu().numpy().astype(np.float32)
        sampled = {li: np.ascontiguousarray(self._cap[li], dtype=np.float32)
                   for li in SAMPLED_LAYERS}
        return PrefillResult(logits=np.ascontiguousarray(logits), sampled=sampled,
                             logits_last=np.ascontiguousarray(logits[-1]))

    def decode_step(self, tok_id: int, pos: int) -> StepResult:
        if self._model is None:
            raise RuntimeError("decode_step() before load()")
        ids = torch.tensor([[int(tok_id)]], dtype=torch.long, device=self.device)
        self._cap = {}
        self._gate_h19 = None
        with torch.no_grad():
            out = self._model(input_ids=ids, past_key_values=self._cache,
                              use_cache=True)
        self._cache = out.past_key_values
        logits = out.logits[0, -1].detach().float().cpu().numpy().astype(np.float32)
        sampled = {li: np.ascontiguousarray(self._cap[li], dtype=np.float32)
                   for li in SAMPLED_LAYERS}
        return StepResult(logits=np.ascontiguousarray(logits), sampled=sampled,
                          gate_h19=self._gate_h19)

    def set_steer(self, layer: int, vec_or_zero: np.ndarray | None) -> None:
        if layer not in self.steer_layers:
            raise ValueError(f"layer {layer} is not a steer layer {self.steer_layers}")
        if vec_or_zero is None or not np.any(vec_or_zero):
            self._deltas[layer] = None
            return
        self._deltas[layer] = (
            torch.from_numpy(np.ascontiguousarray(vec_or_zero, dtype=np.float32))
            .to(device=self.device, dtype=self.torch_dtype)
        )

    def set_patch(self, layer: int, state: np.ndarray | None,
                  mask: np.ndarray | None = None) -> None:
        """Set a one-step residual REPLACEMENT at `layer` (last position only).

        `state` is the replacement residual as a float32 (H,) array; None
        clears the patch at that layer. When `mask` (bool (H,)) is given,
        only the masked coordinates are replaced (top-k neuron patch).
        Only sampled layers carry a hook, so only they can be patched.
        The runner sets this for exactly one decode_step and clears it
        right after; reset() also clears it, so a patch never leaks
        across tasks.
        """
        if layer not in self.sampled_layers:
            raise ValueError(
                f'layer {layer} is not a sampled layer {self.sampled_layers}')
        if state is None:
            self._patches.pop(layer, None)
            return
        st = np.ascontiguousarray(state, dtype=np.float32)
        if st.shape != (self.hidden_size,):
            raise ValueError(
                f'patch state shape {st.shape} != ({self.hidden_size},)')
        st_t = torch.from_numpy(st).to(device=self.device,
                                        dtype=self.torch_dtype)
        mask_t = None
        if mask is not None:
            m = np.ascontiguousarray(mask, dtype=bool)
            if m.shape != (self.hidden_size,):
                raise ValueError(
                    f'patch mask shape {m.shape} != ({self.hidden_size},)')
            mask_t = torch.from_numpy(m).to(device=self.device)
        self._patches[layer] = (st_t, mask_t)

    def reset(self) -> None:
        self._cache = None
        self._deltas = {}
        self._patches = {}
        self._cap = {}
        self._gate_h19 = None

    def unprepare(self) -> None:
        # No-op: torch has no bound graph; reset() is the per-task step.
        return None

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        self._model = None
        self._layers = None
        self._final_norm = None
        self._cache = None
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def free_mib(self) -> tuple[float, float]:
        if self.device == "cuda":
            free_b, total_b = torch.cuda.mem_get_info()
            return free_b / 1048576.0, total_b / 1048576.0
        return super().free_mib()


class CudaBackend(TorchBackend):
    """P100 torch backend (name 'cuda')."""

    name = "cuda"
    device = "cuda"
    torch_dtype = torch.float16
