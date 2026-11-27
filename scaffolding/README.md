# Scaffolding

One-off scripts that scaffolded the backend work in this repo -- the M8/M9
full-model Vulkan assembly probes and the `an_*` attention experiments.
They are NOT part of the runnable surface: nothing in `backends/`,
`dispatch/`, or the jobs imports them, and they are not run by any job.
They are kept because they record how the backend got built (probe
sequences, placement experiments, intermediate checks), not because they
are needed to run it.

## Location choice (Step 5g, DESIGN.md section 2(h))

DESIGN.md says: put scaffolding "where the code they scaffold lives".
These scripts scaffold the Vulkan backend work that lives in THIS repo
(`backends/ggml_vulkan.py`, `full-model-vk.py`, the M7-M9 probe series),
so they live here, in `python-torch-vulkan/scaffolding/`, not in the
research repo (`llm-info-geometry`) and not under `probes/` (which holds
live probes). The alternative -- a `scaffolding/` folder in
llm-info-geometry -- was rejected: these scripts never touch core/ or the
jobs; they scaffold backend code only.

## Origin

Moved 2026-11-27 from `probes/archive/` (commit cf1c6c6, Step 2 move),
via `git mv` so history follows. Count correction: DESIGN.md section
2(h) says "the 5 one-off scripts", but `probes/archive/` actually held
**11** files; all 11 moved:

| file | what it scaffolded |
| --- | --- |
| `_m9_debug.py` | M9 full-model debug probe |
| `_m9_full128.py` | M9 full-128 probe |
| `_m9_half.py` | M9 half-precision probe |
| `_m9_order.py` | M9 node-order probe |
| `_m9_place.py`, `_m9_place2.py` | M9 tensor-placement probes |
| `an_fulla.py`, `an_fulla2.py` | full-attention experiments |
| `an_iter.py`, `an_iter32.py` | attention iteration experiments |
| `progress-m8-update-tmp.py` | M8 progress scratch (temporary, kept for the record) |

`probes/archive/` no longer exists.
