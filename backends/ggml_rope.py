"""RoPE node builder and the causal mask for the ggml graph.

Split from backends/ggml_model.py in Step 7 (see p7-apply/SPLIT-DESIGN.md).
"""

import numpy as np

from .ggml_constants import (
    GGML_ROPE_TYPE_NEOX,
    ROPE_N_CTX_ORIG,
    ROPE_THETA,
    ROT_DIM,
)


# ---------------- full-layer graph nodes (verbatim M9) ----------------

def rope_node(vk, ctx, x3, pos_ptr):
    return vk.base.ggml_rope_ext(ctx, x3, pos_ptr, None, ROT_DIM,
                                 GGML_ROPE_TYPE_NEOX, ROPE_N_CTX_ORIG,
                                 float(ROPE_THETA), 1.0, 0.0, 1.0, 32.0, 1.0)


def causal_mask_np(M):
    q = np.arange(M)[:, None]
    k = np.arange(M)[None, :]
    return np.where(k > q, -np.inf, 0.0).astype(np.float32)
