"""Weight loading from disk (safetensors, BF16->F32) for Qwen3.5-0.8B.

Split from backends/ggml_model.py in Step 7 (see p7-apply/SPLIT-DESIGN.md).
"""

import json
import os

import numpy as np
import torch
from safetensors import safe_open

from .ggml_constants import (
    HEADS,
    HIDDEN,
    MODEL_DIR,
    N_LAYERS,
    SAFETENSORS,
    VOCAB,
)


# ---------------- whole-model weight loading ----------------

FULL_NAMES = ["input_layernorm.weight", "post_attention_layernorm.weight",
              "self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight",
              "self_attn.q_norm.weight", "self_attn.k_norm.weight",
              "mlp.gate_proj.weight", "mlp.up_proj.weight",
              "mlp.down_proj.weight"]


FULL_EXPECTED = {
    "input_layernorm.weight": (1024,),
    "post_attention_layernorm.weight": (1024,),
    "self_attn.q_proj.weight": (4096, 1024),
    "self_attn.k_proj.weight": (512, 1024),
    "self_attn.v_proj.weight": (512, 1024),
    "self_attn.o_proj.weight": (1024, 2048),
    "self_attn.q_norm.weight": (256,),
    "self_attn.k_norm.weight": (256,),
    "mlp.gate_proj.weight": (3584, 1024),
    "mlp.up_proj.weight": (3584, 1024),
    "mlp.down_proj.weight": (1024, 3584),
}


GDN_NAMES = ["input_layernorm.weight", "post_attention_layernorm.weight",
             "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
             "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
             "linear_attn.conv1d.weight", "linear_attn.A_log",
             "linear_attn.dt_bias", "linear_attn.norm.weight",
             "linear_attn.out_proj.weight",
             "mlp.gate_proj.weight", "mlp.up_proj.weight",
             "mlp.down_proj.weight"]


GDN_EXPECTED = {
    "input_layernorm.weight": (1024,),
    "post_attention_layernorm.weight": (1024,),
    "linear_attn.in_proj_qkv.weight": (6144, 1024),
    "linear_attn.in_proj_z.weight": (2048, 1024),
    "linear_attn.in_proj_a.weight": (16, 1024),
    "linear_attn.in_proj_b.weight": (16, 1024),
    "linear_attn.conv1d.weight": (6144, 1, 4),
    "linear_attn.A_log": (16,),
    "linear_attn.dt_bias": (16,),
    "linear_attn.norm.weight": (128,),
    "linear_attn.out_proj.weight": (1024, 2048),
    "mlp.gate_proj.weight": (3584, 1024),
    "mlp.up_proj.weight": (3584, 1024),
    "mlp.down_proj.weight": (1024, 3584),
}


# ---------------- torch weight converters (verbatim M9/M13, renamed) ----------------

def torch_weights_full(W):
    """Torch F32 dict for ref_layer (same F32 values as the Vulkan graph).
    W stores projections transposed to (in, out); transpose back to the torch
    (out, in) layout the reference matmuls expect."""
    return {
        "Wq": torch.from_numpy(W["Wq_full"]),
        "Wk": torch.from_numpy(np.ascontiguousarray(W["Wk"].T)),
        "Wv": torch.from_numpy(np.ascontiguousarray(W["Wv"].T)),
        "Wo": torch.from_numpy(np.ascontiguousarray(W["Wo"].T)),
        "Wg": torch.from_numpy(np.ascontiguousarray(W["Wg"].T)),
        "Wu": torch.from_numpy(np.ascontiguousarray(W["Wu"].T)),
        "Wd": torch.from_numpy(np.ascontiguousarray(W["Wd"].T)),
        "w_in": torch.from_numpy(W["w_in"]),
        "w_post": torch.from_numpy(W["w_post"]),
        "w_qn": torch.from_numpy(W["w_qn"]),
        "w_kn": torch.from_numpy(W["w_kn"]),
    }


def torch_weights_gdn(W):
    return {
        "Wqkv": torch.from_numpy(np.ascontiguousarray(W["Wqkv"].T)),
        "Wz": torch.from_numpy(np.ascontiguousarray(W["Wz"].T)),
        "Wa": torch.from_numpy(np.ascontiguousarray(W["Wa"].T)),
        "Wb": torch.from_numpy(np.ascontiguousarray(W["Wb"].T)),
        "Wconv": torch.from_numpy(W["Wconv"][:, None, :]),
        "Wout": torch.from_numpy(np.ascontiguousarray(W["Wout"].T)),
        "Wg": torch.from_numpy(np.ascontiguousarray(W["Wg"].T)),
        "Wu": torch.from_numpy(np.ascontiguousarray(W["Wu"].T)),
        "Wd": torch.from_numpy(np.ascontiguousarray(W["Wd"].T)),
        "w_in": torch.from_numpy(W["w_in"]),
        "w_post": torch.from_numpy(W["w_post"]),
        "w_gdn": torch.from_numpy(W["w_gdn"]),
        "A_log": torch.from_numpy(W["A_log"]),
        "dt_bias": torch.from_numpy(W["dt_bias"]),
    }


def load_all_weights():
    """Load the TEXT model (24 layers + embed + final norm), BF16->F32 on host.
    Projection weights are stored TRANSPOSED to (in, out) -- the M6/M9
    convention: ggml leaves take ne=[K, N] with data W.T. Vision-tower tensors
    in the same safetensors file are NOT loaded (not part of the text model).
    Returns (ALL, emb, w_final, layer_types, text_params)."""
    path = os.path.join(MODEL_DIR, SAFETENSORS)
    with open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    layer_types = tc["layer_types"]
    assert len(layer_types) == N_LAYERS, f"layer_types len {len(layer_types)}"
    assert [i for i, t in enumerate(layer_types) if t == "full_attention"] == \
        [3, 7, 11, 15, 19, 23], f"full layers are not 3/7/11/15/19/23: {layer_types}"
    assert tc["tie_word_embeddings"] is True
    print(f"[weights] file: {SAFETENSORS} ({os.path.getsize(path)} bytes, F:)")
    print(f"[weights] tie_word_embeddings=True, no separate lm_head weight "
          f"(embed leaf is shared by get_rows and lm_head)")
    ALL = []
    text_params = 0
    with safe_open(path, framework="pt") as h:
        keys = set(h.keys())
        assert not any("lm_head" in k for k in keys), "unexpected lm_head weight"
        assert "model.language_model.embed_tokens.weight" in keys
        assert "model.language_model.norm.weight" in keys
        emb = np.ascontiguousarray(
            h.get_tensor("model.language_model.embed_tokens.weight").float().numpy())
        assert emb.shape == (VOCAB, HIDDEN), f"embed shape {emb.shape}"
        w_final = 1.0 + h.get_tensor(
            "model.language_model.norm.weight").float().numpy()
        text_params += VOCAB * HIDDEN + HIDDEN
        print(f"[weights] embed_tokens {tuple(emb.shape)} "
              f"final_norm (1+w) {tuple(w_final.shape)}")
        for li in range(N_LAYERS):
            pfx = f"model.language_model.layers.{li}."
            typ = layer_types[li]
            names = FULL_NAMES if typ == "full_attention" else GDN_NAMES
            expected = FULL_EXPECTED if typ == "full_attention" else GDN_EXPECTED
            raw = {}
            for n in names:
                t = h.get_tensor(pfx + n)
                assert tuple(t.shape) == expected[n], \
                    f"layer {li} {n}: {tuple(t.shape)} != {expected[n]}"
                raw[n] = t
            if typ == "full_attention":
                Wq_full = raw["self_attn.q_proj.weight"].float().numpy()
                idx_q, idx_g = [], []
                for hh in range(HEADS):
                    idx_q += list(range(hh * 512, hh * 512 + 256))
                    idx_g += list(range(hh * 512 + 256, hh * 512 + 512))
                W = {
                    "Wq_Q": np.ascontiguousarray(Wq_full[idx_q].T),
                    "Wq_G": np.ascontiguousarray(Wq_full[idx_g].T),
                    "Wq_full": Wq_full,
                    "Wk": np.ascontiguousarray(
                        raw["self_attn.k_proj.weight"].float().numpy().T),
                    "Wv": np.ascontiguousarray(
                        raw["self_attn.v_proj.weight"].float().numpy().T),
                    "Wo": np.ascontiguousarray(
                        raw["self_attn.o_proj.weight"].float().numpy().T),
                    "Wg": np.ascontiguousarray(
                        raw["mlp.gate_proj.weight"].float().numpy().T),
                    "Wu": np.ascontiguousarray(
                        raw["mlp.up_proj.weight"].float().numpy().T),
                    "Wd": np.ascontiguousarray(
                        raw["mlp.down_proj.weight"].float().numpy().T),
                    "w_in": 1.0 + raw["input_layernorm.weight"].float().numpy(),
                    "w_post": 1.0 + raw["post_attention_layernorm.weight"].float().numpy(),
                    "w_qn": 1.0 + raw["self_attn.q_norm.weight"].float().numpy(),
                    "w_kn": 1.0 + raw["self_attn.k_norm.weight"].float().numpy(),
                }
                nparams = 18352640
            else:
                W = {
                    "Wqkv": np.ascontiguousarray(
                        raw["linear_attn.in_proj_qkv.weight"].float().numpy().T),
                    "Wz": np.ascontiguousarray(
                        raw["linear_attn.in_proj_z.weight"].float().numpy().T),
                    "Wa": np.ascontiguousarray(
                        raw["linear_attn.in_proj_a.weight"].float().numpy().T),
                    "Wb": np.ascontiguousarray(
                        raw["linear_attn.in_proj_b.weight"].float().numpy().T),
                    "Wconv": np.ascontiguousarray(
                        raw["linear_attn.conv1d.weight"].float().numpy().squeeze(1)),
                    "Wout": np.ascontiguousarray(
                        raw["linear_attn.out_proj.weight"].float().numpy().T),
                    "Wg": np.ascontiguousarray(
                        raw["mlp.gate_proj.weight"].float().numpy().T),
                    "Wu": np.ascontiguousarray(
                        raw["mlp.up_proj.weight"].float().numpy().T),
                    "Wd": np.ascontiguousarray(
                        raw["mlp.down_proj.weight"].float().numpy().T),
                    "w_in": 1.0 + raw["input_layernorm.weight"].float().numpy(),
                    "w_post": 1.0 + raw["post_attention_layernorm.weight"].float().numpy(),
                    "w_gdn": raw["linear_attn.norm.weight"].float().numpy(),
                    "A_log": raw["linear_attn.A_log"].float().numpy(),
                    "dt_bias": raw["linear_attn.dt_bias"].float().numpy(),
                    "ssm_a": -np.exp(raw["linear_attn.A_log"].float().numpy()),
                }
                nparams = 21555360
            text_params += nparams
            ALL.append(W)
            if li in (0, 1, 3, 23):
                print(f"[weights] layer {li} {typ} params={nparams} "
                      f"(A_log/dtype spot-check skipped here; M13 verified)")
            del raw
    f32_bytes = text_params * 4
    print(f"[weights] TEXT model params={text_params} "
          f"F32 bytes={f32_bytes} ({f32_bytes / 1073741824:.3f} GiB)")
    assert text_params == 752393024, f"text params {text_params} != 752393024"
    return ALL, emb, w_final, layer_types, text_params
