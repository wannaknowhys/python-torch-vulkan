"""Model constants and paths for the Qwen3.5-0.8B ggml-Vulkan model.

Split from backends/ggml_model.py in Step 7 (see p7-apply/SPLIT-DESIGN.md).
"""

from pathlib import Path


BIN_DIR = r"O:\llama.cpp\build\bin"


MODEL_DIR = r"F:\Dev\llm-info-geometry\models\Qwen3.5-0.8B"


VENV_PY = r"F:\Dev\llm-info-geometry\.venv\Scripts\python.exe"


SAFETENSORS = "model.safetensors-00001-of-00001.safetensors"


REPO_ROOT = Path(__file__).resolve().parent.parent  # PTV repo root


GGML_F32 = 0   # ggml.h:390


GGML_I32 = 26  # ggml.h:416


GGML_ROPE_TYPE_NEOX = 2  # ggml.h:251


HIDDEN = 1024


VOCAB = 248320


N_LAYERS = 24


HEADS = 8


KV_HEADS = 2


HEAD_DIM = 256


ROT_DIM = 64


ROPE_THETA = 1e7


ROPE_N_CTX_ORIG = 262144


SCALE = 1.0 / 16.0


EPS = 1e-6


S = 128            # GDN head_k_dim = head_v_dim


H_HEADS = 16       # GDN num_k_heads = num_v_heads


QKV_DIM = 6144


V_DIM = 2048


D_CONV = 4


SAMPLED = [3, 7, 11, 15, 19, 23]


TOL_MODEL = 1e-2   # whole-model tol, see header (single-layer tol stays 2e-3)


TOL_SINGLE = 2e-3
