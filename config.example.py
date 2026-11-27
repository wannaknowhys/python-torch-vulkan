"""Local paths for python-torch-vulkan -- TEMPLATE.

Copy this file to config.py and fill in the paths for your machine.
config.py is git-ignored (see .gitignore); this template is committed.
Every script does `import config` and reads its paths from here.
"""
from pathlib import Path

# Repo root (this file's directory). Normally leave as-is.
WORK_DIR = Path(__file__).resolve().parent

# Parent project root (llm-info-geometry): model weights, task list,
# step3-budget-forcing.py and step6 history live under it.
LLM_INFO_GEOMETRY_DIR = Path("<path-to-llm-info-geometry>")

# Qwen3.5-0.8B safetensors directory (Hugging Face Qwen/Qwen3.5-0.8B).
MODEL_DIR = LLM_INFO_GEOMETRY_DIR / "models" / "Qwen3.5-0.8B"

# Optional GGUF copy of the same model (probe_590.py existence check only).
MODEL_GGUF = LLM_INFO_GEOMETRY_DIR / "models" / "Qwen3.5-0.8B-GGUF" / "Qwen3.5-0.8B-BF16.gguf"

# Python interpreter that has torch / transformers / numpy / safetensors.
# Usually the llm-info-geometry venv python.
VENV_PYTHON = LLM_INFO_GEOMETRY_DIR / ".venv" / "Scripts" / "python.exe"

# Directory holding the llama.cpp build outputs (ggml-base.dll, ggml-vulkan.dll).
# Build llama.cpp with -DGGML_VULKAN=ON (tested commit f280b2698).
GGML_BIN_DIR = Path("<path-to-llama.cpp-build-bin>")

# llama.cpp source tree matching GGML_BIN_DIR (docs cite llama.cpp/src/... paths
# against it; no script reads it).
LLAMA_CPP_DIR = Path("<path-to-llama.cpp>")

# Optional prebuilt llama.cpp bundle (probe_590.py existence check only).
LLAMA_PREBUILT_DIR = Path("<path-to-llama.cpp-prebuilt-bundle>")

# Optional DirectML installer package (probe_590.py existence check only).
DIRECTML_NUPKG = Path("<path-to-microsoft.ai.directml.nupkg>")

# LiveCodeBench task list used by the Step 3 scripts.
TASKS_JSON = LLM_INFO_GEOMETRY_DIR / "livecodebench" / "tasks-100.json"

# Scoring / budget-forcing helpers from the parent project (NOT in this repo).
# Used by step3-golden-decode-vk.py and openai-template-baseline.py.
STEP3_BF = LLM_INFO_GEOMETRY_DIR / "step3-budget-forcing.py"

# Step6 P100 history used by compare_step3.py in "raw" mode (optional).
STEP6_HISTORY_NPZ = Path("<path-to-step6-history>/abc390_b.npz")
STEP6_HISTORY_TXT = LLM_INFO_GEOMETRY_DIR / "runs" / "step6-Qwen3.5-0.8B-raw30" / "abc390_b.txt"
