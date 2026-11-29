"""probe_590.py -- RX 590 Python 探索最小探针 (2026-11-26)

只做侦察, 不加载模型、不下载、不写 C:。
用 llm-info-geometry 的 .venv Python 跑:
  F:\\Dev\\llm-info-geometry\\.venv\\Scripts\\python.exe F:\\Dev\\rx590-py-explore\\probe_590.py

验证项:
  0. Python 版本 / 解释器路径
  1. 关键包是否存在: torch / transformers / numpy / scipy / sklearn /
     datasets / onnxruntime / torch_directml / llama_cpp
  2. torch + CUDA: 能看到几块卡、是不是只有 P100
  3. numpy DMD smoke: 假数据跑一次 SVD + 求特征值, 证明 CPU 后处理通路
  4. 关键文件是否存在: GGUF / 0.8B HF 目录 / llama.dll / ggml-vulkan.dll /
     hidden-dump.exe / llama-server.exe / DirectML nupkg
  5. ctypes 直调 llama.dll: CDLL 加载 + llama_version() + 关键 C API
     符号是否存在 + ggml-vulkan.dll / ggml-base.dll 能否单独 load
     (不调 llama_backend_init, 更不加载模型)
  6. vulkaninfo --summary: 枚举 Vulkan 设备
  7. hidden-dump.exe --help: 不加载模型, 只看 usage
"""

import ctypes
import importlib
import importlib.util
import os
import subprocess
import sys

BIN = r"O:\llama.cpp\build\bin"
GGUF = r"F:\Dev\llm-info-geometry\models\Qwen3.5-0.8B-GGUF\Qwen3.5-0.8B-BF16.gguf"


def section(title):
    print("\n== %s ==" % title)


section("0. Python")
print("version:", sys.version.replace("\n", " "))
print("executable:", sys.executable)

section("1. 包 (find_spec + import)")
for pkg in ("torch", "transformers", "numpy", "scipy", "sklearn", "datasets",
            "onnxruntime", "torch_directml", "llama_cpp"):
    spec = importlib.util.find_spec(pkg)
    if spec is None:
        print("  %-16s MISSING" % pkg)
        continue
    try:
        mod = importlib.import_module(pkg)
        print("  %-16s FOUND version=%s" % (pkg, getattr(mod, "__version__", "?")))
    except Exception as e:  # noqa: BLE001
        print("  %-16s FOUND 但 import 失败: %r" % (pkg, e))

section("2. torch / CUDA")
try:
    import torch
    print("torch:", torch.__version__, "| CUDA build:", torch.version.cuda)
    print("cuda.is_available():", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device_count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print("  cuda:%d %s cap=%s" % (
                i, torch.cuda.get_device_name(i),
                torch.cuda.get_device_capability(i)))
        print("arch_list:", torch.cuda.get_arch_list())
    print("cpu threads:", torch.get_num_threads())
except Exception as e:  # noqa: BLE001
    print("torch 失败:", repr(e))

section("3. numpy DMD smoke (假数据, CPU)")
import numpy as np  # noqa: E402

print("numpy:", np.__version__)
rng = np.random.default_rng(0)
X = rng.standard_normal((64, 12))  # [d, M] 快照, 假数据
U, S, Vt = np.linalg.svd(X[:, :-1], full_matrices=False)
K = (U.T @ X[:, 1:] @ Vt.T) * (1.0 / S)[None, :]
eigs = np.linalg.eigvals(K)
print("fake DMD: n_snapshots=%d max|lambda|=%.4f (numpy SVD/eig 在 CPU 上可用)"
      % (X.shape[1], float(np.abs(eigs).max())))

section("4. 关键文件")
for p in (GGUF,
          r"F:\Dev\llm-info-geometry\models\Qwen3.5-0.8B",
          BIN + r"\llama.dll",
          BIN + r"\ggml-vulkan.dll",
          BIN + r"\ggml.dll",
          BIN + r"\ggml-base.dll",
          BIN + r"\hidden-dump.exe",
          BIN + r"\llama-server.exe",
          r"F:\Dev\computer-use\llama-b10868-bin-win-vulkan-x64\llama-server.exe",
          r"F:\Dev\computer-use\llama-b10868-bin-win-vulkan-x64\llama-cli.exe",
          r"F:\Dev\microsoft.ai.directml.1.12.1.nupkg"):
    ok = os.path.exists(p)
    print("  %-8s %s%s" % ("EXISTS" if ok else "MISSING", p,
                            (" (%d bytes)" % os.path.getsize(p)) if ok else ""))

section("5. ctypes 直调 llama.dll (不加载模型)")
try:
    os.add_dll_directory(BIN)
    print("add_dll_directory(%s): OK" % BIN)
except Exception as e:  # noqa: BLE001
    print("add_dll_directory 失败:", repr(e))
try:
    llama = ctypes.CDLL(os.path.join(BIN, "llama.dll"))
    print("CDLL llama.dll: OK (应连带拉起 ggml.dll -> ggml-vulkan.dll)")
    llama.llama_version.restype = ctypes.c_char_p
    llama.llama_version.argtypes = []
    print("llama_version():", llama.llama_version().decode())
    for sym in ("llama_backend_init", "llama_model_load_from_file",
                "llama_new_context_with_model", "llama_context_default_params",
                "llama_model_default_params", "llama_decode",
                "llama_batch_get_one", "llama_get_logits",
                "llama_get_embeddings", "llama_model_n_layer",
                "llama_model_n_embd", "llama_tokenize",
                "llama_supports_gpu_offload"):
        print("  hasattr %-32s %s" % (sym, hasattr(llama, sym)))
    try:
        gvk = ctypes.CDLL(os.path.join(BIN, "ggml-vulkan.dll"))
        print("CDLL ggml-vulkan.dll: OK")
        del gvk
    except Exception as e:  # noqa: BLE001
        print("CDLL ggml-vulkan.dll 失败:", repr(e))
    try:
        gbase = ctypes.CDLL(os.path.join(BIN, "ggml-base.dll"))
        print("CDLL ggml-base.dll: OK; hasattr ggml_backend_tensor_get:",
              hasattr(gbase, "ggml_backend_tensor_get"))
        del gbase
    except Exception as e:  # noqa: BLE001
        print("CDLL ggml-base.dll 失败:", repr(e))
    del llama
except Exception as e:  # noqa: BLE001
    print("CDLL llama.dll 失败:", repr(e))

section("6. vulkaninfo --summary")
try:
    out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True,
                         text=True, timeout=60, errors="replace")
    shown = 0
    for line in (out.stdout + out.stderr).splitlines():
        s = line.strip()
        if any(k in s for k in ("Vulkan Instance", "GPU0", "deviceName",
                                "deviceID", "driverVersion", "apiVersion",
                                "deviceType")):
            print("  " + s)
            shown += 1
    if shown == 0:
        print("  (未筛到设备行, 原始输出前 5 行:)")
        for line in (out.stdout + out.stderr).splitlines()[:5]:
            print("  " + line)
except Exception as e:  # noqa: BLE001
    print("vulkaninfo 失败:", repr(e))

section("7. hidden-dump.exe --help (不加载模型)")
try:
    out = subprocess.run([BIN + r"\hidden-dump.exe", "--help"],
                         capture_output=True, text=True, timeout=60,
                         errors="replace", cwd=BIN)
    print("returncode:", out.returncode)
    for line in ((out.stdout or "") + (out.stderr or "")).splitlines()[:12]:
        print("  " + line)
except Exception as e:  # noqa: BLE001
    print("hidden-dump --help 失败:", repr(e))

print("\n== probe 完成 ==")
