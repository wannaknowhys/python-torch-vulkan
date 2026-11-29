# vram-arena-probe.py -- single-allocation VRAM probe for the RX 590 (Vulkan).
#
# Purpose: measure the maximum SINGLE tensor allocation that the ggml Vulkan
# backend will grant on the RX 590, with GGML_VK_FORCE_MAX_BUFFER_SIZE raised
# to 4095 MiB. This answers the arena-design question: can one long-lived
# worker hold one backend + one buffer sized for max Tmax?
#
# Method (mirrors backends/ggml_model.py bindings exactly; that module
# is imported, never edited):
#   * GgmlVk()               -- ggml_backend_vk_init(0)
#   * ggml_init(no_alloc)    -- host-side ctx for tensor metadata only
#   * ggml_new_tensor_1d(ctx, F32, target_bytes/4) -- ONE large tensor
#   * ggml_new_graph + ggml_build_forward_expand (same order as Graph.run)
#   * ggml_backend_alloc_ctx_tensors(ctx, backend) -- the allocation under test
#   * ggml_backend_buffer_free + ggml_free to release it
#   * free/total VRAM via ggml_backend_vk_get_device_memory before the
#     attempt, after the allocation, and after the free.
#
# Usage: python vram-arena-probe.py <target_bytes>
#   target_bytes = 0 means query-only: report free/total VRAM, allocate nothing.
#   target_bytes must be a multiple of 4 (F32 elements).
#
# Env: GGML_VK_FORCE_MAX_BUFFER_SIZE is set at the top of this file, BEFORE
# the backend is created (the backend reads it at init). Expected value:
# 4293918720 (4095 MiB = 4 GiB - 1 MiB; the single-tensor ceiling is 4 GiB-1).
#
# Exit code is always 0 unless the process itself dies (e.g. an uncaught C++
# exception thrown out of ggml_vk_create_buffer -- that is itself a result:
# record the exit code / stderr as the failure). Success/failure of the
# allocation is reported in the JSON printed to stdout.
#
# Caveat (recorded, not hidden): ggml_backend_alloc_ctx_tensors is the
# backend allocator entry point. A single tensor is allocated contiguously by
# it; the allocator splits across *tensors*, not within one tensor. So a
# success here means one tensor of this size got one backing allocation, up
# to the backend's max_buffer_size. What this does NOT prove is the raw
# Vulkan VkDeviceMemory granularity -- only the ggml-visible behaviour, which
# is what the arena design depends on.

import argparse
import ctypes
import importlib.util
import json
import os
import sys
import time

FORCE_MAX_BUFFER_SIZE = "4293918720"  # 4095 MiB; record the exact value used
os.environ["GGML_VK_FORCE_MAX_BUFFER_SIZE"] = FORCE_MAX_BUFFER_SIZE
# NOTE: set before the ggml-vulkan backend is created (read at init time).

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)  # python-torch-vulkan/
# full-model-vk.py moved to backends/ggml_model.py in Step 6 Phase 4;
# the probe imports that module (same GgmlVk bindings, same method).

GGML_F32 = 0
CTX_MEM_SIZE = 16 * 1024 * 1024  # host-side ctx metadata only (no_alloc=True)


def _load_full_model_vk():
    sys.path.insert(0, REPO_DIR)
    from backends import ggml_model as mod
    return mod


def _device_mem(vk):
    free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
    vk.vk.ggml_backend_vk_get_device_memory(
        0, ctypes.byref(free_b), ctypes.byref(total_b))
    return free_b.value, total_b.value


def main():
    ap = argparse.ArgumentParser(
        description="Single-allocation VRAM probe (RX 590 Vulkan).")
    ap.add_argument("target_bytes", type=int,
                    help="bytes to allocate as ONE F32 tensor (0 = query-only)")
    args = ap.parse_args()
    target = args.target_bytes

    result = {
        "target_bytes": target,
        "target_gib": target / 1073741824.0,
        "env_GGML_VK_FORCE_MAX_BUFFER_SIZE": os.environ.get(
            "GGML_VK_FORCE_MAX_BUFFER_SIZE"),
        "success": False,
        "error": None,
        "device": None,
        "ggml_version": None,
        "free_before_bytes": None,
        "total_bytes": None,
        "free_after_alloc_bytes": None,
        "free_after_free_bytes": None,
        "alloc_ms": None,
    }

    if target < 0 or target % 4 != 0:
        result["error"] = (
            f"target_bytes must be >= 0 and a multiple of 4, got {target}")
        print(json.dumps(result, indent=2))
        return 0

    fm = _load_full_model_vk()
    vk = fm.GgmlVk()
    result["device"] = vk.device_desc
    result["ggml_version"] = vk.ggml_version

    free_before, total = _device_mem(vk)
    result["free_before_bytes"] = free_before
    result["total_bytes"] = total
    print(f"[probe] device: {vk.device_desc} ggml={vk.ggml_version}", flush=True)
    print(f"[probe] env GGML_VK_FORCE_MAX_BUFFER_SIZE="
          f"{result['env_GGML_VK_FORCE_MAX_BUFFER_SIZE']}", flush=True)
    print(f"[probe] free_before={free_before} B "
          f"({free_before / 1048576.0:.1f} MiB) "
          f"total={total} B ({total / 1048576.0:.1f} MiB)", flush=True)
    if target == 0:
        result["success"] = True
        result["error"] = "query-only (no allocation attempted)"
        print(json.dumps(result, indent=2))
        return 0

    print(f"[probe] target={target} B ({target / 1073741824.0:.4f} GiB) "
          f"= {target // 4} F32 elements", flush=True)
    ctx = None
    buf = None
    try:
        ctx = vk.base.ggml_init(
            fm.GgmlInitParams(CTX_MEM_SIZE, None, True))
        if not ctx:
            raise RuntimeError("ggml_init returned NULL")
        tensor = vk.base.ggml_new_tensor_1d(ctx, GGML_F32, target // 4)
        if not tensor:
            raise RuntimeError("ggml_new_tensor_1d returned NULL")
        graph = vk.base.ggml_new_graph(ctx)
        vk.base.ggml_build_forward_expand(graph, tensor)
        t0 = time.perf_counter()
        buf = vk.base.ggml_backend_alloc_ctx_tensors(ctx, vk.backend)
        result["alloc_ms"] = (time.perf_counter() - t0) * 1e3
        if not buf:
            raise RuntimeError(
                "ggml_backend_alloc_ctx_tensors returned NULL")
        free_after, _ = _device_mem(vk)
        result["free_after_alloc_bytes"] = free_after
        print(f"[probe] ALLOC OK in {result['alloc_ms']:.1f} ms; "
              f"free_after_alloc={free_after} B "
              f"({free_after / 1048576.0:.1f} MiB); "
              f"consumed={free_before - free_after} B", flush=True)
        result["success"] = True
    except Exception as e:  # noqa: BLE001 -- report, do not crash the driver
        result["success"] = False
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[probe] ALLOC FAILED: {result['error']}", flush=True)
        try:
            free_now, _ = _device_mem(vk)
            result["free_after_alloc_bytes"] = free_now
            print(f"[probe] free_after_failed_attempt={free_now} B "
                  f"({free_now / 1048576.0:.1f} MiB)", flush=True)
        except Exception as e2:  # noqa: BLE001
            print(f"[probe] could not re-query VRAM: {e2}", flush=True)
    finally:
        try:
            if buf and vk._buffer_free is not None:
                vk._buffer_free(buf)
                buf = None
        except Exception as e:  # noqa: BLE001
            print(f"[probe] buffer_free failed: {e}", flush=True)
        try:
            if ctx:
                vk.base.ggml_free(ctx)
                ctx = None
        except Exception as e:  # noqa: BLE001
            print(f"[probe] ggml_free failed: {e}", flush=True)
        try:
            free_after_free, _ = _device_mem(vk)
            result["free_after_free_bytes"] = free_after_free
            print(f"[probe] free_after_free={free_after_free} B "
                  f"({free_after_free / 1048576.0:.1f} MiB)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[probe] could not query VRAM after free: {e}", flush=True)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
