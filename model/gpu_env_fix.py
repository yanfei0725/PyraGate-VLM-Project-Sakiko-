#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ROCm 环境修复：选对 GPU + 禁用坏掉的 SDPA 后端（2026-12-03）。

背景（实测）：
- torch 2.14.0+rocm10.2 装完后，device 0 = 核显 gfx1036 (12 GiB)，
  device 1 = RX 7900 XT gfx1100 (19.98 GiB)。默认 device 0 上任何 kernel
  都报 hipErrorInvalidKernelFile。
- 在 device 1 上，普通 kernel 与 SDPA MATH 后端正常，但 FLASH_ATTENTION
  和 EFFICIENT_ATTENTION 后端报 hipErrorInvalidImage。

因此分两步：
1. 入口脚本必须在 import torch 之前设置 HIP_VISIBLE_DEVICES 隐藏核显；
2. 本模块在可见设备里选显存最大的卡，并全局禁用 flash/efficient SDPA，强制 MATH。

用法：在 import torch 之后、任何 GPU 操作之前调用一次：
    from gpu_env_fix import apply_gpu_env_fix
    info = apply_gpu_env_fix()
"""
from __future__ import annotations

import os

import torch


_APPLIED = False
_INFO: dict = {}


def apply_gpu_env_fix(verbose: bool = True) -> dict:
    """幂等：选独显 + 禁用坏 SDPA 后端。返回诊断信息字典。"""
    global _APPLIED, _INFO
    if _APPLIED:
        return dict(_INFO)

    info: dict = {"applied": True, "devices": []}
    if not torch.cuda.is_available():
        info["cuda_available"] = False
        _INFO, _APPLIED = info, True
        return dict(info)

    n = torch.cuda.device_count()
    for i in range(n):
        try:
            p = torch.cuda.get_device_properties(i)
            info["devices"].append({
                "index": i,
                "name": p.name,
                "total_gib": round(p.total_memory / 2 ** 30, 2),
                "gcn": str(getattr(p, "gcnArchName", "")),
            })
        except Exception as e:
            info["devices"].append({"index": i, "error": str(e)[:80]})

    # 1) 选显存最大的卡（独显）。核显通常显存小得多。
    target = 0
    if len(info["devices"]) > 1:
        valid = [d for d in info["devices"] if "total_gib" in d]
        if valid:
            target = max(valid, key=lambda d: d["total_gib"])["index"]
    # HIP_VISIBLE_DEVICES 已把物理卡重编号为可见 device 0；此时不能再拿
    # PYRAGATE_CUDA_DEVICE 当可见索引覆盖，否则会指向不存在的 device 1。
    env_override = os.environ.get("PYRAGATE_CUDA_DEVICE")
    if env_override is not None and not os.environ.get("HIP_VISIBLE_DEVICES"):
        target = int(env_override)
    info["hidden_iGPU"] = os.environ.get("HIP_VISIBLE_DEVICES", "")
    torch.cuda.set_device(target)
    info["selected_device"] = target
    info["selected_name"] = torch.cuda.get_device_name(target)
    free, total = torch.cuda.mem_get_info(target)
    info["free_gib"] = round(free / 2 ** 30, 2)
    info["total_gib"] = round(total / 2 ** 30, 2)

    # 2) 禁用坏掉的 SDPA 后端，强制 MATH。
    prev = {
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math": torch.backends.cuda.math_sdp_enabled(),
    }
    info["previous_backends"] = prev
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    info["current_backends"] = {
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math": torch.backends.cuda.math_sdp_enabled(),
    }

    if verbose:
        print(f"[gpu-env] device={target} {info['selected_name']} "
              f"free {info['free_gib']}/{info['total_gib']} GiB", flush=True)
        print(f"[gpu-env] SDPA 后端: flash={prev['flash']}->{info['current_backends']['flash']} "
              f"efficient={prev['mem_efficient']}->{info['current_backends']['mem_efficient']} "
              f"math={prev['math']}->{info['current_backends']['math']} "
              f"(hipErrorInvalidImage 规避)", flush=True)
        if info.get("hidden_iGPU"):
            print(f"[gpu-env] 已隐藏核显：HIP_VISIBLE_DEVICES="
                  f"{info['hidden_iGPU']}（可见 device 0 即独显）", flush=True)
        elif target != 0:
            print(f"[gpu-env] 已避开 device 0（核显），改用 device {target}", flush=True)

    _INFO, _APPLIED = info, True
    return dict(info)


if __name__ == "__main__":
    apply_gpu_env_fix()
