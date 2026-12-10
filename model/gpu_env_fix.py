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
2. 本模块在可见设备里选显存最大的卡，并配置 SDPA 后端。

2026-12-04 更新：已补齐与 torch 内置 aotriton_v2.dll 配对的
aotriton.images gfx1100 kernel（0.14.2b），flash/efficient 实测可用。
设置 PYRAGATE_SDPA_FLASH=0 可退回 MATH，保证历史实验可比。

2026-12-08 平台感知修复：上面这条结论只在 **Windows**（aotriton_v2.dll）
验证过。WSL/Linux 的 ROCm pip wheel 里 torch 自带 SDPA flash/efficient
后端在 gfx1100 上仍抛 `hipErrorInvalidImage`（实测 1x8x256x64 bf16，
FLASH/EFFICIENT 全失败，只有 MATH 可用）。因此默认值改为按平台：
  - Windows(nt)：flash 默认 ON（保持 step2200 起的历史配方与性能收益）
  - WSL/Linux(posix)：flash 默认 OFF，走 MATH 安全路径
显式 PYRAGATE_SDPA_FLASH=1/0 两个方向都可覆盖，双向可回滚。
启动日志打印实际值与原因，不允许静默降级。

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

    # 2) SDPA 后端选择。
    # 2026-12-03：原补丁无条件关掉 flash/efficient，因为当时缺
    # aotriton.images gfx1100 kernel，flash 会抛 hipErrorInvalidImage。
    # 2026-12-04：已补 0.14.2b images（与 torch 内置 aotriton_v2.dll 配对
    # 成功），flash/efficient 实测可用，单层 fwd+bwd 比 MATH 快 1.98~3.07x。
    # 端到端 40 步：MATH 9.54s/step -> flash 7.68s/step（-19.5%，省 0.57GB），
    # 故默认打开 flash；PYRAGATE_SDPA_FLASH=0 可退回 MATH 复现历史实验。
    # 默认按平台：Windows 已验证 aotriton_v2.dll + gfx1100 images 可用；
    # WSL/Linux 的 ROCm wheel 实测 flash/efficient kernel image 无效。
    # 显式 env 覆盖优先级最高，两个方向都可回滚。
    _flash_env = os.environ.get("PYRAGATE_SDPA_FLASH")
    if _flash_env is None:
        _use_flash = (os.name == "nt")
        _flash_reason = ("platform_default_windows_aotriton_verified" if _use_flash
                         else "platform_default_wsl_rocm_hip_image_invalid")
    else:
        _use_flash = str(_flash_env).strip().lower() in ("1", "true", "yes")
        _flash_reason = "explicit_PYRAGATE_SDPA_FLASH"
    info["spda_flash_requested"] = _use_flash
    info["spda_flash_reason"] = _flash_reason
    prev = {
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math": torch.backends.cuda.math_sdp_enabled(),
    }
    info["previous_backends"] = prev
    torch.backends.cuda.enable_flash_sdp(_use_flash)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    info["current_backends"] = {
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math": torch.backends.cuda.math_sdp_enabled(),
    }

    # 3) BLAS 后端：hipBLASLt 默认开（2026-12-08 WSL 实测 1024x4096x2048 bf16
    #    cublas 0.289ms -> hipblaslt 0.258ms，约 11% 收益；torch 会打印
    #    "unsupported architecture, overriding to hipblas" 警告但实测生效）。
    #    回滚：PYRAGATE_HIPBLASLT=0。set 失败不致命，只记 status。
    _blas_env = os.environ.get("PYRAGATE_HIPBLASLT")
    _use_hipblaslt = (str(_blas_env).strip().lower() not in ("0", "false", "no")
                      if _blas_env is not None else True)
    info["hipblaslt_requested"] = _use_hipblaslt
    _blas_status = "disabled_by_env"
    if _use_hipblaslt and hasattr(torch.backends.cuda, "preferred_blas_library"):
        try:
            torch.backends.cuda.preferred_blas_library("hipblaslt")
            _blas_status = "hipblaslt_selected"
        except Exception as _be:
            _blas_status = "set_failed_" + type(_be).__name__
    info["hipblaslt_status"] = _blas_status
    try:
        info["blas_current"] = str(torch.backends.cuda.preferred_blas_library())
    except Exception:
        info["blas_current"] = "unknown"

    # 4) CK GEMM 状态（2026-12-08 只读画像，不改判据）：
    #    gfx1100 上 libtorch_hip.so 内有 CK kernel，底层 aten::_grouped_mm 可直接跑通，
    #    但 preferred_blas_library("ck") 的架构判据在 C++ .so 内写死拒绝 gfx1100，
    #    Python 层无法覆盖。三轮稳定 A/B：CK grouped 与 cublas/hipblaslt 基本持平，
    #    无稳定收益。故只报告状态，不强行启用。
    _ck_available = False
    if hasattr(torch.backends.cuda, "is_ck_sdpa_available"):
        try:
            _ck_available = bool(torch.backends.cuda.is_ck_sdpa_available())
        except Exception:
            pass
    info["ck_sdpa_available"] = _ck_available

    if verbose:
        print(f"[gpu-env] device={target} {info['selected_name']} "
              f"free {info['free_gib']}/{info['total_gib']} GiB", flush=True)
        _why = ("AOTriton flash enabled (%s)" % _flash_reason if _use_flash
                else "MATH fallback (%s)" % _flash_reason)
        print(f"[gpu-env] SDPA 后端: flash={prev['flash']}->{info['current_backends']['flash']} "
              f"efficient={prev['mem_efficient']}->{info['current_backends']['mem_efficient']} "
              f"math={prev['math']}->{info['current_backends']['math']} "
              f"({_why})", flush=True)
        print(f"[gpu-env] BLAS: hipblaslt={_blas_status} current={info['blas_current']} "
              f"(回滚 PYRAGATE_HIPBLASLT=0)", flush=True)
        if info.get("hidden_iGPU"):
            print(f"[gpu-env] 已隐藏核显：HIP_VISIBLE_DEVICES="
                  f"{info['hidden_iGPU']}（可见 device 0 即独显）", flush=True)
        elif target != 0:
            print(f"[gpu-env] 已避开 device 0（核显），改用 device {target}", flush=True)

    _INFO, _APPLIED = info, True
    return dict(info)


if __name__ == "__main__":
    apply_gpu_env_fix()
