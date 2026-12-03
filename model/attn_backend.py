"""FlashAttention-2 后端适配层（PyraGate 3D U-DiT；文件名/类名为历史兼容）。

设计约束
--------
1. 用户的红线和上一轮一致：本轮只做纯 CPU 自检，不碰显卡。
2. 真正的 FlashAttention-2 kernel 是 CUDA/ROCm-only，且只吃 fp16/bf16；
   CPU 上不可能"跑真 FA2"。所以这里做的是**显式后端选择与降级链**，
   不把 CPU 上的 math/SDPA 伪装成 FA2。
3. 教师 Wan2.2 的 attention.py 优先 flash_attn_interface(FA3) →
   flash_attn(FA2) → 断言。本机两者都没装，但 torch 2.9.1+rocm7.2.1
   自带 SDPA 的 FLASH_ATTENTION backend（flash_sdp_enabled=True）。
   因此 "flash2" 的实际落地优先级为：
       flash_attn 包 (真 FA2) > SDPA FLASH_ATTENTION > SDPA > math
   在 CPU 上自动降到 math，数值与参考实现对齐（自检验证）。

对外 API
--------
- backend_diagnose(): 环境探测字典（供日志/自检用，不分配 GPU 张量）
- resolve_backend(requested, q=None): (actual, reason)
- attention(q, k, v, is_causal=False, backend="auto", with_info=False):
  q/k/v 形状 [B, H, N, D]，返回 [B, H, N, D]
"""
from __future__ import annotations

import functools
import os
import warnings

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _HAS_SDPA_KERNEL = True
except Exception:                                    # pragma: no cover - 老版本 torch
    SDPBackend = None
    sdpa_kernel = None
    _HAS_SDPA_KERNEL = False

_HALF_DTYPES = (torch.float16, torch.bfloat16)
_WARNED: set = set()


@functools.lru_cache(maxsize=1)
def sageattn_available() -> bool:
    """ROCm 版 SageAttention（8-bit attention）是否可导入。默认启用，可用 SAKIKO_SAGEATTN=0 关闭。"""
    if str(os.environ.get("SAKIKO_SAGEATTN", "1")).lower() in ("0", "false", "no"):
        return False
    try:
        from sageattention.rocm import sageattn_rocm  # noqa: F401
        return callable(sageattn_rocm)
    except Exception:
        try:
            import sageattention                   # noqa: F401
            return callable(getattr(sageattention, "sageattn", None))
        except Exception:
            return False


@functools.lru_cache(maxsize=1)
def flash2_package_version():
    """flash_attn 包是否可 import。

    注意：本机这个包存在，但 ``flash_attn_2_cuda`` 原生 ROCm/HIP 扩展缺失，
    调用会落入极慢的 Triton Python 实现。因此“可 import”绝不能当作 FA2 可用。
    """
    try:
        import flash_attn                            # noqa: F401
        return str(getattr(flash_attn, "__version__", "unknown"))
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def flash2_native_kernel_available():
    """只有原生 CUDA/HIP 扩展存在时才允许走 flash_attn 包路径。"""
    if flash2_package_version() is None:
        return False
    try:
        import flash_attn_2_cuda                     # noqa: F401
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def flash3_package_version():
    """flash_attn_interface 包是否可 import（教师 Wan2.2 里的 FA3 优先项）。"""
    try:
        import flash_attn_interface                  # noqa: F401
        return "present"
    except Exception:
        return None


def backend_diagnose() -> dict:
    """只读环境画像。注意：不创建 CUDA 张量、不占显存。"""
    return {
        "torch": torch.__version__,
        "flash_attn_pkg": flash2_package_version(),
        "flash_attn_native_kernel": flash2_native_kernel_available(),
        "flash_attn_interface_pkg": flash3_package_version(),
        "sdpa_kernel_api": _HAS_SDPA_KERNEL,
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
        "cuda_visible": bool(torch.cuda.is_available()),
    }


def resolve_backend(requested: str, q: torch.Tensor = None):
    """把用户请求解析成 (actual, reason)。

    requested: "flash2" | "auto" | "sdpa" | "math"
    actual:    "fa2_package" | "sdpa_flash" | "sdpa" | "math"
    """
    if requested not in ("flash2", "auto", "sdpa", "math"):
        raise ValueError(f"未知注意力后端: {requested}")

    if requested in ("sdpa", "math"):
        return requested, f"explicit_{requested}"

    device_type = q.device.type if q is not None else (
        "cuda" if torch.cuda.is_available() else "cpu")
    dtype = q.dtype if q is not None else torch.bfloat16

    if device_type != "cuda":
        return "math", "cpu_fallback_no_gpu_kernel"
    if dtype not in _HALF_DTYPES:
        return "math", "flash2_requires_fp16_or_bf16"

    if flash2_native_kernel_available():
        return "fa2_package", "native_flash_attn_kernel"
    allow_triton = str(os.environ.get("PYRAGATE_ALLOW_TRITON_FLASH_ATTN", "0")).lower()
    if flash2_package_version() is not None and allow_triton in ("1", "true", "yes"):
        return "fa2_package", "python_triton_fallback_explicitly_allowed"
    if _HAS_SDPA_KERNEL and torch.backends.cuda.flash_sdp_enabled():
        reason = ("flash_attn_pkg_without_native_kernel_skipped"
                  if flash2_package_version() is not None else "torch_sdpa_flash_backend")
        return "sdpa_flash", reason
    return "sdpa", "flash2_backend_unavailable_use_sdpa"


def _warn_once(actual: str, reason: str, requested: str):
    key = (requested, actual, reason)
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(
        f"[attn_backend] 请求 '{requested}' 实际使用 '{actual}' ({reason})；"
        "真 FA2 kernel 仅 CUDA/ROCm + fp16/bf16 可用。",
        RuntimeWarning, stacklevel=3,
    )


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              is_causal: bool = False, backend: str = "auto",
              softmax_scale=None, with_info: bool = False):
    """统一注意力入口。q/k/v: [B, H, N, D] -> [B, H, N, D]。"""
    # 2026-12-03：ROCm 上优先走 SageAttention-ROCm 的 8-bit attention。
    # 它直接吃 [B,H,N,D]，与 SDPA 同布局；失败时自动回落到原后端链。
    if (sageattn_available() and q.is_cuda and q.dtype in _HALF_DTYPES):
        try:
            # 优先 ROCm 原生 HIP kernel；通用 Triton 路径在本机 Triton 编译器上
            # 会报 PassManager::run failed，不能作为主路径。
            try:
                from sageattention.rocm import sageattn_rocm as _sage_fn
            except Exception:
                import sageattention as _sage_mod
                _sage_fn = _sage_mod.sageattn
            y = _sage_fn(
                q, k, v, tensor_layout="HND", is_causal=is_causal,
                sm_scale=softmax_scale)
            if with_info:
                return y, {"requested": backend, "actual": "sageattn_rocm",
                           "reason": "8bit_attention_dropin"}
            return y
        except Exception as _sage_exc:
            _warn_once("sdpa", f"sageattn_fallback: {str(_sage_exc)[:160]}", backend)
    actual, reason = resolve_backend(backend, q)
    if backend == "flash2":
        _warn_once(actual, reason, backend)

    if actual == "fa2_package":
        import flash_attn
        q2 = q.transpose(1, 2).contiguous()
        k2 = k.transpose(1, 2).contiguous()
        v2 = v.transpose(1, 2).contiguous()
        y = flash_attn.flash_attn_func(
            q2, k2, v2, dropout_p=0.0,
            softmax_scale=softmax_scale, causal=is_causal)
        y = y.transpose(1, 2).contiguous()
    elif actual == "sdpa_flash":
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                y = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)
        except RuntimeError as exc:                 # 驱动/硬件不支持时降级
            _warn_once("sdpa", f"sdpa_flash_runtime_fallback: {exc}"[:160], backend)
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)
            actual, reason = "sdpa", "sdpa_flash_runtime_fallback"
    elif actual == "sdpa":
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)
    else:                                            # math：显式强制，便于数值对齐
        if _HAS_SDPA_KERNEL:
            with sdpa_kernel(SDPBackend.MATH):
                y = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)
        else:                                        # pragma: no cover
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)

    if with_info:
        return y, {"requested": backend, "actual": actual, "reason": reason}
    return y
