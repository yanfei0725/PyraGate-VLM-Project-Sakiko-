# -*- coding: utf-8 -*-
"""BDLR (BlockDiagLowRankLinear) C++/HIP 融合后端。

用 `z = xf @ V`（单次 bf16 GEMM） + `bdlr_fused_out_kernel` 替代原版
`einsum + 2×mm` 的 yb/ylr 两个全尺寸中间张量。opt-in。
"""
from __future__ import annotations
import ctypes
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
import sys
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import adaln_hip as _B

_MOD = None


class _BdlrArgs(ctypes.Structure):
    _fields_ = [("X", ctypes.c_void_p), ("B", ctypes.c_void_p),
                ("Z", ctypes.c_void_p), ("U", ctypes.c_void_p),
                ("Out", ctypes.c_void_p),
                ("M", ctypes.c_int), ("nb", ctypes.c_int),
                ("D", ctypes.c_int), ("r", ctypes.c_int)]


def _load():
    global _MOD
    if _MOD is None:
        import sageattention.rocm.native.sage as _S
        dev = torch.cuda.current_device()
        arch = _S._device_arch(dev)
        code, _ = _B._build.code_object(
            "bdlr_fused.hip", ["hip_prelude.h"], arch,
            ["-O3", "-std=c++17"], "BDLR fused HIP kernel",
            source_dir=str(HERE / "src"))
        _MOD = _B._hip.Module(code, dev)
    return _MOD


def forward(x: torch.Tensor, B: torch.Tensor, U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """与 sxplcore_rational.BlockDiagLowRankLinear.forward 等价。"""
    lead = x.shape[:-1]
    D, nb, r = B.shape[0] * B.shape[1], B.shape[0], U.shape[1]
    bs = B.shape[1]
    assert bs == 128 and r == 64 and D == 3072 and nb == 24
    xf = x.reshape(-1, D).contiguous()
    M = xf.shape[0]
    z = (xf @ V.to(xf.dtype)).contiguous()  # [M, r] bf16
    out = torch.empty_like(xf)
    a = _BdlrArgs(xf.data_ptr(), B.contiguous().data_ptr(), z.data_ptr(),
                  U.contiguous().data_ptr(), out.data_ptr(), M, nb, D, r)
    _load().launch("bdlr_fused_out_kernel", (nb * M, 1, 1), 128, (a,))
    return out.reshape(*lead, D)
