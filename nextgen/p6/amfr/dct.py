"""正交 DCT-II / III（J19 已将 FFT 残差替换为 1D DCT-II）。

无 FFT 调用：用正交矩阵直接 matmul，适合小 N（如频带描述子）。
大尺寸频域请走 f-loss 的 per-frame 2D FFT，口径不能混。
"""

from __future__ import annotations

import math
import torch


def _dct_matrix(n: int, device, dtype) -> torch.Tensor:
    i = torch.arange(n, device=device, dtype=torch.float64)
    k = torch.arange(n, device=device, dtype=torch.float64)
    m = torch.cos(math.pi * (i[:, None] + 0.5) * k[None, :] / n)
    m[:, 0] *= 1.0 / math.sqrt(2.0)
    return (m * math.sqrt(2.0 / n)).to(dtype)


def dct_1d(x: torch.Tensor) -> torch.Tensor:
    """x: [..., N] -> [..., N]"""
    n = x.shape[-1]
    m = _dct_matrix(n, x.device, x.dtype)
    return torch.matmul(x, m.transpose(0, 1))


def idct_1d(x: torch.Tensor) -> torch.Tensor:
    return torch.matmul(x, _dct_matrix(x.shape[-1], x.device, x.dtype))


def dct_2d(x: torch.Tensor) -> torch.Tensor:
    """x: [..., H, W] -> [..., H, W]"""
    return dct_1d(dct_1d(x).transpose(-1, -2)).transpose(-1, -2)


def idct_2d(x: torch.Tensor) -> torch.Tensor:
    return idct_1d(idct_1d(x).transpose(-1, -2)).transpose(-1, -2)
