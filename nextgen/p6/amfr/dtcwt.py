"""方向与相位工具（AMFR 内部，文档第25轮 CDDWT / DACWS 的可用子集）。

诚实边界：
- 这不是完整的双树 DTCWT（需要 q-shift 双滤波器组，未实现）。
- 提供的是：可逆 4 方向分解（Haar 的 L/V/H/D 对应 0/90/45/135 度）+ 复数相位差工具。
- 完整 CDDWT/DTCWT 仍为候选，未训练、未 A/B；不得宣称已实现标准 DTCWT。

文档硬约束：
- 相位用 `angle(z_{t+1} * conj(z_t))`，带运动/遮挡可靠性；
- 不对相位角直接普通 L2；高频能量 != 画质。
"""
from __future__ import annotations

import torch

from .lwt import lwt2, ilwt2


def directional_decompose(x: torch.Tensor):
    """4 方向可逆分解：L(低频)/V(垂直)/H(水平)/D(对角)。

    返回 (ll, lh, hl, hh, meta)，meta 记录原始尺寸以便逆变换。
    """
    ll, lh, hl, hh = lwt2(x)
    return ll, lh, hl, hh, (x.shape[-2], x.shape[-1])


def directional_reconstruct(ll, lh, hl, hh, meta) -> torch.Tensor:
    oh, ow = meta
    return ilwt2(ll, lh, hl, hh, orig_h=oh, orig_w=ow)


def magnitude_phase(z: torch.Tensor):
    """复数张量 -> (幅度, 相位)。z 为 complex。"""
    return z.abs(), torch.angle(z)


def phase_difference(z_prev: torch.Tensor, z_next: torch.Tensor,
                     reliability: torch.Tensor | None = None) -> torch.Tensor:
    """帧间相位变化 Δφ = angle(z_next * conj(z_prev))，可选可靠性门控。

    不做普通 L2；返回带符号相位差，调用方应用 `1-cos(Δφ)` 或可靠性加权。
    """
    dphi = torch.angle(z_next * torch.conj(z_prev))
    if reliability is not None:
        dphi = dphi * reliability.clamp(0.0, 1.0)
    return dphi


def phase_consistency_loss(z_prev: torch.Tensor, z_next: torch.Tensor,
                           reliability: torch.Tensor | None = None) -> torch.Tensor:
    """相位一致性：用 1-cos(Δφ) 作为有界误差，不用对角度直接 L2。"""
    dphi = phase_difference(z_prev, z_next, reliability)
    return (1.0 - torch.cos(dphi)).mean()


def to_complex(real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
    """实部/虚部 -> 复数张量。"""
    return torch.complex(real.float(), imag.float()).to(real.dtype if real.is_complex() else torch.complex64)
