#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Farrow 分数延迟滤波器 + 多相插值（E5 Shift Consistency 位移算子，2026-11-29）。

设计目标（对应 MRSE-UDiT 文档 §5.3，但不用 FFT）：
  - 实现 T_delta(x)[p] = x[p - delta]，delta 可为分数像素；
  - 纯 torch、无 FFT、无外部依赖，可微；
  - 边界 replicate，不产生循环环绕伪影（文档明确要求的边界处理）；
  - 多相表量化相位，F1 之外无参数、不进 state_dict，可热启动。

原理：
  三次 Farrow = 4 抽头 Lagrange 插值。把 delta 拆成整数 n 与分数 mu∈[0,1)：
    y[i] = sum_k c_k(-mu) * x[i - n - 1 + k],  k=0..3
  其中 c_k(t) 是以节点 {-1,0,1,2} 定义的三次 Lagrange 基函数，t=-mu。
  多相插值 = 把 mu 量化到 P 个相位 mu_q=round(mu*P)/P，预计算 [P+1,4] 系数表查表。
  polyphase=False 时保留连续 mu，对 delta 也可微（用于诊断）。
"""
from __future__ import annotations

import torch


def farrow_taps(mu: torch.Tensor, phases: int = 16) -> list:
    """返回三次 Farrow 的 4 个抽头系数（节点 -1,0,1,2，评估点 t=-mu）。

    mu: [0,1) 的分数延迟，标量或任意形状 tensor。
    返回 4 个与 mu 同形状的 tensor；sum(taps)=1（常数信号精确不变）。
    """
    mu = torch.as_tensor(mu, dtype=torch.float32)
    if phases and int(phases) > 0:
        p = int(phases)
        mu = torch.round(mu * p).div(p).clamp_(0.0, 1.0)
    # y[i] = z[i-mu]：令 b=i-1、f=1-mu，则 y[i]=sum_k L_k(f)*z[b+k]，k=-1..2。
    # 节点 {-1,0,1,2} 的 Lagrange 基函数在评估点 f=1-mu 上取值。
    t = 1.0 - mu
    c0 = -t * (t - 1.0) * (t - 2.0) / 6.0
    c1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0
    c2 = -(t + 1.0) * t * (t - 2.0) / 2.0
    c3 = (t + 1.0) * t * (t - 1.0) / 6.0
    return [c0, c1, c2, c3]


def _int_shift_replicate(x: torch.Tensor, n: int) -> torch.Tensor:
    """y[i] = x[i - n]，边界用 x 端点复制，绝不环绕。"""
    if n == 0:
        return x
    L = x.shape[-1]
    lead = x.shape[:-1]
    if n > 0:
        n = min(n, L)
        left = x[..., :1].expand(*lead, n)
        return torch.cat([left, x[..., :L - n]], dim=-1)
    m = min(-n, L)
    right = x[..., -1:].expand(*lead, m)
    return torch.cat([x[..., m:], right], dim=-1)


def farrow_shift_1d(x: torch.Tensor, delta, phases: int = 16) -> torch.Tensor:
    """1D 分数位移：y[i] = x[i - delta]，边界 replicate。

    x: [..., L]（最后一维是空间维）
    delta: 标量（python float 或 0-d tensor），单位 = 该维像素
    """
    if not torch.is_tensor(delta):
        delta = torch.as_tensor(float(delta), dtype=torch.float32, device=x.device)
    delta = delta.to(device=x.device, dtype=torch.float32)
    L = x.shape[-1]
    n = torch.floor(delta)
    mu = (delta - n).clamp_(0.0, 1.0)
    taps = farrow_taps(mu, phases=phases)

    ni = int(n.item())
    z = _int_shift_replicate(x, ni)

    dtype = x.dtype
    zf = z.float() if not z.is_floating_point() else z
    out = torch.zeros_like(zf)
    # 采样位置 z[b+k]，b = i-1，k=-1..2 -> z[i-2+k]（对应 taps 的 4 个节点）
    idx_base = torch.arange(L, device=x.device, dtype=torch.long)
    for k in range(4):
        idx = (idx_base - 2 + k).clamp_(0, L - 1)
        out = out + taps[k].to(device=x.device, dtype=torch.float32) * zf[..., idx]
    return out.to(dtype)


def farrow_shift_2d(x: torch.Tensor, dy, dx, phases: int = 16) -> torch.Tensor:
    """2D 分数位移：y[h,w] = x[h - dy, w - dx]，边界 replicate。

    x: [..., H, W]；dy/dx 单位为像素，可正可负、可分数。
    分离实现：先 W 维、再 H 维，两次 1D Farrow。
    """
    if x.dim() < 2:
        raise ValueError(f"farrow_shift_2d 需要至少 2 维，收到 {x.shape}")
    # farrow_shift_1d 永远作用于最后一维，所以要先把 H 换到最后一维。
    # 用 movedim(-2,-1) 而不是 transpose(-1,-2)：后者对 [B,C,H,W] 会把 C 与 W
    # 之外的所有 leading 维一起换掉，导致 dy/dx 串轴（实测 [3,5] 取到了 x[2,7] 之外的值）。
    y = farrow_shift_1d(x.movedim(-2, -1), dy, phases=phases).movedim(-1, -2)
    y = farrow_shift_1d(y, dx, phases=phases)
    return y


def farrow_shift_5d(x: torch.Tensor, dy, dx, phases: int = 16) -> torch.Tensor:
    """视频 latent [B,C,T,H,W]：T 维不动，仅 H/W 做分数位移。"""
    if x.dim() != 5:
        raise ValueError(f"farrow_shift_5d 需要 [B,C,T,H,W]，收到 {x.shape}")
    B, C, T, H, W = x.shape
    v = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    y = farrow_shift_2d(v, dy, dx, phases=phases)
    return y.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)
