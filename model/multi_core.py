#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多核并行计算单元（论文口径落地）：H' = H + W_o[ αA(H) + βB(H) + γC(H) ]

三个计算核（用户 2026-12-10 指定，不再用单一路径的 SwiGLU 旁路顶替）：

A. 张量交互核 TensorInteractionCore
   CP/双因子分解的**乘性耦合**：两条低秩投影在子空间里做逐元素交互，
   再由第三条投影回到原维。对应论文里"CP/Tucker 因子分解的张量交互"。
   A(H) = V( SiLU(U1 H) ⊙ U2 H )
   参数 3·D·r（r=1024, D=3072 → 9.44M），3 个 GEMM + 1 个 mul，kernel 极少。

B. 谱算子核 SpectralOperatorCore
   沿 token 轴做 rFFT，用**可学习的复增益**（按通道分组 × 频带）滤波后 irFFT。
   对应论文里"可学习谱域变换"。增益用对数幅度 + 相位两路参数，
   bands 分段而不是逐频点，所以与序列长度解耦（1344/5376 共用同一套参数）。
   参数 groups·bands·2（32×8×2 = 512），几乎零参数、零额外激活（复数 buffer 一次用完即释放）。

C. 几何关系核 GeometricRelationCore
   ① 由 (f,h,w) 归一化坐标经小 MLP 产生**坐标条件门**；
   ② depthwise 3×3×3 局部距离核给出邻域关系项。
   对应论文里"几何关系"。参数 3·r + r·D + D·27（≈0.48M）。

并行单元：三核输出按可学习标量 α/β/γ 加权求和，再经低秩 W_o（D→r_o→D）回投影，
整体加在残差上。α/β/γ 初值 0.5（**不置零**：置零会让对应核在第一步就无梯度），
W_o 第二层小初始化（std=0.02/sqrt(2·r_o/D)），保证初始贡献 ~1e-3 近似恒等，
但梯度从第一步就能流到全部三个核。

回滚：
  PYRAGATE_SXPL_FFN_CORE=swiglu   → 退回原来的门控低秩 SwiGLU 旁路
  PYRAGATE_SXPL_FFN_EXPAND=0      → 完全不回填（SXPL 纯传播）
  PYRAGATE_MULTICORE_SPECTRAL=0   → 单独关谱算子核（β 项置 0，仍保留参数不参与）
"""
from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "TensorInteractionCore", "SpectralOperatorCore",
    "GeometricRelationCore", "ParallelMultiCore",
]


def _flag(name: str, default: bool = True) -> bool:
    v = str(os.environ.get(name, "1" if default else "0")).strip().lower()
    return v not in ("0", "false", "no", "off", "")


class TensorInteractionCore(nn.Module):
    """A(H) = V( SiLU(U1 H) ⊙ U2 H )：低秩子空间里的乘性（张量）交互。"""

    def __init__(self, dim: int, rank: int = 1024):
        super().__init__()
        r = max(32, min(int(rank), int(dim)))
        self.u1 = nn.Linear(dim, r, bias=False)
        self.u2 = nn.Linear(dim, r, bias=False)
        self.v = nn.Linear(r, dim, bias=False)
        nn.init.normal_(self.u1.weight, std=0.02)
        nn.init.normal_(self.u2.weight, std=0.02)
        nn.init.normal_(self.v.weight, std=0.02 / max(1.0, math.sqrt(2.0 * r / dim)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.v(F.silu(self.u1(h)) * self.u2(h))


class SpectralOperatorCore(nn.Module):
    """B(H)：沿 token 轴 rFFT → 分组×频带可学习复增益 → irFFT。

    与序列长度解耦：频带按相对位置分箱（bands 段），1344 / 5376 token 共用参数。
    """

    def __init__(self, dim: int, groups: int = 32, bands: int = 8):
        super().__init__()
        self.dim = int(dim)
        g = max(1, min(int(groups), int(dim)))
        while int(dim) % g != 0 and g > 1:
            g -= 1
        self.groups = g
        self.dg = int(dim) // g
        self.bands = max(1, int(bands))
        # 对数幅度 / 相位 两路，初值 0 -> 增益恒等（复数 1+0j）
        self.gain_logamp = nn.Parameter(torch.zeros(g, self.bands))
        self.gain_phase = nn.Parameter(torch.zeros(g, self.bands))
        self.enabled = _flag("PYRAGATE_MULTICORE_SPECTRAL", True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros_like(h)
        B, N, D = h.shape
        g, dg = self.groups, self.dg
        # B,g,dg,N  (fp32：FFT 在 bf16 上精度/支持都不稳)
        x = h.float().reshape(B, N, g, dg).permute(0, 2, 3, 1)
        X = torch.fft.rfft(x, dim=-1)
        Fb = X.shape[-1]
        # 相对频带索引
        band = (torch.arange(Fb, device=h.device) * self.bands // max(1, Fb)).clamp_(
            max=self.bands - 1)
        # ROCm 上的 torch.polar 不接受 BFloat16（实测 NotImplementedError），
        # 而训练模型整体是 bf16 → 这里显式 fp32，参数梯度照常回传。
        amp = torch.exp(self.gain_logamp.float())[:, band]   # (g, Fb)
        pha = self.gain_phase.float()[:, band]               # (g, Fb)
        gain = torch.polar(amp.unsqueeze(1), pha.unsqueeze(1))   # (g,1,Fb) fp32
        Y = X * gain.unsqueeze(0)
        y = torch.fft.irfft(Y, n=N, dim=-1)
        out = y.permute(0, 3, 1, 2).reshape(B, N, D)
        return out.to(h.dtype)


class GeometricRelationCore(nn.Module):
    """C(H)：坐标条件门 × **低秩子空间**局部距离核（depthwise 3×3×3）。

    2026-12-10 实测修正：全通道 dwconv(D=3072) 单核 fwd+bwd 19.05ms，
    占 multi_core 37.4ms 的一半，根因是 (1,3072,4,28,48)=16.5M 元素的 3D 卷积。
    按论文 CP/Tucker 的低秩精神改到 r=128 子空间做卷积再投影回来，
    卷积元素数降 24×，参数量反而略增（多一对 down/up 投影），几何关系保留。
    """

    def __init__(self, dim: int, rank: int = 128):
        super().__init__()
        D = int(dim)
        r = max(8, min(int(rank), D))
        self.dim, self.rank = D, r
        self.down = nn.Linear(D, r, bias=False)
        self.up = nn.Linear(r, D, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        # up 小初始化：初始贡献 ~1e-2，近似恒等但不钳死 down 的梯度
        nn.init.normal_(self.up.weight, std=0.02 / max(1.0, math.sqrt(2.0 * r / D)))
        # 单层坐标门（原两层 MLP 实测把 coord_proj[0] 梯度稀释到 2e-7，等于没学）。
        # 3→D 直连：每个权重都直接接 gate，梯度不被中间层小权重钳死。
        self.coord_proj = nn.Linear(3, D, bias=True)
        nn.init.normal_(self.coord_proj.weight, std=0.005)
        nn.init.zeros_(self.coord_proj.bias)
        self.dwconv = nn.Conv3d(r, r, kernel_size=3, padding=1,
                                groups=r, bias=False)
        nn.init.normal_(self.dwconv.weight, std=0.02)

    def forward(self, h: torch.Tensor, grid: Optional[Tuple[int, int, int]] = None
                ) -> torch.Tensor:
        B, N, D = h.shape
        # 局部距离核（低秩子空间）
        loc = None
        if grid is not None:
            f_, hh, ww = int(grid[0]), int(grid[1]), int(grid[2])
            if f_ * hh * ww == N:
                z = self.down(h).transpose(1, 2).reshape(B, self.rank, f_, hh, ww)
                z = self.dwconv(z).reshape(B, self.rank, N).transpose(1, 2)
                loc = self.up(z)
        if loc is None:
            loc = h
        # 坐标条件门
        if grid is not None:
            f_, hh, ww = int(grid[0]), int(grid[1]), int(grid[2])
        else:
            f_, hh, ww = 1, int(round(N ** 0.5)) or 1, 1
        idx = torch.arange(N, device=h.device)
        fc = (idx // max(1, hh * ww)).float() / max(1, f_ - 1)
        rc = ((idx // max(1, ww)) % max(1, hh)).float() / max(1, hh - 1)
        cc = (idx % max(1, ww)).float() / max(1, ww - 1)
        coord = torch.stack([fc, rc, cc], dim=-1).unsqueeze(0).expand(B, -1, -1)
        gate = torch.tanh(self.coord_proj(coord.to(h.dtype)))
        return loc * (1.0 + gate)


class ParallelMultiCore(nn.Module):
    """H' = H + W_o[ αA(H) + βB(H) + γC(H) ]（残差由调用方加）。"""

    def __init__(self, dim: int, rank: int = 1024, out_rank: int = 768,
                 groups: int = 32, bands: int = 8):
        super().__init__()
        self.dim = int(dim)
        self.core_a = TensorInteractionCore(dim, rank=rank)
        self.core_b = SpectralOperatorCore(dim, groups=groups, bands=bands)
        self.core_c = GeometricRelationCore(dim)
        # 不置零：置零会让该核第一步无梯度（死分支）
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.gamma = nn.Parameter(torch.tensor(0.5))
        ro = max(64, min(int(out_rank), int(dim)))
        self.wo1 = nn.Linear(dim, ro, bias=False)
        self.wo2 = nn.Linear(ro, dim, bias=False)
        nn.init.normal_(self.wo1.weight, std=0.02)
        nn.init.normal_(self.wo2.weight,
                        std=0.02 / max(1.0, math.sqrt(2.0 * ro / dim)))

    def forward(self, h: torch.Tensor,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        z = self.alpha * self.core_a(h)
        z = z + self.beta * self.core_b(h)
        z = z + self.gamma * self.core_c(h, grid=grid)
        return self.wo2(self.wo1(z))

    def extra_repr(self) -> str:
        return (f"dim={self.dim} rank={self.core_a.u1.out_features} "
                f"groups={self.core_b.groups} bands={self.core_b.bands} "
                f"spectral={self.core_b.enabled}")
