# -*- coding: utf-8 -*-
"""DTCWT6Guide（自研六方向高频引导）独立公开模块.

从训练脚本 s1_exdf_dtcwt6_all.py 抽出的纯模型定义（不依赖教师权重/训练缓存/内部脚本），
供 assemble_pyragate.py 等公开装配入口直接导入。
六方向复值 Gabor 带通（15/45/75/105/135/165°）+ 动态阈值软掩码 + 学习合成层（替代 2D-IDWT）。
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

C_CH = 64
D = 3072

DIRECTIONS_DEG = (15, 45, 75, 105, 135, 165)


def _gabor_kernel(size: int, theta_deg: float, device, dtype) -> torch.Tensor:
    """生成复值方向带通核（实部偶对称、虚部奇对称，近似 Hilbert）。"""
    theta = torch.tensor(theta_deg * 3.14159265 / 180.0, device=device, dtype=dtype)
    r = torch.arange(-(size // 2), size // 2 + 1, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    xr = xx * torch.cos(theta) + yy * torch.sin(theta)
    sigma = torch.tensor(size / 4.0, device=device, dtype=dtype)
    env = torch.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    real = env * torch.cos(xr)
    imag = env * torch.sin(xr)
    return torch.complex(real, imag)


class DirectionalComplexBank(nn.Module):
    """六方向复值带通分析，输出每方向 (real, imag) 平面。"""

    def __init__(self, kernel_size: int = 5, directions=DIRECTIONS_DEG):
        super().__init__()
        self.k = int(kernel_size)
        self.directions = tuple(directions)
        self.weights = nn.ParameterDict({
            str(d): nn.Parameter(torch.zeros(1)) for d in self.directions})

    def forward(self, x: torch.Tensor, direction: int) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B,C,H,W] 实数 -> (real, imag) 复系数平面。"""
        kern = _gabor_kernel(self.k, direction, x.device, x.dtype)
        wr_full = kern.real.unsqueeze(0).unsqueeze(0).expand(x.shape[1], 1, -1, -1)
        wi_full = kern.imag.unsqueeze(0).unsqueeze(0).expand(x.shape[1], 1, -1, -1)
        pad = self.k // 2
        real = F.conv2d(x, wr_full.reshape(x.shape[1], 1, self.k, self.k).to(x.dtype),
                        padding=pad, groups=x.shape[1])
        imag = F.conv2d(x, wi_full.reshape(x.shape[1], 1, self.k, self.k).to(x.dtype),
                        padding=pad, groups=x.shape[1])
        return real, imag


class DTCWT6Guide(nn.Module):
    """自研 DTCWT6 六方向高频提取 + 动态阈值软掩码 + 学习合成层(替代 2D-IDWT) 的残差高频引导。

    step0: g_hf=0 -> delta=0, 严格透传。
    """
    def __init__(self, d=D, c_ch=C_CH, k=5):
        super().__init__()
        self.d, self.c_ch = d, c_ch
        self.down = nn.Linear(d, c_ch)
        self.up = nn.Linear(c_ch, d)
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(d)); nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, std=0.02 / math.sqrt(c_ch)); nn.init.zeros_(self.up.bias)
        self.bank = DirectionalComplexBank(kernel_size=k, directions=(15, 45, 75, 105, 135, 165))
        # 学习合成层: 6 方向 x (re,im) x c_ch 通道 -> c_ch 通道 (替代 IDWT 合成)
        self.synth = nn.Conv2d(12 * c_ch, c_ch, kernel_size=1, bias=False)
        nn.init.normal_(self.synth.weight, std=0.02 / math.sqrt(12 * c_ch))
        self.g_hf = nn.Parameter(torch.zeros(1))
        self.dirs = self.bank.directions

    def forward(self, y):
        # 先在 token 域降维到 c_ch 通道, 再排成帧内 2D 平面 [B*fl, c_ch, hl, wl]
        tok_s = self.down(y)                                  # [B, N, c_ch]
        b, n = tok_s.shape[0], tok_s.shape[1]
        fl, hl, wl = (9, 15, 22) if n == 2970 else ((9, 7, 8) if n == 504 else (1, 1, n))
        meta = (b, fl, hl, wl, self.c_ch)
        s = tok_s.reshape(b, fl, hl, wl, self.c_ch).permute(0, 1, 4, 2, 3).reshape(b * fl, self.c_ch, hl, wl)
        s2 = s / (s.float().pow(2).mean(dim=(2, 3), keepdim=True).sqrt() + 1e-6)  # 归一化使阈值尺度稳定
        masked_planes = []
        for dth in self.dirs:
            re, im = self.bank(s2, dth)
            a = (re.pow(2) + im.pow(2) + 1e-12).sqrt()
            # DTB 精神: 动态阈值软掩码 (每方向按自身幅度分布自适应阈值, 可微)
            thr = a.detach().mean(dim=(2, 3), keepdim=True)
            sc = a.detach().std(dim=(2, 3), keepdim=True) + 1e-6
            m = torch.sigmoid((a - thr) / sc)
            masked_planes.extend([re * m, im * m])
        syn = self.synth(torch.cat(masked_planes, dim=1))     # 合成回 c_ch 平面
        delta_plane = syn + s                                 # 合成高频 + 保留低频
        dflat = delta_plane.reshape(b, fl, self.c_ch, hl, wl).permute(0, 1, 3, 4, 2).reshape(b, n, self.c_ch)
        return self.up(dflat).to(y.dtype), self.g_hf
