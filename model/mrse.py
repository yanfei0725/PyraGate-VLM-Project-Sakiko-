#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MRSE-UDiT：多分辨率空间交换 + 等变 + 塌陷感知（2026-11-29）。

按 GPT 方案（artifacts/mrse_udit_proposal_raw_20261129.txt）实现，但采用已核对的口径：
  - E3 金字塔建在 patchify 后的 token 空间（grid=(Tt,Ht,Wt)，当前 4x14x24），
    只用 2 级（14x24 -> 7x12），第三级 3x6 太小不做；
  - 尺度残差直接用现成 LWT 的 LH/HL/HH（ilwt2 可完美重建，误差 ~1e-6），
    不手写 binomial + 上采样残差；
  - E4 双向跨尺度交换，轻量 1x1 通道投影 + 零初始化输出残差门控；
  - E6 可靠性图（DWConv + timestep）控制注入强度；
  - E5 shift loss 与 Farrow 位移算子在 train_staged 里接，本模块只负责结构。

全部无 FFT、无外部依赖；输出残差门控零初始化保证旧 ckpt 热启动恒等。
内部投影正常初始化（文档 §7 警告：不能全零，否则第一步无梯度）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavelet_loss import lwt2, ilwt2, _pad_to_levels


@dataclass
class MRSEConfig:
    enabled: bool = False
    levels: int = 2                 # 实测 14x24 只够 2 级，第三级 3x6 不用
    projection_dim: int = 128       # E4 轻量通道投影维度
    zero_init_residual: bool = True
    reliability: bool = True
    reliability_hidden: int = 32
    use_timestep: bool = True
    init_alpha: float = 0.0         # X_out = X0 + alpha * Delta，0=恒等


class _PadReplicate(nn.Module):
    """对 [B,C,H,W] 做 replicate pad，保证 H/W 为偶数（LWT 需要）。"""
    def forward(self, x):
        h, w = x.shape[-2], x.shape[-1]
        ph, pw = h % 2, w % 2
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        return x


class MRSEPyramid(nn.Module):
    """E3：用 LWT 构造 2 级金字塔 + 尺度残差（无参数）。

    输入 v: [B*T, C, Ht, Wt]（token 空间）
    返回:
      scales: [X0, X1]          -- 空间分辨率 Ht x Wt, Ht/2 x Wt/2（H 奇数时 pad 到偶数）
      details: [(LH,HL,HH) L0, (LH,HL,HH) L1]  -- 尺度残差（现成 LWT 高频子带）
      pad: (ph, pw)             -- L0 的 pad 量，用于最后裁回
    """
    def __init__(self, levels: int = 2):
        super().__init__()
        self.levels = int(levels)

    def forward(self, v: torch.Tensor):
        # lwt2 内部 _as_float 会转 fp32；这里把金字塔/细节 cast 回输入 dtype，
        # 否则 E4/E6 的 bf16 权重与 fp32 特征相乘会报 dtype 不匹配。
        in_dtype = v.dtype
        # L0: 保证偶数
        h, w = v.shape[-2], v.shape[-1]
        ph, pw = h % 2, w % 2
        v0 = F.pad(v, (0, pw, 0, ph), mode="replicate") if (ph or pw) else v
        LL0, LH0, HL0, HH0 = lwt2(v0, 1)         # [B*T,C,H/2,W/2]
        # levels=1 -> 只 [X0]；levels=2 -> [X0, X1]。严格按 levels 控制，
        # 不再默认多出一级（14x24->7x12->4x6 的 4x6 太小，不用）。
        scales = [v0]
        details = []
        # 把 L0 的细节暂存（对应 X0->X1 的残差），构造 X1
        if self.levels >= 2:
            scales.append(LL0)
            details.append((LH0, HL0, HH0))
        cur = LL0
        for _ in range(1, max(1, self.levels - 1)):
            ch, cw = cur.shape[-2], cur.shape[-1]
            pch, pcw = ch % 2, cw % 2
            curp = F.pad(cur, (0, pcw, 0, pch), mode="replicate") if (pch or pcw) else cur
            LL, LH, HL, HH = lwt2(curp, 1)
            scales.append(LL)
            details.append((LH, HL, HH))
            cur = LL
        scales = [s.to(in_dtype) for s in scales]
        details = [tuple(d.to(in_dtype) for d in det) for det in details]
        return scales, details, (ph, pw)


class CrossScaleExchange(nn.Module):
    """E4：双向跨尺度消息交换（无专家、无 Top-K、无跨尺度 Attention）。

    coarse->fine：把粗尺度上采样后经轻量投影送到细尺度（补全局上下文）
    fine->coarse：把细尺度细节残差经带限+投影送到粗尺度（补细节摘要）
    输出残差门控零初始化；内部 1x1 投影正常初始化（保证第一步有梯度）。
    """
    def __init__(self, channels: int, proj_dim: int = 128, zero_init: bool = True):
        super().__init__()
        self.proj_dim = int(proj_dim)
        # 粗->细：输入是粗尺度通道拼接（上采样后），1x1 投影回 channels
        self.c2f = nn.Sequential(
            nn.Conv2d(channels, proj_dim, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(proj_dim, channels, 1, bias=False))
        # 细->粗：输入是细节残差绝对值和（带限摘要），1x1 投影
        self.f2c = nn.Sequential(
            nn.Conv2d(channels, proj_dim, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(proj_dim, channels, 1, bias=False))
        self.gate_c2f = nn.Parameter(torch.zeros(1))
        self.gate_f2c = nn.Parameter(torch.zeros(1))
        self.zero_init = bool(zero_init)
        if self.zero_init:
            # 只零初始化最后一层投影 + gate；第一层保持正常初始化，
            # 否则 dL/d(first layer) = W2^T... = 0，第一步全无梯度（E1 教训）。
            nn.init.zeros_(self.c2f[-1].weight)
            nn.init.zeros_(self.f2c[-1].weight)

    def forward(self, scales: List[torch.Tensor],
                details: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
        """scales=[X0,X1,...], details=[(LH,HL,HH)@L0,...]。返回更新后的 scales。"""
        out = list(scales)
        n = len(out)
        for i in range(n - 1):
            fine, coarse = out[i], out[i + 1]
            # coarse -> fine：上采样粗尺度到细尺度分辨率，投影成残差
            up = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
            m_c2f = self.c2f(up)
            # fine -> coarse：细节残差幅度摘要，低通后下采样到粗尺度，投影
            lo, hi, di = details[i]
            dsum = (lo.abs() + hi.abs() + di.abs())
            dsum = F.avg_pool2d(dsum, 2) if dsum.shape[-2:] != coarse.shape[-2:] else dsum
            m_f2c = self.f2c(dsum)
            gc = torch.tanh(self.gate_c2f).to(fine.dtype)
            gf = torch.tanh(self.gate_f2c).to(coarse.dtype)
            out[i] = fine + gc * m_c2f.to(fine.dtype)
            out[i + 1] = coarse + gf * m_f2c.to(coarse.dtype)
        return out


class ReliabilityMap(nn.Module):
    """E6：局部结构可靠性图 R(x,y) in [0,1]，不输出专家概率。

    输入：X0 特征 + 尺度残差幅度 |D0| + timestep emb（可选）
    输出：单通道 [B*T,1,H,W] 可靠性图。输出层零初始化到 0.5（sigmoid 基准）。
    """
    def __init__(self, channels: int, hidden: int = 32, t_dim: int = 0,
                 init_bias: float = 0.0):
        super().__init__()
        # §4.1: Z = Concat(X0, |D0|, e_t)，X0 与 amp(|D0|) 各 channels 通道
        in_ch = 2 * channels + (t_dim if t_dim > 0 else 0)
        self.use_t = t_dim > 0
        self.t_dim = t_dim if t_dim > 0 else 0
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False),  # 普通 conv，正常初始化
            nn.GroupNorm(max(1, hidden // 8), hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),  # DWConv
            nn.SiLU(),
            nn.Conv2d(hidden, 1, 1, bias=True))
        # 输出基准 0.5：sigmoid(0)=0.5，init_bias=0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_bias)

    def forward(self, x0: torch.Tensor, details0, t_emb=None) -> torch.Tensor:
        lo, hi, di = details0
        amp = lo.abs() + hi.abs() + di.abs()
        # details0 是 L0 细节（H/2 x W/2），x0 是原始分辨率，需上采样对齐
        if amp.shape[-2:] != x0.shape[-2:]:
            amp = F.interpolate(amp, size=x0.shape[-2:], mode="nearest")
        parts = [x0, amp]
        if self.use_t and t_emb is not None:
            # t_emb: [B*T, t_dim] -> 广播成空间图
            te = t_emb.to(x0.dtype).view(x0.shape[0], -1, 1, 1).expand(-1, -1, *x0.shape[-2:])
            parts.append(te)
        z = torch.cat(parts, dim=1)
        return torch.sigmoid(self.net(z))


class MRSEBlock(nn.Module):
    """完整 MRSE：金字塔(E3) -> 双向交换(E4) -> 可靠性(E6) -> 融合。

    输入 v: [B*T, C, Ht, Wt] token 特征。
    输出与 v 同形状。alpha=0 且 gate=0 时逐值恒等。
    """
    def __init__(self, cfg: MRSEConfig, channels: int, t_dim: int = 0):
        super().__init__()
        self.cfg = cfg
        self.pyramid = MRSEPyramid(cfg.levels)
        self.exchange = CrossScaleExchange(channels, cfg.projection_dim,
                                            cfg.zero_init_residual)
        self.reliability = (ReliabilityMap(channels, cfg.reliability_hidden,
                                           t_dim if cfg.use_timestep else 0)
                            if cfg.reliability else None)
        self.alpha = nn.Parameter(torch.tensor(float(cfg.init_alpha)))

    def forward(self, v: torch.Tensor, t_emb=None, collapse_target=None):
        B, C, H, W = v.shape
        scales, details, (ph, pw) = self.pyramid(v)
        updated = self.exchange(scales, details)
        x0 = updated[0]
        # E6：可靠性图控制注入（结构可靠->多上下文，不可靠->保细节）
        if self.reliability is not None:
            r = self.reliability(x0, details[0], t_emb=t_emb)
            # 粗尺度上下文用 r 加权；细节残差用 (1-r) 加权
            ctx = (updated[1] if len(updated) > 1 else x0)
            ctx_up = F.interpolate(ctx, size=x0.shape[-2:], mode="nearest")
            lo, hi, di = details[0]
            detail = lo + hi + di
            if detail.shape[-2:] != x0.shape[-2:]:
                detail = F.interpolate(detail, size=x0.shape[-2:], mode="nearest")
            delta = r * ctx_up + (1.0 - r) * detail
        else:
            delta = updated[1] - x0 if len(updated) > 1 else torch.zeros_like(x0)
        a = torch.tanh(self.alpha).to(x0.dtype)
        out = x0 + a * delta.to(x0.dtype)
        # 裁回原始 H/W（L0 可能 pad 过）
        if ph or pw:
            out = out[..., :H, :W]
        aux = {}
        if self.reliability is not None and self.training:
            aux["reliability"] = r
            aux["collapse_target"] = collapse_target
        return out, aux
