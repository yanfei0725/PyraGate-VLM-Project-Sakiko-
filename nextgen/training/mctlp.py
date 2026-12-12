"""MCTLP：Motion-Compensated Confidence-Gated Temporal Low-Pass。

用户设计的教师监督质量整形算子，不是普通逐帧平均低通：
  z̃_{t+k→t} = W(z_{t+k}, F_{t+k→t})
  z̄_t = Σ w_{t,k} z̃ / (Σ w + ε)
  λ_{t,p} = f(C_{t,p}, O_{t,p}, M_{t,p}, A_{t,p})
  z_t^HF = z_t - z̄_t
  z_out = z̄ + λ · z_HF

目标：消除不合理高频闪烁，保留真实运动/动作边界/快速事件；降低教师随机时序噪声，
但不把教师运动错误"平滑成看似合理的错误轨迹"。做法是每个位置都保留原始高频残差，
再经有界纠错头回放；低可信度区域强低通，高可信度/真实运动区域保留原始高频。

硬约束：
- 只对连续特征/解码视频潜在空间生效；禁止对 FSQ token ID 做数值低通。
- 热路径无 .item()/isfinite 同步；返回 tensor 信息，标量统计留给调用方。
- 默认开启，可 env 回滚；无教师 latent 时不调用，不是独立生成模块。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NextGenConfig


def _as_map(x: Optional[torch.Tensor], b: int, f: int, h: int, w: int,
            device, dtype) -> torch.Tensor:
    """把 [B,F]、[B,F,1,1]、[B,F,H,W] 统一成 [B,F,H,W]。"""
    if x is None:
        return torch.zeros(b, f, h, w, device=device, dtype=dtype)
    x = x.to(device=device, dtype=dtype)
    if x.dim() == 2:
        return x[:, :, None, None].expand(b, f, h, w)
    if x.dim() == 3 and x.shape[-1] == 1:
        return x[..., 0][:, :, None, None].expand(b, f, h, w)
    if x.dim() == 4:
        return x
    raise ValueError(f"[mctlp] 不支持的条件形状 {tuple(x.shape)}")


class MCTLP(nn.Module):
    def __init__(self, cfg: Optional[NextGenConfig] = None, channels: Optional[int] = None):
        super().__init__()
        cfg = cfg or NextGenConfig()
        self.on = bool(getattr(cfg, "mctlp_on", True))
        self.K = max(0, int(getattr(cfg, "mctlp_window", 2)))
        self.tau = max(1e-3, float(getattr(cfg, "mctlp_tau", 1.0)))
        # cutoff 的默认阈值：C>0.5 且低遮挡/低歧义时才保留高频。
        self.cutoff_bias = nn.Parameter(torch.tensor(0.0))
        self.cutoff_sharp = 4.0
        c = int(channels or getattr(cfg, "in_channels", 16))
        self.hf_gain = nn.Parameter(torch.zeros(c)) if getattr(cfg, "mctlp_residual", True) else None
        self.eps = 1e-5

    def _warp(self, frame: torch.Tensor, flow: Optional[torch.Tensor]) -> torch.Tensor:
        """frame [B,C,H,W]；flow [B,H,W,2] 为 x/y 像素位移，None 表示恒等。"""
        if flow is None:
            return frame
        b, _c, h, w = frame.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=frame.device, dtype=frame.dtype),
            torch.linspace(-1.0, 1.0, w, device=frame.device, dtype=frame.dtype),
            indexing="ij")
        base = torch.stack([xx, yy], dim=-1).expand(b, h, w, 2)
        f = flow.to(device=frame.device, dtype=frame.dtype)
        if f.dim() == 4 and f.shape[1] == 2:      # [B,2,H,W]
            f = f.permute(0, 2, 3, 1)
        scale = torch.stack([2.0 / max(1, w - 1), 2.0 / max(1, h - 1)])
        grid = (base + f * scale.to(f.device, f.dtype)).clamp(-1.0, 1.0)
        return F.grid_sample(frame, grid, mode="bilinear", padding_mode="border",
                             align_corners=True)

    def forward(self, z: torch.Tensor,
                flow: Optional[torch.Tensor] = None,
                confidence: Optional[torch.Tensor] = None,
                occlusion: Optional[torch.Tensor] = None,
                motion: Optional[torch.Tensor] = None,
                ambiguity: Optional[torch.Tensor] = None,
                return_info: bool = False):
        """z: [B,C,F,H,W] 连续 latent。flow: [B,2,F,H,W] 或 [B,F,H,W,2]。"""
        if not torch.is_floating_point(z):
            raise TypeError("[mctlp] 禁止对 FSQ token ID / 整数张量做数值低通")
        if not self.on or self.K <= 0 or z.shape[2] < 3:
            return (z, dict(enabled=False)) if return_info else z
        b, c, f, h, w = z.shape
        dev, dt = z.device, z.dtype
        conf = _as_map(confidence, b, f, h, w, dev, dt).clamp(0.0, 1.0)
        occ = _as_map(occlusion, b, f, h, w, dev, dt).clamp(0.0, 1.0)
        mot = _as_map(motion, b, f, h, w, dev, dt).clamp(0.0, 1.0)
        amb = _as_map(ambiguity, b, f, h, w, dev, dt).clamp(0.0, 1.0)
        # 运动证据高时不从邻帧借细节；遮挡/歧义高时降低邻帧权重。
        keep = (1.0 - 0.65 * mot) * (1.0 - occ) * (1.0 - amb)

        num = torch.zeros_like(z)
        den = torch.zeros(b, 1, f, h, w, device=dev, dtype=dt)
        for k in range(-self.K, self.K + 1):
            if k == 0:
                continue
            idx = torch.arange(f, device=dev)
            src = (idx - k).clamp(0, f - 1)      # 越界用边界帧，避免动态 padding 分支
            frames = []
            for t in range(f):
                neighbor = z[:, :, src[t]]
                if flow is not None:
                    if flow.dim() == 5 and flow.shape[1] == 2:
                        fk = flow[:, :, src[t]]
                    else:
                        fk = flow[:, src[t]]
                    frames.append(self._warp(neighbor, fk))
                else:
                    frames.append(neighbor)
            warped = torch.stack(frames, dim=2)
            # warp 已经把邻帧搬到 t，置信度使用目标帧 t 的逐像素图。
            w_t = conf
            temporal = torch.exp(-torch.tensor(abs(k), device=dev, dtype=dt) / self.tau)
            wk = w_t * keep * temporal
            num = num + warped * wk[:, None]
            den = den + wk[:, None]
        z_bar = num / (den + self.eps)

        # λ=f(C,O,M,A)：低置信/高遮挡/高歧义 -> λ 小 -> 强低通；真实运动 -> λ 大 -> 保留。
        score = conf - 0.5 - 0.5 * occ - 0.4 * amb + 0.2 * mot
        lam = torch.sigmoid((score * self.cutoff_sharp) + self.cutoff_bias)
        hf = z - z_bar
        out = z_bar + lam[:, None] * hf
        if self.hf_gain is not None:
            gain = self.hf_gain[:c]
            if gain.numel() < c:
                gain = F.pad(gain, (0, c - gain.numel()))
            g = torch.tanh(gain).view(1, c, 1, 1, 1).to(dtype=dt)
            out = out + g * hf              # 初始化 g=0，不破坏教师目标
        info = dict(enabled=True, window=self.K, cutoff_lambda=lam, residual=hf,
                    z_bar=z_bar, used_flow=flow is not None)
        return (out, info) if return_info else out


def shape_teacher_latent(teacher_latent: torch.Tensor,
                         cfg: Optional[NextGenConfig] = None, **kwargs) -> torch.Tensor:
    """教师 latent 进入生成损失前的唯一整形入口；整数 token 直接拒绝。"""
    return MCTLP(cfg).to(device=teacher_latent.device,
                         dtype=teacher_latent.dtype)(teacher_latent, **kwargs)
