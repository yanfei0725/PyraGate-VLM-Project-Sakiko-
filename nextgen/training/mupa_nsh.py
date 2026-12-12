"""Sαkiko · MUPA-NSH-TD：Multi-Objective Unified Prediction — Noise-Scaled Huber。

设计原文（用户 2026-12-11 收敛方案）：
- 不再增加独立 X0/ε/Score/Motion 输出头，也不增加辅助网络与 EMA 状态。
  线性路径 x_u=(1-u)x0+uε、v*=ε-x0，X0 可从 V 代数派生
  （x̂0=x_u-u·v，x̂0-x0=-u(v-v*)），重复建头不带来新信息。
- 唯一基础预测是速度场 v̂=v_θ；第二种独立信息是**终点误差的时序变化**。

三块（严格按文档公式）：
1) 逐样本全局 RMS 尺度（阶段 A，FP32 归约、stopgrad、不跨样本、不按块/通道）：
     s_i = stopgrad(max(sqrt(Mean_{j∈Ω_i}(v*_ij²)+eps), s_min))
   Ω_i 覆盖该样本全部有效视频 latent；不维护历史统计（无 EMA）。
2) 主损失（真 Huber，非 Pseudo-Huber）：
     r_ij = (v_θ - v*)_ij / s_i
     L_V_i = Mean_j H_δ(r_ij),  H_δ=0.5r²(|r|≤δ) else δ(|r|-0.5δ)
3) 终点误差时序差分（不逐帧低通、不抹真实运动、不需光流/VAE decode）：
     Δτ(ẋ0-x0) = -u·s_i·Δτ r  ⇒  L_T_i = Mean_{k,j} H_δ(u_i·Δτr_ij/√2)
   √2 是独立误差差分的尺度参考（需实验验证，默认 λ_T=0.02 保守起步）。

时间权重（职责仅分配噪声阶段资源，不再估计目标尺度）：
     SNR(u)=(1-u)²/(u²+eps)
     w(u)=clip(γ/(SNR(u)+γ), w_min, w_max)
     w̄(u)=w(u)/E_{u~p(u)}[w(u)]      ← 按 p(u) 预计算的固定常数，不是 EMA/缓存状态
     L = (1/B) Σ_i w̄(u_i) [L_V_i + λ_T L_T_i]

硬约束：
- 零可训练参数、零更新型 buffer（只有 init 时算一次的归一化常数 e_w）。
- FP32 归约，主模型 BF16；不创建 X0 完整张量、不做 VAE decode。
- 无 .item()/GPU→CPU 同步；默认开 + 可回滚（PYRAGATE_NG_MUPA_NSH=0 回 NSPH-V-CR）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


def huber(r: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """真正的分段 Huber（文档公式），不是 sqrt(1+r²) 的 Pseudo-Huber。"""
    a = r.abs()
    return torch.where(a <= delta, 0.5 * r * r,
                       delta * (a - 0.5 * delta))


@dataclass
class MUPAOut:
    total: torch.Tensor
    base: torch.Tensor        # = L_V，供教师退出诊断复用
    lv: torch.Tensor
    lt: torch.Tensor
    scale: torch.Tensor       # s_i [B]
    wbar: torch.Tensor        # w̄(u_i) [B]
    high_sigma_lv: torch.Tensor | None = None  # FIN-39 高噪阶段(σ≥0.5)单独监控，只诊断


class MUPANSH(nn.Module):
    """无 EMA、零新增参数的统一生成目标。forward 兼容旧 loss 的额外 kwargs（忽略）。"""

    def __init__(self, cfg):
        super().__init__()
        self.on = bool(getattr(cfg, "mupa_nsh_on", True))
        self.delta = float(getattr(cfg, "mupa_huber_delta", 1.0))
        self.lam_t = float(getattr(cfg, "mupa_lambda_t", 0.02))
        self.gamma = float(getattr(cfg, "mupa_gamma", 1.0))
        self.w_min = float(getattr(cfg, "mupa_w_min", 0.25))
        self.w_max = float(getattr(cfg, "mupa_w_max", 1.0))
        self.eps = float(getattr(cfg, "mupa_eps", 1e-6))
        self.s_min = float(getattr(cfg, "mupa_s_min", 1e-4))
        self.high_sigma_monitor_on = bool(getattr(cfg, "high_sigma_monitor_on", True))
        # E_{u~p(u)}[w(u)]：p(u)=Uniform[0,1] 时一次性数值积分（固定常数，非 EMA 状态）
        u = torch.linspace(0.0, 1.0, 4096)
        self.e_w = float(self._w(u).mean())

    def _w(self, u: torch.Tensor) -> torch.Tensor:
        snr = (1.0 - u).pow(2) / (u.pow(2) + self.eps)
        return torch.clamp(self.gamma / (snr + self.gamma), self.w_min, self.w_max)

    def forward(self, v_pred: torch.Tensor, target: torch.Tensor,
                sigma: torch.Tensor, **_ignored) -> MUPAOut:
        v = v_pred.float()
        t = target.float()
        u = sigma.float().reshape(-1)
        b = t.shape[0]

        # ---- 阶段 A：逐样本全局 RMS 尺度（FP32，覆盖全部 latent，stopgrad）
        tv = t.reshape(b, -1)
        s = (tv.pow(2).mean(dim=1) + self.eps).sqrt().clamp_min(self.s_min).detach()
        sv = s.view(-1, *([1] * (t.dim() - 1)))
        # 阶段 B：只算一次归一化残差（供 L_V 与 L_T 共用，不建 X0 张量）
        r = (v - t) / sv

        lv = huber(r, self.delta).mean(dim=tuple(range(1, r.dim())))     # [B]

        if t.dim() >= 4 and t.shape[2] >= 2:
            # 终点误差时序差分：Δτ r / √2，再乘 u（每样本同一 u）
            dr = (r[:, :, 1:, ...] - r[:, :, :-1, ...]) / math.sqrt(2.0)
            us = u.view(-1, *([1] * (dr.dim() - 1)))
            lt = huber(us * dr, self.delta).mean(dim=tuple(range(1, dr.dim())))
        else:
            lt = torch.zeros_like(lv)

        wbar = self._w(u) / self.e_w                                    # [B]
        total = (wbar * (lv + self.lam_t * lt)).mean()
        if not self.on:
            total = total * 0.0
        # FIN-39：高噪声阶段 σ≥0.5 的 L_V 单独监控（纯诊断、无同步、不进 total）。
        # torch.where 全张量，不用 masked_select/boolean index，避免 GPU→CPU 同步。
        hi = None
        if self.high_sigma_monitor_on:
            hi_mask = (u >= 0.5).to(lv.dtype)
            hi_den = hi_mask.sum().clamp_min(1.0)
            hi = (lv * hi_mask).sum() / hi_den
        return MUPAOut(total=total, base=lv.detach(), lv=lv, lt=lt,
                       scale=s, wbar=wbar, high_sigma_lv=hi)
