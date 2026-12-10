"""MDM-TL: Motion Direction–Magnitude Decoupled Temporal Loss.

替代旧的「整张 latent 帧差 L1」时序损失。旧式约束把「正确运动」和「少运动」混为
一谈——模型只要把帧间差抹平就能降 loss，这正是 2026-12-04 观察到清晰度从
step1000 的 22.2 掉到 step2900 的 8.7（掉 60%）的嫌疑机制。

设计（对应方案第一版，运动补偿版本暂不实现）：

    Δx̂_t = x̂_{t+1} - x̂_t      Δx_t = x_{t+1} - x_t

  方向约束（逐位置余弦，不压幅值）:
    L_dir = mean( 1 - <Δx̂,Δx> / (||Δx̂||·||Δx|| + ε) )

  幅值约束（log 域 SmoothL1，防幅值塌缩，抑制极大运动支配）:
    L_mag = SmoothL1( log(ε+||Δx̂||) - log(ε+||Δx||) )

  运动置信度（真值帧差，stop-gradient，防模型改置信度作弊）:
    M = clip((||Δx|| - τ0) / (τ1 - τ0), 0, 1).detach()

  运动/静止分离:
    L_motion = M · (λd·L_dir + λm·L_mag)
    L_static = (1-M) · SmoothL1(Δx̂, Δx)

  空间细节保护（Laplacian 高频，按噪声可信度加权）:
    L_detail = SmoothL1(H(x̂), H(x)) ,  w_detail(σ) = w_detail_max · (1-σ)^p

  合计:
    L_MDM = w_motion·L_motion + w_static·L_static + w_detail(σ)·L_detail

所有分项都在「有效帧对」mask 上求均值，补齐帧不参与。
真值（Δx、M、H(x)）全部 detach，梯度只从 x̂ 侧回传。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _pair_mask(frame_valid: torch.Tensor | None, like: torch.Tensor,
               shape: tuple[int, ...]) -> torch.Tensor:
    """把帧级 mask [B,1,T,H,W] 收缩成帧对 mask [B,1,T-1,H,W]，None 时全 1。"""
    if frame_valid is None:
        return torch.ones(shape, device=like.device, dtype=like.dtype)
    mf = (frame_valid[..., 1:, :, :] * frame_valid[..., :-1, :, :])
    return mf.to(device=like.device, dtype=like.dtype)


def _lap(x: torch.Tensor) -> torch.Tensor:
    """5 点 Laplacian 高频算子，输入 [B,C,T,H,W]，输出同形状但 H/W 各缩 2。"""
    return (x[:, :, :, :-2, 1:-1] + x[:, :, :, 2:, 1:-1]
            + x[:, :, :, 1:-1, :-2] + x[:, :, :, 1:-1, 2:]
            - 4.0 * x[:, :, :, 1:-1, 1:-1])


def mdm_temporal_loss(
    x0hat: torch.Tensor,
    x0: torch.Tensor,
    frame_valid: torch.Tensor | None = None,
    sigma: torch.Tensor | float | None = None,
    *,
    lambda_dir: float = 1.0,
    lambda_mag: float = 1.0,
    tau0: float = 1.0,
    tau1: float = 2.5,
    w_motion: float = 1.0,
    w_static: float = 0.5,
    w_detail: float = 0.0,
    detail_sigma_pow: float = 1.0,
    mag_beta: float = 0.1,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict]:
    """计算 MDM-TL。返回 (loss, stats)。loss 是标量张量，已含各权重。

    x0hat / x0: [B,C,T,H,W]；frame_valid: [B,1,T,H,W] 或 None；sigma: 标量/张量。
    """
    assert x0hat.shape == x0.shape, f"shape 不一致 {x0hat.shape} vs {x0.shape}"
    if x0hat.shape[2] < 2:
        z = x0hat.sum() * 0.0
        return z, {"dir": 0.0, "mag": 0.0, "detail": 0.0, "w_detail": 0.0,
                   "motion_frac": 0.0}

    # 帧差：预测侧保留梯度，真值侧 detach
    dp = x0hat[:, :, 1:] - x0hat[:, :, :-1]
    dt = (x0[:, :, 1:] - x0[:, :, :-1]).detach()

    mf = _pair_mask(frame_valid, dp, dp[:, :1].shape)  # [B,1,T-1,H,W]

    # 逐位置 L2 范数（在通道维上）
    np_ = dp.pow(2).sum(dim=1, keepdim=True).add(eps).sqrt()   # [B,1,T-1,H,W]
    nt = dt.pow(2).sum(dim=1, keepdim=True).add(eps).sqrt()    # 真值侧

    # --- 方向：逐位置余弦 ---
    dot = (dp * dt).sum(dim=1, keepdim=True)
    cos = dot / (np_ * nt + eps)
    l_dir_pos = (1.0 - cos).clamp(0.0, 2.0)

    # --- 幅值：log 域 SmoothL1 ---
    l_mag_pos = F.smooth_l1_loss(torch.log(np_), torch.log(nt),
                                 reduction="none", beta=mag_beta)

    # --- 运动置信度（真值幅度，stopgrad）---
    denom = max(float(tau1) - float(tau0), 1e-6)
    M = ((nt - float(tau0)) / denom).clamp(0.0, 1.0).detach()

    # --- 静止区：直接匹配帧差 ---
    l_static_pos = F.smooth_l1_loss(dp, dt, reduction="none",
                                    beta=mag_beta).mean(dim=1, keepdim=True)

    # L_motion 与 L_static 独立加权（严格对应公式，w_static 不能失效）
    l_motion_pos = M * (float(lambda_dir) * l_dir_pos
                        + float(lambda_mag) * l_mag_pos)
    l_static_pos = (1.0 - M) * l_static_pos
    msum = mf.sum().clamp_min(1.0)
    l_motion = (l_motion_pos * mf).sum() / msum
    l_static = (l_static_pos * mf).sum() / msum

    # --- 细节保护 ---
    detail_val = 0.0
    w_det = 0.0
    l_detail = x0hat.sum() * 0.0
    if w_detail > 0:
        hp = _lap(x0hat)
        ht = _lap(x0).detach()
        l_det_raw = F.smooth_l1_loss(hp, ht, reduction="none", beta=mag_beta)
        if frame_valid is not None:
            mfd = frame_valid[..., :, 1:-1, 1:-1].to(l_det_raw.dtype)
        else:
            mfd = torch.ones_like(l_det_raw[:, :1])
        mfd_sum = mfd.sum().clamp_min(1.0)
        l_detail = (l_det_raw.mean(dim=1, keepdim=True) * mfd).sum() / mfd_sum
        if sigma is None:
            s = 0.5
        elif torch.is_tensor(sigma):
            s = float(sigma.detach().float().mean())
        else:
            s = float(sigma)
        w_det = float(w_detail) * max(0.0, 1.0 - s) ** float(detail_sigma_pow)
        detail_val = float(l_detail.detach())

    total = (float(w_motion) * l_motion
             + float(w_static) * l_static
             + (w_det * l_detail if w_det > 0 else 0.0))

    stats = {
        "dir": float(l_dir_pos.detach().mean()),
        "mag": float(l_mag_pos.detach().mean()),
        "detail": detail_val,
        "w_detail": w_det,
        "motion_frac": float(M.mean()),
        "l_motion": float(l_motion.detach()),
        "l_static": float(l_static.detach()),
    }
    return total, stats
