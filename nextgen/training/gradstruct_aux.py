"""高频空间结构一致性损失（2026-12-15，默认关，PYRAGATE_NG_GRADSTRUCT=1 开）。

因果证据（2026-12-15 闭合）：
  - teacher-forcing σ=0.85 预测 x0hat 的高频残差空间自相关 = −0.07，
    真图 = +0.60；低频布局 cos 0.97（布局早学好）。
  - 因果交换实验：pred_low+true_high → 清晰人像；true_low+pred_high → 彩噪。
    证明高频空间结构是成像的充分且必要因素。
  - PatchVarLoss 只约束高频"幅度"（ratio），已证伪（放大到 5x 仍清晰）；
    MUPA 主损失在 v 空间逐点 Huber，无任何空间结构项 → 高频退化为随机噪声。

本损失作用在 x0hat 空间，约束 ∇_HW x0hat 与 ∇_HW x0 一致：
梯度算子是空间高通+相关，直接逼高频有边缘/纹理结构，而非随机噪声。
用真图梯度能量归一化得到"相对误差"，避免高频能量小被主 loss 淹没。

零新增参数、零 buffer。可回滚：PYRAGATE_NG_GRADSTRUCT=0 完全等价旧路径。
"""
from __future__ import annotations

import os
import torch


def gradstruct_enabled() -> bool:
    return os.environ.get("PYRAGATE_NG_GRADSTRUCT", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def _spatial_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B,C,T,H,W] 的 H/W 一阶差分（前向差分），等价空间高通。"""
    gh = x[..., 1:, :] - x[..., :-1, :]
    gw = x[..., :, 1:] - x[..., :, :-1]
    return gh, gw


class GradStructAux:
    def __init__(self):
        self.u_min = float(os.environ.get("PYRAGATE_NG_GRADSTRUCT_U_MIN", "0.6") or 0.6)
        self.weight = float(os.environ.get("PYRAGATE_NG_GRADSTRUCT_W", "0.5") or 0.5)
        self.on = gradstruct_enabled()

    def __call__(self, v_pred: torch.Tensor, x_u: torch.Tensor,
                 x0: torch.Tensor, sigma: torch.Tensor, want_detail: bool = False):
        if not self.on:
            return None, {}
        # x0hat = x_u - u·v（本项目 x_u=(1-u)x0+u·eps）
        v = v_pred.float()
        u = sigma.float().reshape(-1)
        mask = (u >= self.u_min)
        if not bool(mask.any()):
            return None, {}
        uf = u.view(-1, *([1] * (v.dim() - 1)))
        x0hat = x_u.float() - uf * v
        x0f = x0.float()

        ph_h, ph_w = _spatial_grad(x0hat)
        th_h, th_w = _spatial_grad(x0f)
        denom = (th_h.pow(2).mean() + th_w.pow(2).mean()).clamp_min(1e-6)
        num = (ph_h - th_h).pow(2).mean() + (ph_w - th_w).pow(2).mean()
        rel = num / denom

        per_sample = rel.reshape(v.shape[0], -1).mean(dim=1) if rel.dim() > 1 else rel
        loss = (per_sample * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
        loss = loss * self.weight
        # 不用 torch.isfinite（触发同步）；nan_to_num 保证出口有限
        loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
        detail = {}
        if want_detail:
            detail = {
                "gradstruct_loss": float(loss.detach()),
                "n_masked": int(mask.sum()),
                "grad_ratio": float((num.detach() / denom.detach()).sqrt()),
            }
        return loss, detail
