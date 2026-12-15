"""高噪段 x-prediction 辅助目标（2026-12-15，默认关，PYRAGATE_NG_XPRED_AUX=1 开）。

论文证据（RiT / JiT）：v-pred 在高噪段有带宽冲突，x-pred 更稳（FID 40 vs 149）。
本项目时间参数化：x_u = (1-u)·x0 + u·eps，target_v = eps - x0。
因此从 v 派生 x0hat 的正确公式是：
    x0hat = x_u - u·v          （不是 x_u-(1-u)·v）
x0 loss 与 v loss 平方误差等价的权重是 1/u²：
    ||vhat - v||² = ||x0hat - x0||² / u²

只在 u >= u_min（默认 0.7）生效：低噪段主 v-pred 已很强（cos_full 0.98），
不需要 x-pred 干扰；高噪段才是条件均值收缩的重灾区。

零新增参数、零 buffer；可回滚：PYRAGATE_NG_XPRED_AUX=0 完全等价旧路径。
"""
from __future__ import annotations

import os
import torch


def xpred_enabled() -> bool:
    return os.environ.get("PYRAGATE_NG_XPRED_AUX", "0").strip().lower() in {
        "1", "true", "yes", "on"}


class XPredAux:
    def __init__(self):
        self.u_min = float(os.environ.get("PYRAGATE_NG_XPRED_U_MIN", "0.7") or 0.7)
        self.weight = float(os.environ.get("PYRAGATE_NG_XPRED_W", "0.5") or 0.5)
        self.on = xpred_enabled()

    def __call__(self, v_pred: torch.Tensor, x_u: torch.Tensor,
                 x0: torch.Tensor, sigma: torch.Tensor, want_detail: bool = False):
        """Return (loss_or_None, detail_dict).

        v_pred: 模型速度输出 [B,C,T,H,W]
        x_u:    加噪输入 xt = (1-u)x0+u·eps（与 v_pred 同 shape）
        x0:     干净样本（同 shape）
        sigma:  [B] 噪声水平 u
        """
        if not self.on:
            return None, {}
        v = v_pred.float()
        u = sigma.float().reshape(-1)
        mask = (u >= self.u_min)
        if not bool(mask.any()):
            return None, {}
        uf = u.view(-1, *([1] * (v.dim() - 1)))
        # ★ 正确公式：x0hat = x_u - u·v（本项目 x_u=(1-u)x0+u·eps）
        x0hat = x_u.float() - uf * v
        # 1/u² 权重，clamp 防止 u→0 爆炸（这里 u>=0.7 本就安全）
        w = (1.0 / (uf * uf)).clamp(max=100.0)
        resid2 = (x0hat - x0.float()).pow(2)
        per_sample = (resid2 * w).reshape(v.shape[0], -1).mean(dim=1)
        loss = (per_sample * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
        loss = loss * self.weight
        if not torch.isfinite(loss):
            return None, {"nonfinite": True}
        detail = {}
        if want_detail:
            detail = {
                "xpred_loss": float(loss.detach()),
                "n_masked": int(mask.sum()),
                "x0hat_cos": float(torch.nn.functional.cosine_similarity(
                    x0hat[mask].reshape(-1), x0.float()[mask].reshape(-1),
                    dim=0, eps=1e-8).item()),
            }
        return loss, detail
