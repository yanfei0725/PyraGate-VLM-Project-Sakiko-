"""patch 内/间方差配平损失（2026-12-14）。

诊断证据：step10600 在 σ=1 时 x0hat 的 patch 内方差是真值 3.17 倍、
patch 间方差只有 0.15 倍——能量被塞进 patch 内部高频，而不是 patch 之间的布局。
本损失对 log(预测/真值) 的方差比做 Huber 惩罚，零参数，不建网络。

默认关（2026-12-15 修正：此前文档误写"默认开"，实际 config.patchvar_on=False
且开关错放 rollback_map 导致 env=1 都开不了，B1–B7 一直是空变量）。显式开
PYRAGATE_NG_PATCHVAR=1；权重 PYRAGATE_NG_PATCHVAR_LAMBDA、起始 PYRAGATE_NG_PATCHVAR_SIGMA_START。
"""
from __future__ import annotations

import torch


class PatchVarLoss:
    def __init__(self, cfg):
        self.on = bool(getattr(cfg, "patchvar_on", True))
        self.lam = float(getattr(cfg, "patchvar_lambda", 0.05))
        self.delta = float(getattr(cfg, "patchvar_delta", 0.5))
        self.s0 = float(getattr(cfg, "patchvar_sigma_start", 0.30))
        self.pf = int(getattr(cfg, "patch_t", 1))
        self.ph = int(getattr(cfg, "patch_h", 2))
        self.pw = int(getattr(cfg, "patch_w", 2))

    def __call__(self, xt: torch.Tensor, v: torch.Tensor, x0: torch.Tensor,
                 sigma: torch.Tensor, want_detail: bool = False):
        if not self.on:
            return None, {}
        u0 = sigma.float().reshape(-1)
        sv = u0.view(-1, *([1] * (xt.dim() - 1)))
        # 线性路径 xt=(1-u)x0+u eps、v*=eps-x0 ⇒ x0hat = xt - u*v（代数一致）
        x0hat = xt.float() - sv * v.float()
        pf, ph, pw = self.pf, self.ph, self.pw
        b, c, f, h, w = x0.shape
        nf, nh, nw = f // pf, h // ph, w // pw
        pp = x0hat.reshape(b, c, nf, pf, nh, ph, nw, pw)
        tp = x0.float().reshape(b, c, nf, pf, nh, ph, nw, pw)
        pm, tm = pp.mean(dim=(5, 6, 7)), tp.mean(dim=(5, 6, 7))
        pwv = pp.var(dim=(5, 6, 7), unbiased=False).mean()
        twv = tp.var(dim=(5, 6, 7), unbiased=False).mean()
        pbv = pm.var(dim=(3, 4), unbiased=False).mean()
        tbv = tm.var(dim=(3, 4), unbiased=False).mean()
        eps = 1e-6
        r_in = ((pwv + eps) / (twv + eps)).log()
        r_bt = ((pbv + eps) / (tbv + eps)).log()

        def hub(z):
            a = z.abs()
            return torch.where(a <= self.delta, 0.5 * z * z,
                               self.delta * (a - 0.5 * self.delta))

        ramp = ((u0 - self.s0) / max(1e-3, 1.0 - self.s0)).clamp(0.0, 1.0).mean()
        loss = self.lam * ramp * (hub(r_in) + hub(r_bt))
        detail = {}
        if want_detail:
            detail["patchvar_ratio_in"] = float((pwv / twv.clamp_min(eps)).item())
            detail["patchvar_ratio_between"] = float((pbv / tbv.clamp_min(eps)).item())
        return loss, detail
