# -*- coding: utf-8 -*-
"""Self-Refining Video Sampling (arXiv 2601.18577, ICML 2026) —— L2 步内自审，纯 PyTorch.

把预训练 flow-matching 模型当作时间条件去噪自编码器 (DAE)，在同一噪声层级 σ 内
执行 Predict-and-Perturb (P&P) 内循环 K 次 (2~3), 把 z_t 推向数据流形, 再交给
外层 ODE 求解器做下一步 —— 与 L1 积分规则正交, 不改步间公式。

Predict : x0 = model(z, σ)                         (去噪到干净端点)
Perturb : z' = (1-σ)·x0 + σ·ε,  ε~N(0,I)           (同 σ 级重新加噪)
Uncertainty-aware (零额外 NFE):
    U = |x0^(k) - x0^(k+1)|  (逐元素 l1 自不一致度)
    mask = U > τ  (τ 取 U 的分位数, 自适应 σ 尺度)
    只在 mask 区域采纳 P&P 更新, 抑制静态背景过饱和/简化。

全程 torch.no_grad(): 无反向, 显存与基线相同, 仅多 K 次 NFE/触发步。
"""
from __future__ import annotations

import torch


def to_d(x: torch.Tensor, sigma: torch.Tensor, denoised: torch.Tensor) -> torch.Tensor:
    while sigma.dim() < x.dim():
        sigma = sigma.unsqueeze(-1)
    return (x - denoised) / sigma


def self_refine_step(model, x: torch.Tensor, sigma_hat, extra_args: dict,
                     K: int = 2, tau_quantile: float = 0.5,
                     fixed_eps: bool = False, generator=None,
                     mask_mode: str = "element"):
    """在固定噪声层级 sigma_hat 内做 K 次 P&P 自审, 返回 refined x 与诊断 stats.

    model: KSamplerX0Inpaint (已含 CFG + I2V denoise_mask), 调用 model(x, σ*s_in, **extra_args)。
    K: P&P 内循环次数 (2~3)。
    tau_quantile: 不确定度阈值分位数 (0.5=中位数; 越低越保守只精修最不确定区)。
    fixed_eps: True 时 K 轮复用同一扰动噪声 (自洽定点), False 每轮独立采样。
    mask_mode: "element"(逐元素) | "patch"(局部 2x2 空间均值, 更稳)。
    """
    s_in = x.new_ones([x.shape[0]])
    sigma_in = sigma_hat * s_in
    sig_val = float(sigma_hat)
    z_orig = x
    x0_prev = None
    eps_fixed = None
    U_last = None
    stats = {"K": K, "sigma": round(sig_val, 4)}

    with torch.no_grad():
        for k in range(K):
            x0 = model(x, sigma_in, **extra_args)          # Predict
            if fixed_eps:
                if eps_fixed is None:
                    eps_fixed = torch.randn_like(x)
                eps = eps_fixed
            else:
                eps = torch.randn_like(x)
            # Perturb: (1-σ)·x0 + σ·ε
            x_pert = (1.0 - sig_val) * x0 + sig_val * eps
            if x0_prev is not None:
                U = (x0 - x0_prev).abs()                    # 自不一致度 (零额外 NFE)
                if mask_mode == "patch":
                    U = U.reshape(*U.shape[:-2], U.shape[-2] // 2, 2, U.shape[-1] // 2, 2).mean(dim=(-3, -1))
                    U = U.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
                U_last = U
                tau = torch.quantile(U.float().flatten(), float(tau_quantile))
                mask = (U >= tau).to(x.dtype)
                # 只在不确定区域采纳 P&P; 确定区域回到原 z_orig 避免过精修
                x = mask * x_pert + (1.0 - mask) * z_orig
                if k == K - 1:
                    stats["tau"] = float(tau)
                    stats["mask_frac"] = float(mask.float().mean())
                    stats["U_mean"] = float(U.float().mean())
            else:
                x = x_pert
            x0_prev = x0

    if U_last is not None:
        stats["delta_norm"] = float((x.float() - z_orig.float()).norm() / (z_orig.float().norm() + 1e-8))
    return x, stats


def sample_euler_self_refine(
    model, x: torch.Tensor, sigmas: torch.Tensor,
    extra_args=None, callback=None, disable=False,
    start_step: int = 0, guided_steps: int = 3,
    K: int = 2, tau_quantile: float = 0.5,
    fixed_eps: bool = False, mask_mode: str = "element", log=None,
):
    """Euler 采样 + L2 Self-Refining: 在 [start_step, start_step+guided_steps) 步
    每步先做 K 次 P&P 步内自审得 z_t*, 再走标准 euler 步。
    """
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total = len(sigmas) - 1
    for i in range(total):
        sigma_hat = sigmas[i]
        if start_step <= i < start_step + guided_steps:
            x, st = self_refine_step(model, x, sigma_hat, extra_args, K=K,
                                     tau_quantile=tau_quantile, fixed_eps=fixed_eps,
                                     mask_mode=mask_mode)
            if log is not None:
                rec = {"step": i}; rec.update(st); log.append(rec)
        with torch.no_grad():
            denoised = model(x, sigma_hat * s_in, **extra_args)
            d = to_d(x, sigma_hat, denoised)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})
        x = x + d * (sigmas[i + 1] - sigma_hat)
    return x


def _selftest():
    torch.manual_seed(0)
    C, F, H, W = 16, 5, 8, 8
    x = torch.randn(1, C, F, H, W)
    # mock DAE: 把输入往一个固定 clean target 收缩 + 依赖 σ 的加噪
    target = torch.randn_like(x)
    sigma = 0.4
    class MockModel:
        def __call__(self, z, s, **kw):
            # 去噪器: (1-σ)*clean + 收缩项; 返回 x0 估计
            return 0.8 * target + 0.2 * z
    m = MockModel()
    xr, st = self_refine_step(m, x, sigma, {}, K=2, tau_quantile=0.5)
    assert xr.shape == x.shape
    # 不确定度 mask 下 should 更接近 target
    e0 = (x - target).norm().item()
    er = (xr - target).norm().item()
    assert 0.0 < st["mask_frac"] < 1.0, st
    assert er < e0, (e0, er)
    print(f"[self_refining_p0] selftest PASS: delta_norm={st['delta_norm']:.5f} "
          f"mask_frac={st['mask_frac']:.3f} tau={st['tau']:.5f} err {e0:.4f}->{er:.4f}")


if __name__ == "__main__":
    _selftest()
