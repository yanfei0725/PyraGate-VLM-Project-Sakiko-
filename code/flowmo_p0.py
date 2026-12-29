# -*- coding: utf-8 -*-
"""FlowMo (arXiv 2506.01144, NeurIPS 2025) 免训练 patch-wise 时序方差引导 —— 纯 PyTorch 核心.

论文算法 (Algorithm 1, 式 2/3/8/9)，注意与 README 误引的 arXiv 2309.03884 区分：
  1. 去偏算子 Δ: 对 CFG 后速度/预测 u ∈ R^{C×F×H×W}，相邻帧逐元素 l1 差
       (Δu)_{f,w,h,c} = | u_{f+1,w,h,c} - u_{f,w,h,c} |           (式 2)
  2. patch-wise 时间方差: σ²_{w,h,c} = Var_{f∈[F-1]}[ (Δu)_{f,w,h,c} ]  (式 3, unbiased=False)
  3. 通道平均 coherence score: s_{w,h} = (1/C) Σ_c σ²_{w,h,c}          (式 7)
  4. FlowMo loss: L = max_{w,h} s_{w,h}                                 (式 8)
  5. 梯度更新当前 latent: z ← z - η ∇_z L                              (式 9)
     (论文用 Adam, η=0.005；本实现提供等价的相对步长口径 eta_rel，避免 bf16 梯度尺度失控)
  6. 更新 z 后重算 CFG 预测，再做标准 denoising step。

与官方 motion_optimizer.py 的 calculate_motion_variance 逐位等价：
  官方把 [C,F,H*W] permute 成 [F,H*W,C]，逐帧差 |cur-prev| stack 成 [F-1,H*W,C]，
  var(dim=0, unbiased=False) -> [H*W,C]，mean(dim=-1) -> [H*W]，最后 max。
"""
from __future__ import annotations

import math
import os
import torch


def flowmo_loss_and_score(u: torch.Tensor, patch: int = 1, return_score: bool = False):
    """返回 FlowMo loss (标量) 与可选 patch score 图 [H,W].

    u: [C,F,H,W] 或 [B,C,F,H,W] 的 CFG 后预测 (denoised / velocity / noise_pred 均可，
       论文口径为 velocity u_θ,t；相邻帧差消去共同外观)。
    严格复刻官方 calculate_motion_variance：movement = |Δu|，沿 F-1 帧维算方差，
    通道平均，空间取 max。
    """
    squeeze_b = False
    if u.dim() == 5:
        assert u.shape[0] == 1, f"FlowMo 目前按单 batch 实现, 收到 {u.shape}"
        u = u[0]
        squeeze_b = True
    assert u.dim() == 4, f"需要 [C,F,H,W] 或 [1,C,F,H,W], 收到 {tuple(u.shape)}"
    C, F, H, W = u.shape
    assert F >= 2, f"至少需要 2 帧, 收到 F={F}"

    # 转 [F, H*W, C] 与官方一致
    lat = u.reshape(C, F, H * W).permute(1, 2, 0).float()  # [F, HW, C]
    cur, prev = lat[1:], lat[:-1]                           # [F-1, HW, C]
    motion = (cur - prev).abs()                             # 逐元素 l1 差 (式 2)
    if patch > 1:
        # 尺寸不能被 patch 整除时末端 replicate 补边，不静默丢弃残差尾部
        ph, pw = math.ceil(H / patch), math.ceil(W / patch)
        pad_h, pad_w = ph * patch - H, pw * patch - W
        m4 = motion.reshape(F - 1, H, W, C)
        if pad_h or pad_w:
            m4 = torch.nn.functional.pad(m4, (0, 0, 0, pad_w, 0, pad_h), mode="replicate")
        motion = m4.reshape(F - 1, ph, patch, pw, patch, C).mean(dim=(2, 4))
    else:
        ph, pw = H, W
    var_t = motion.var(dim=0, unbiased=False)               # [HW', C] 式 3
    score = var_t.mean(dim=-1)                              # [HW'] 式 7
    loss = score.max()                                      # 式 8
    if return_score:
        return loss, score.reshape(ph, pw)
    return loss, (squeeze_b, (ph, pw))


def flowmo_loss(u: torch.Tensor, patch: int = 1) -> torch.Tensor:
    """仅返回标量 loss（可微）。"""
    return flowmo_loss_and_score(u, patch=patch)[0]


def flowmo_relative_step(x: torch.Tensor, grad: torch.Tensor, eta_rel: float):
    """z ← z - η g, η = eta_rel * ||z|| / (||g|| + eps) (相对步长口径, 同 tedio_relative_step)."""
    g = grad.float()
    xf = x.float()
    gn = g.norm()
    if not torch.isfinite(gn) or float(gn) <= 0.0:
        return x, 0.0  # 保持 (x, eta) 二元组签名，与 sample_euler_flowmo 解包一致
    eta = float(eta_rel) * float(xf.norm()) / (float(gn) + 1e-12)
    return (xf - eta * g).to(x.dtype), float(eta)


def flowmo_shrink(denoised: torch.Tensor, strength: float = 0.0,
                  mode: str = "laplacian", norm: str = "max",
                  exclude_first: bool = True, patch: int = 1):
    """【B 档：免梯度显式方差收缩】对 CFG 后 denoised 的 patch-wise 高时间方差分量
    往时间平滑方向显式收缩，零反向 / 零额外 NFE / 显存不变。

    思想来自 FlowMo 的 appearance-debiased 时间表示 + patch-wise 时间方差：
      1. Δ = |d_{f+1} - d_f| (逐元素 l1, 消去共同外观)         [B,C,F-1,H,W]
      2. s_{h,w} = mean_c Var_f[Δ]  (patch-wise 时间方差)       [B,H,W]
      3. α_{h,w} = strength * norm(s)  高方差 patch 收缩更多
      4. 目标 d_smooth = 相邻帧均值(laplacian) 或 时间均值(mean)
      5. d' = d + α * (d_smooth - d)
    strength=0 逐位透传；exclude_first=True 保护首帧 (I2V 锚定)。
    """
    if strength <= 0.0:
        return denoised, None
    B, C, F, H, W = denoised.shape
    d = denoised.float()
    diff = (d[:, :, 1:] - d[:, :, :-1]).abs()                 # [B,C,F-1,H,W]
    var_t = diff.var(dim=2, unbiased=False)                    # [B,C,H,W]
    s = var_t.mean(dim=1)                                      # [B,H,W]
    if patch > 1:
        ph, pw = math.ceil(H / patch), math.ceil(W / patch)
        pad_h, pad_w = ph * patch - H, pw * patch - W
        s4 = s.reshape(B, H, W)
        if pad_h or pad_w:
            s4 = torch.nn.functional.pad(s4, (0, pad_w, 0, pad_h), mode="replicate")
        s = s4.reshape(B, ph, patch, pw, patch).mean(dim=(2, 4))
    else:
        ph, pw = H, W
    # 归一化权重到 [0,1]
    if norm == "max":
        w = s / (s.amax(dim=(1, 2), keepdim=True) + 1e-8)     # 忠实论文 max: 只动最不一致 patch
    elif norm == "sqrt":
        r = s.sqrt()
        w = r / (r.mean(dim=(1, 2), keepdim=True) + 1e-8)
        w = w.clamp(max=3.0) / 3.0
    elif norm == "unit":
        w = torch.ones_like(s)
    else:
        raise ValueError(f"unknown norm {norm!r}")
    alpha = (float(strength) * w).clamp(max=1.0)              # [B,ph,pw]
    if patch > 1:
        alpha = alpha.repeat_interleave(patch, dim=1).repeat_interleave(patch, dim=2)[:, :H, :W]
    # 时间平滑目标
    if mode == "laplacian":
        sm = d.clone()
        if F >= 3:
            sm[:, :, 1:-1] = 0.5 * (d[:, :, :-2] + d[:, :, 2:])
            sm[:, :, 0] = d[:, :, 1]
            sm[:, :, -1] = d[:, :, -2]
        else:
            sm = d.mean(dim=2, keepdim=True).expand_as(d)
    elif mode == "mean":
        sm = d.mean(dim=2, keepdim=True).expand_as(d)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    out = d + alpha[:, None, None, :, :] * (sm - d)
    if exclude_first:
        out[:, :, 0] = d[:, :, 0]
    stats = {"s_mean": float(s.mean()), "s_max": float(s.amax()),
             "alpha_mean": float(alpha.mean()), "alpha_max": float(alpha.amax()),
             "rel_delta": float((out - d).norm() / (d.norm() + 1e-8))}
    return out.to(denoised.dtype), stats


def to_d(x: torch.Tensor, sigma: torch.Tensor, denoised: torch.Tensor) -> torch.Tensor:
    """与 comfy.k_diffusion.sampling.to_d 逐位一致: (x - denoised)/sigma."""
    while sigma.dim() < x.dim():
        sigma = sigma.unsqueeze(-1)
    return (x - denoised) / sigma


class grad_checkpoint_ctx:
    """临时给 diffusion_model.blocks 装逐 block 梯度检查点 (use_reentrant=False),
    __exit__ 彻底还原。仅用于 FlowMo 反向，冻结权重与 eval 前向语义不变。
    checkpoint 反向重算时 forward pre/post hook 仍会触发 (grid hook 幂等)。
    """
    def __init__(self, blocks):
        self.blocks = list(blocks)
        self.origs = None

    def __enter__(self):
        from torch.utils.checkpoint import checkpoint
        self.origs = [b.forward for b in self.blocks]
        for b, orig in zip(self.blocks, self.origs):
            def make(orig_f):
                def ck(x, e, freqs, context, context_img_len=257, transformer_options={}):
                    def fn(x_, e_, fr_, cx_):
                        return orig_f(x_, e_, fr_, cx_,
                                      context_img_len=context_img_len,
                                      transformer_options=transformer_options)
                    return checkpoint(fn, x, e, freqs, context, use_reentrant=False)
                return ck
            b.forward = make(orig)
        return self

    def __exit__(self, *exc):
        for b, orig in zip(self.blocks, self.origs):
            b.forward = orig
        return False


def flowmo_grad_at(model, x: torch.Tensor, sigma_hat, extra_args: dict,
                   patch: int = 1, use_velocity: bool = True,
                   cfg_only: bool = True, blocks=None):
    """对当前 z_t 计算 ∇_{z_t} L_FlowMo (完整前向 + forward 外反向).

    model: KSamplerX0Inpaint (inner_model 为 CFGGuider).
      cfg_only=True 时临时把 cfg 设 1.0 只跑条件分支 (省一半前向/显存, 同 TeDiO 口径);
      cfg_only=False 用真实 CFG (忠实论文 Algorithm 1 的 CFG velocity).
    use_velocity=True 时对 to_d(x,σ,denoised)=(x-denoised)/σ 算 Δu (论文 u_θ,t 口径,
      去掉输入 x 的直接帧差); False 则直接对 denoised(x0 预测) 算 Δu.
    返回 (grad [同 x 形状/float32], stats dict).
    """
    import time
    guider = getattr(model, "inner_model", None)
    old_cfg = getattr(guider, "cfg", None)
    s_in = x.new_ones([x.shape[0]])
    xg = x.detach().requires_grad_(True)
    if cfg_only and guider is not None:
        guider.cfg = 1.0
    t0 = time.time()
    ck = grad_checkpoint_ctx(blocks) if blocks else None
    # _infer_accel 的 comfy_kitchen.apply_rope1 无反向公式 -> 梯度前向期间切回可微 PyTorch RoPE
    import comfy.ldm.wan.model as wm
    orig_rope = wm.apply_rope1
    fallback_rope = getattr(wm, "_orig_apply_rope1", None)
    if fallback_rope is not None:
        wm.apply_rope1 = fallback_rope
    try:
        if ck is not None:
            ck.__enter__()
        _mem = os.environ.get("FLOWMO_MEM", "0") == "1"
        with torch.enable_grad():
            denoised = model(xg, sigma_hat * s_in, **extra_args)
            if _mem:
                print(f"  [flowmo-mem] after fwd: alloc={torch.cuda.memory_allocated()/1024**3:.2f}GB", flush=True)
            u = to_d(xg, sigma_hat, denoised) if use_velocity else denoised
            L, score = flowmo_loss_and_score(u, patch=patch, return_score=True)
            if _mem:
                print(f"  [flowmo-mem] after loss: alloc={torch.cuda.memory_allocated()/1024**3:.2f}GB", flush=True)
            gx, = torch.autograd.grad(L, xg)
            if _mem:
                print(f"  [flowmo-mem] after grad: alloc={torch.cuda.memory_allocated()/1024**3:.2f}GB", flush=True)
    finally:
        if ck is not None:
            ck.__exit__()
        wm.apply_rope1 = orig_rope
        if guider is not None and old_cfg is not None:
            guider.cfg = old_cfg
    gx = gx.detach()
    stats = {
        "L": float(L.detach()),
        "score_mean": float(score.mean().detach()),
        "score_max": float(score.max().detach()),
        "g_norm": float(gx.float().norm()),
        "g_finite": bool(torch.isfinite(gx).all()),
        "fwd_bwd_s": round(time.time() - t0, 3),
    }
    return gx, stats


def sample_euler_flowmo(
    model, x: torch.Tensor, sigmas: torch.Tensor,
    extra_args=None, callback=None, disable=False,
    start_step: int = 0, guided_steps: int = 6, niters: int = 1,
    eta_rel: float = 0.005, patch: int = 1, use_velocity: bool = True,
    cfg_only: bool = True, blocks=None, log=None,
):
    """Euler 采样 + FlowMo L3 梯度引导：在 [start_step, start_step+guided_steps) 步
    每步做 niters 次 z_t <- z_t - η ∇_{z_t} L_FlowMo (相对步长), 再走标准 euler 步.
    """
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total = len(sigmas) - 1
    for i in range(total):
        sigma_hat = sigmas[i]
        if start_step <= i < start_step + guided_steps:
            for it in range(niters):
                gx, info = flowmo_grad_at(model, x, sigma_hat, extra_args,
                                          patch=patch, use_velocity=use_velocity,
                                          cfg_only=cfg_only, blocks=blocks)
                z_before = x
                x, eta = flowmo_relative_step(x, gx, eta_rel)
                rec = {"step": i, "iter": it, "sigma": float(sigma_hat)}
                rec.update(info); rec["eta"] = eta
                rec["rel_step"] = float((x.float() - z_before.float()).norm() / (z_before.float().norm() + 1e-12))
                if log is not None:
                    log.append(rec)
                del gx
        with torch.no_grad():
            denoised = model(x, sigma_hat * s_in, **extra_args)
            d = to_d(x, sigma_hat, denoised)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})
        x = x + d * (sigmas[i + 1] - sigma_hat)
    return x


def _selftest():
    torch.manual_seed(0)
    C, F, H, W = 48, 9, 30, 44
    u = torch.randn(C, F, H, W, requires_grad=True)

    # 与官方 motion_optimizer.calculate_motion_variance 逐位对照
    lat = u.permute(1, 2, 3, 0)                       # [F,H,W,C]
    frames = [torch.abs(lat[i] - lat[i - 1]) for i in range(1, F)]
    mt = torch.stack(frames, dim=0)                   # [F-1,H,W,C]
    mv = mt.var(dim=0, unbiased=False).mean(dim=-1)   # [H,W]
    L_ref = mv.max()

    L, info = flowmo_loss_and_score(u, return_score=True)
    assert torch.allclose(L, L_ref, atol=1e-6), (float(L), float(L_ref))
    assert info.shape == (H, W)
    assert torch.allclose(info, mv, atol=1e-6)
    float(L.detach())

    # 梯度有限差分：在 argmax patch 所在帧取一个非零梯度元素
    u2 = u.detach().clone().requires_grad_(True)
    L2 = flowmo_loss(u2)
    L2.backward()
    gmap = u2.grad.abs().sum(dim=(1, 2, 3))            # [C] 找出有梯度的通道
    c_idx = int(gmap.argmax())
    hw_idx = int((flowmo_loss_and_score(u.detach(), return_score=True)[1]).argmax())
    h_idx, w_idx = hw_idx // W, hw_idx % W
    f_idx = F - 1                                       # 最后一帧差 contrib 最大
    idx = (c_idx, f_idx, h_idx, w_idx)
    ga = u2.grad[idx].item()
    assert abs(ga) > 1e-8, f"选到零梯度元素 {idx}: ga={ga}"
    eps = 1e-3
    with torch.no_grad():
        up = u.detach().clone(); up[idx] += eps
        um = u.detach().clone(); um[idx] -= eps
        gn = (flowmo_loss(up).item() - flowmo_loss(um).item()) / (2 * eps)
    assert abs(gn - ga) < 5e-2 * (abs(gn) + 1.0), (idx, gn, ga)

    # 相对步长
    z = torch.randn(1, C, F, H, W)
    g = torch.randn_like(z)
    z2, eta = flowmo_relative_step(z, g, 0.01)
    rel = (z2.float() - z.float()).norm() / z.float().norm()
    assert abs(rel.item() - 0.01) < 1e-5, rel.item()

    # 免梯度收缩算子自检
    d = torch.randn(1, C, F, H, W)
    out0, _ = flowmo_shrink(d, strength=0.0)
    assert torch.equal(out0, d), "strength=0 必须逐位透传"
    out, st = flowmo_shrink(d, strength=0.5, mode="laplacian", norm="max")
    assert out.shape == d.shape
    assert torch.equal(out[:, :, 0], d[:, :, 0]), "exclude_first 必须保护首帧"
    assert 0.0 < st["rel_delta"] < 0.5, st
    # 高方差 patch 收缩更多：人为给某个 patch 加大时间抖动
    d2 = d.clone(); d2[:, :, :, 3, 5] += torch.randn(F) * 4.0
    out2, st2 = flowmo_shrink(d2, strength=0.5, mode="laplacian", norm="max")
    jitter_before = (d2[:, :, :, 3, 5][:, :, 1:] - d2[:, :, :, 3, 5][:, :, :-1]).abs().mean()
    jitter_after = (out2[:, :, :, 3, 5][:, :, 1:] - out2[:, :, :, 3, 5][:, :, :-1]).abs().mean()
    assert jitter_after < jitter_before, (jitter_before, jitter_after)

    print(f"[flowmo_p0] selftest PASS: L={float(L_ref.detach()):.6f} grad_auto={ga:.6f} "
          f"grad_num={gn:.6f} idx={idx} rel_step={rel.item():.5f} "
          f"shrink rel_delta={st['rel_delta']:.5f} jitter {float(jitter_before):.3f}->{float(jitter_after):.3f}")


if __name__ == "__main__":
    _selftest()
