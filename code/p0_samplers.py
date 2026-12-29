# -*- coding: utf-8 -*-
"""P0 免训练方案采样器接线: PhaseLock / TeDiO / Adaptive CFG.

设计纪律:
  * 不 import ComfyUI 顶层; 仅接受外部传入的 model 可调用对象 (KSamplerX0Inpaint).
  * TeDiO 的 loss/backward 必须在被截断的 forward 之外执行:
    在 forward 内重入 autograd.grad 在 ROCm 上会污染后续前向状态 (实测 NaN),
    改为 patched forward 只捕获 (q,k) 并抛 _StopForward, 回到外部再算 L 与 grad.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import torch

from tedio_p0 import tedio_loss, tedio_relative_step
from phaselock_delta import LatentDeltaGuidance


def to_d(x: torch.Tensor, sigma: torch.Tensor, denoised: torch.Tensor) -> torch.Tensor:
    """与 comfy.k_diffusion.sampling.to_d 逐位一致."""
    while sigma.dim() < x.dim():
        sigma = sigma.unsqueeze(-1)
    return (x - denoised) / sigma


# ------------------------------------------------------------------ PhaseLock
def sample_euler_phaselock(
    model: Callable,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args: Optional[Dict] = None,
    callback: Optional[Callable] = None,
    disable: bool = False,
    guide: Optional[LatentDeltaGuidance] = None,
    log: Optional[List[Dict]] = None,
):
    """Euler 采样 + PhaseLock Latent Delta Guidance (每步模型前注入残差)."""
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total = len(sigmas) - 1
    for i in range(total):
        sigma_hat = sigmas[i]
        rec = {"step": i, "sigma": float(sigma_hat)}
        if guide is not None:
            gnorm = None
            if guide.m_prior is not None:
                from phaselock_delta import latent_delta
                gnorm = float((guide.m_prior - latent_delta(x)).float().norm())
            x = guide.step(x, i, total)
            rec["g_norm"] = gnorm
            rec["x_norm"] = float(x.float().norm())
        if log is not None:
            log.append(rec)
        with torch.no_grad():
            denoised = model(x, sigma_hat * s_in, **extra_args)
            d = to_d(x, sigma_hat, denoised)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})
        x = x + d * (sigmas[i + 1] - sigma_hat)
    return x


# ---------------------------------------------------------------------- TeDiO
class _StopForward(Exception):
    pass


class _differentiable_backend:
    """TeDiO 梯度前向专用：临时切回可微后端，退出时完整还原，不污染后续推理步。

    解决 V1.0.3 全优化主链路与梯度的 4 个冲突：
      1. comfy.model_management.in_training=True -> wan.model.modulate 走可微
         torch.addcmul（避开 comfy_kitchen.adaln 无反向公式），apply_rope1 走可微 _apply_rope1；
      2. rope_fast 包装的 asp_x2 / sakiko_m85_attention._apply_rope1 临时还原为 _orig_apply_rope1；
      3. 清空跨 step K/V 缓存（梯度期命中旧缓存会污染状态/断梯度）；
      4. 由调用方按输入 T 动态推断 frames（见 unified_engine.apply_tedio）。
    """
    def __init__(self, model):
        self.model = model
        self.saved = {}

    def __enter__(self):
        import sys
        import comfy.model_management as mm
        self.saved["in_training"] = mm.in_training
        mm.in_training = True
        for mname in ("asp_x2", "sakiko_m85_attention"):
            m = sys.modules.get(mname)
            if m is not None and hasattr(m, "_orig_apply_rope1"):
                self.saved[mname] = m._apply_rope1
                m._apply_rope1 = m._orig_apply_rope1
        # 清 K/V 缓存：_infer_accel 与 cross_x1_cond 两类
        try:
            import _infer_accel as IA
            if hasattr(self.model, "model"):
                IA.clear_kv_cache(self.model.model)
        except Exception:
            pass
        try:
            import cross_x1_cond as CXC
            dm = getattr(getattr(self.model, "model", self.model), "diffusion_model", None)
            if dm is not None:
                for mod in dm.modules():
                    if hasattr(mod, "_kv_cache"):
                        mod._kv_cache = None
        except Exception:
            pass
        return self

    def __exit__(self, *exc):
        import sys
        import comfy.model_management as mm
        mm.in_training = self.saved.get("in_training", False)
        for mname in ("asp_x2", "sakiko_m85_attention"):
            if mname in self.saved:
                m = sys.modules.get(mname)
                if m is not None:
                    m._apply_rope1 = self.saved[mname]
        return False


def tedio_grad_at(
    model: Callable,
    x: torch.Tensor,
    sigma_hat,
    extra_args: Dict,
    attn_mod: torch.nn.Module,
    frames: int,
    num_heads: int,
    head_dim: int,
    topk: int = 1,
):
    """对当前 z_t 计算 ∇_{z_t} L_TeDiO (前缀截断前向 + forward 外反向).

    model: KSamplerX0Inpaint (inner_model 为 CFGGuider). 临时把 cfg 设 1.0 只跑条件分支.
    返回 (grad [同 x 形状/float32], stats dict).
    """
    guider = model.inner_model
    old_cfg = guider.cfg
    cap = {}
    orig_fwd = attn_mod.forward

    def patched(xx, freqs, transformer_options={}, _attn=attn_mod, _cap=cap):
        q, k, v, z = _attn._qkv_full(xx, freqs)
        _cap["qk"] = (q, k)
        raise _StopForward()

    xg = x.detach().requires_grad_(True)
    attn_mod.forward = patched
    guider.cfg = 1.0
    t0 = time.time()
    try:
        with _differentiable_backend(model), torch.enable_grad():
            model(xg, sigma_hat * torch.ones(x.shape[0], device=x.device), **extra_args)
    except _StopForward:
        pass
    finally:
        attn_mod.forward = orig_fwd
        guider.cfg = old_cfg
    fwd_s = time.time() - t0
    if "qk" not in cap:
        raise RuntimeError("TeDiO 截断未触发: 目标 block self_attn 未被调用")
    q, k = cap.pop("qk")
    L, info = tedio_loss(q, k, num_heads, head_dim, frames, topk=topk, return_stats=True)
    gx, = torch.autograd.grad(L, xg)
    gx = gx.detach()
    info = dict(info)
    info["g_norm"] = float(gx.float().norm())
    info["g_finite"] = bool(torch.isfinite(gx).all())
    info["fwd_bwd_s"] = round(time.time() - t0, 3)
    info["fwd_s"] = round(fwd_s, 3)
    return gx, info


def sample_euler_tedio(
    model: Callable,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args: Optional[Dict] = None,
    callback: Optional[Callable] = None,
    disable: bool = False,
    attn_mod: Optional[torch.nn.Module] = None,
    frames: int = 9,
    num_heads: int = 24,
    head_dim: int = 128,
    topk: int = 1,
    guided_steps: int = 3,
    niters: int = 3,
    eta_rel: float = 0.01,
    start_step: int = 0,
    log: Optional[List[Dict]] = None,
):
    """Euler 采样 + TeDiO: 在 [start_step, start_step+guided_steps) 步每步做 niters 次 z_t <- z_t - η∇L_TeDiO."""
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total = len(sigmas) - 1
    for i in range(total):
        sigma_hat = sigmas[i]
        if start_step <= i < start_step + guided_steps:
            for it in range(niters):
                gx, info = tedio_grad_at(model, x, sigma_hat, extra_args, attn_mod,
                                         frames, num_heads, head_dim, topk=topk)
                z_before = x
                x = tedio_relative_step(x, gx, eta_rel)
                if log is not None:
                    rec = {"step": i, "iter": it, "sigma": float(sigma_hat)}
                    rec.update(info)
                    rec["rel_step"] = float((x.float() - z_before.float()).norm() / (z_before.float().norm() + 1e-12))
                    log.append(rec)
                del gx
        with torch.no_grad():
            denoised = model(x, sigma_hat * s_in, **extra_args)
            d = to_d(x, sigma_hat, denoised)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})
        x = x + d * (sigmas[i + 1] - sigma_hat)
    return x


# -------------------------------------------------------------- Adaptive CFG
def eps_from_denoised_flow(x: torch.Tensor, x0_pred: torch.Tensor, sigma: float) -> torch.Tensor:
    """flow matching: x_t = (1-σ)x0 + σε  =>  ε̂ = (x_t - x0_pred)/σ + x0_pred."""
    s = max(float(sigma), 1e-6)
    return (x - x0_pred) / s + x0_pred


def make_adaptive_cfg_function(thr: float, log: List[Dict], force_active: bool = False,
                               activate_after_step: Optional[int] = None):
    """Adaptive CFG (arXiv 2610.13369 Algorithm 1) 的 ComfyUI sampler_cfg_function.

    规则 (按式 (26)-(27) 与 Algorithm 1, 等价化简):
      d(t) = mean(ε̂_c²) - mean(ε̂_∅²)  (per-dim 均方范数差, B=1)
      if τ_back 未定义 and d(t) >= thr: τ_back ← t   (thr = 1/β*)
      激活后: ε̂_ω = ε̂_∅ + ω(ε̂_c - ε̂_∅); 激活前: 仅用条件分支 (ω=1)
    额外记录 v 口径 (v=(x-x0)/σ) 的 d_v 与两条分支的 eps 均方范数供诊断.
    """
    state = {"active": bool(force_active), "tau_step": None, "step": 0}

    def cfg_fn(args):
        cond_den = args["cond_denoised"]
        uncond_den = args["uncond_denoised"]
        x = args["input"]
        sigma = args["sigma"]
        sig_val = float(sigma.flatten()[0]) if torch.is_tensor(sigma) else float(sigma)
        eps_c = eps_from_denoised_flow(x, cond_den, sig_val)
        eps_u = eps_from_denoised_flow(x, uncond_den, sig_val)
        ec2 = float((eps_c.float() ** 2).mean())
        eu2 = float((eps_u.float() ** 2).mean())
        d_val = ec2 - eu2
        s = max(sig_val, 1e-6)
        vc2 = float((((x - cond_den).float() / s) ** 2).mean())
        vu2 = float((((x - uncond_den).float() / s) ** 2).mean())
        idx = state["step"]
        state["step"] += 1
        if (not state["active"]) and d_val >= float(thr):
            state["active"] = True
            state["tau_step"] = idx
        if (activate_after_step is not None) and idx >= activate_after_step:
            state["active"] = True
            if state["tau_step"] is None:
                state["tau_step"] = idx
        log.append({"step": idx, "sigma": round(sig_val, 5), "d": d_val,
                    "d_v": vc2 - vu2, "eps_c2": ec2, "eps_u2": eu2,
                    "active": bool(state["active"]), "tau_step": state["tau_step"]})
        if state["active"]:
            return args["uncond"] + (args["cond"] - args["uncond"]) * args["cond_scale"]
        return args["cond"]

    cfg_fn.state = state
    return cfg_fn
