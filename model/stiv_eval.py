#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""STIV P4 专项评估指标（2026-12-10）。

五项用户指定维度 + 1 项条件竞争：
  1. 文本遵循 (text_follow)：有文本 vs 无文本输出差异归一化；越大越好。
  2. 首帧保真 (first_frame_fidelity)：生成首帧 latent 与条件图像 latent 余弦。
  3. 主体一致性 (identity_consistency)：生成各帧 latent 之间的余弦均值。
  4. 运动幅度 (motion_magnitude)：相邻帧 latent 差分 RMS（治"静态复制首帧"）。
  5. 时序稳定性 (temporal_stability)：相邻帧差分的帧间波动（越小越稳）。
  6. 条件竞争 (condition_conflict)：文本/图像冲突时输出偏向那一路的比值。

全部在 latent 空间计算（复用现有 VAE，不新建编码器），输入 [B,C,T,H,W] 或 [C,T,H,W]。
**只报真实算得的值**，依赖缺失/张量不足抛错，绝不编造。
看图/看视频不在此脚本内——按工作区硬规则，必须人工看 collage 并写 visual_verdict。
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

__all__ = [
    "text_follow", "first_frame_fidelity", "identity_consistency",
    "motion_magnitude", "temporal_stability", "condition_conflict",
    "evaluate_all",
]


def _as5d(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4:
        x = x.unsqueeze(0)
    if x.dim() != 5 or x.shape[2] < 2:
        raise ValueError(f"需 [B,C,T,H,W] 且 T>=2，得到 {tuple(x.shape)}")
    return x.float()


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1).square().mean(-1).sqrt()


def text_follow(out_with_text: torch.Tensor, out_no_text: torch.Tensor) -> Dict[str, float]:
    """文本遵循 = ||Δ|| RMS / (||out_with|| RMS + eps)。越大表示文本影响越强。"""
    a, b = _as5d(out_with_text), _as5d(out_no_text)
    if a.shape != b.shape:
        raise ValueError("文本/无文本输出形状不一致")
    d = (a - b).pow(2).mean().sqrt()
    denom = a.pow(2).mean().sqrt().clamp_min(1e-8)
    return dict(text_follow=float((d / denom).item()))


def first_frame_fidelity(out: torch.Tensor, cond_image_latent: torch.Tensor) -> Dict[str, float]:
    """首帧保真 = cos(out[:,:,0], cond_image_latent)；cond 为 [B,C,H,W] 或 [B,C,1,H,W]。"""
    o = _as5d(out)
    c = cond_image_latent.float()          # 条件只有首帧，允许 T=1，不走 _as5d
    if c.dim() == 4:
        c = c.unsqueeze(2)                 # [B,C,H,W] -> [B,C,1,H,W]
    if c.dim() != 5 or c.shape[2] < 1:
        raise ValueError(f"cond 需 [B,C,H,W] 或 [B,C,>=1,H,W]，得到 {tuple(c.shape)}")
    if c.shape[0] != o.shape[0]:
        raise ValueError(f"cond/输出 batch 不一致: {c.shape[0]} vs {o.shape[0]}")
    cos = _cos(o[:, :, 0], c[:, :, 0])
    return dict(first_frame_fidelity=float(cos.mean().item()),
                first_frame_fidelity_min=float(cos.min().item()))


def identity_consistency(out: torch.Tensor) -> Dict[str, float]:
    """主体一致性 = 首帧与各帧 latent 余弦；逐帧展平后计算 [B,T]，取后续帧。"""
    o = _as5d(out)                                   # [B,C,T,H,W]
    B, C, T, H, W = o.shape
    flat = o.permute(0, 2, 1, 3, 4).reshape(B * T, C * H * W)
    ref = flat.reshape(B, T, -1)[:, 0:1].expand(B, T, C * H * W).reshape(B * T, -1)
    cos = torch.nn.functional.cosine_similarity(ref, flat, dim=-1).reshape(B, T)
    later = cos[:, 1:]
    return dict(identity_consistency=float(later.mean().item()),
                identity_consistency_min=float(later.min().item()))


def motion_magnitude(out: torch.Tensor) -> Dict[str, float]:
    """运动幅度 = 相邻帧 latent 差分 RMS 的均值；过低 = 静态复制首帧。"""
    o = _as5d(out)
    d = (o[:, :, 1:] - o[:, :, :-1])
    r = _rms(d)                              # [B,T-1]
    return dict(motion_magnitude=float(r.mean().item()),
                motion_magnitude_min=float(r.min().item()))


def temporal_stability(out: torch.Tensor) -> Dict[str, float]:
    """时序稳定性 = 相邻差分 RMS 的帧间标准差 / 均值（CV，越小越稳）。"""
    o = _as5d(out)
    r = _rms(o[:, :, 1:] - o[:, :, :-1])     # [B,T-1]
    mean = r.mean().clamp_min(1e-8)
    cv = r.std(unbiased=False) / mean
    return dict(temporal_stability_cv=float(cv.mean().item()))


def condition_conflict(out_text_only: torch.Tensor,
                       out_image_only: torch.Tensor,
                       out_both: torch.Tensor) -> Dict[str, float]:
    """条件竞争：both 到 text_only / image_only 的相对距离比。

    <1 偏向文本；>1 偏向图像；≈1 平衡。仅诊断，不直接判好坏。
    """
    a, b, c = _as5d(out_text_only), _as5d(out_image_only), _as5d(out_both)
    if not (a.shape == b.shape == c.shape):
        raise ValueError("三路输出形状不一致")
    dt = _rms(c - a).mean().clamp_min(1e-8)
    di = _rms(c - b).mean().clamp_min(1e-8)
    return dict(condition_bias_text_over_image=float((di / dt).item()))


def evaluate_all(cond_image_latent: torch.Tensor,
                 out_t2v_with_text: torch.Tensor,
                 out_t2v_no_text: torch.Tensor,
                 out_i2v: torch.Tensor,
                 out_ti2v: torch.Tensor,
                 out_text_only: Optional[torch.Tensor] = None,
                 out_image_only: Optional[torch.Tensor] = None,
                 out_both: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """汇总六项；缺失的可选路自动跳过（不编造）。"""
    r = {}
    r.update(text_follow(out_t2v_with_text, out_t2v_no_text))
    r.update(first_frame_fidelity(out_i2v, cond_image_latent))
    r.update(identity_consistency(out_i2v))
    r.update(motion_magnitude(out_i2v))
    r.update(temporal_stability(out_i2v))
    if out_text_only is not None and out_image_only is not None and out_both is not None:
        r.update(condition_conflict(out_text_only, out_image_only, out_both))
    # 有限性守卫：NaN/Inf 一律抛错，不静默写进报告
    bad = [k for k, v in r.items() if not torch.isfinite(torch.tensor(v)).item()]
    if bad:
        raise ValueError(f"STIV 评估出现非有限值: {bad}")
    return r
