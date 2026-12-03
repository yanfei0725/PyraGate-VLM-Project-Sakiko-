#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MRSE 训练损失：E5 Shift Consistency + E6 Reliability 监督（2026-11-29）。

E5（文档 §5）：
  L_shift = || f(T_delta x) - T_delta f(x) ||^2 / (||T_delta f(x)||^2 + eps)
  L_route_shift = || R(T_delta X) - T_delta R(X) ||_1
  位移算子用 Farrow 多相（无 FFT），见 shift_operator.py。
  只比较同一预测参数化（都是 x0），不混 v/eps。

E6（文档 §4.3/§4.4）：
  L_collapse = BCE(R, M_target)，M_target = clip((M_WPT - tau_l)/(tau_h - tau_l), 0, 1)
  M_WPT 来自现有 WPT collapse map，detach（训练期监督，推理不需要）。
  L_R_tv = lambda_tv * (||grad_x R||_1 + ||grad_y R||_1)
  不强制全局均值 0.5（文档明确反对）。

全部返回标量 tensor，权重由 train_staged 的 argparse 控制。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from shift_operator import farrow_shift_2d


def e5_shift_loss(pred_fn, x, t_emb, text_emb, delta_list,
                  model_kwargs=None, eps: float = 1e-6):
    """E5 输出平移一致性。

    pred_fn: callable(x, t_emb, text_emb, **kwargs) -> x0 预测 [B,C,T,H,W]
    x: 带噪 latent [B,C,T,H,W]；t_emb/text_emb 条件
    delta_list: [(dy,dx), ...]，单位为 latent 像素（文档 §5.2）
    返回标量 loss。注意：这会多一次 4B 前向，训练期应隔步触发（由 train_staged 控制）。
    """
    if not delta_list:
        return x.new_zeros(())
    kwargs = dict(model_kwargs or {})
    total = None
    for (dy, dx) in delta_list:
        # f(T_delta x)：先位移输入，再过模型
        xs = farrow_shift_2d_5d(x, dy, dx)
        pred_shifted_input = pred_fn(xs, t_emb, text_emb, **kwargs)
        # T_delta f(x)：先过模型，再位移输出
        pred = pred_fn(x, t_emb, text_emb, **kwargs)
        pred_shifted_output = farrow_shift_2d_5d(pred.detach(), dy, dx)
        num = (pred_shifted_input - pred_shifted_output).pow(2).mean()
        den = pred_shifted_output.pow(2).mean() + eps
        l = num / den
        total = l if total is None else total + l
    return total / len(delta_list)


def farrow_shift_2d_5d(x: torch.Tensor, dy, dx, phases: int = 16) -> torch.Tensor:
    """[B,C,T,H,W] 的 Farrow 位移包装（T 维不动）。"""
    B, C, T, H, W = x.shape
    v = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    y = farrow_shift_2d(v, dy, dx, phases=phases)
    return y.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)


def e5_route_shift_loss(reliability: torch.Tensor, dy: float, dx: float,
                        phases: int = 16,
                        reliability_shifted: torch.Tensor = None,
                        detach_target: bool = True):
    """E5 可靠性图平移等变一致性：||R(T_delta X) - T_delta R(X)||_1。

    reliability:         R(X)，[B,C,1,H,W] 或 [B,C,T,H,W]
    reliability_shifted: R(T_delta X)，对**平移后的输入**再做一次前向得到的
                         可靠性图，形状与 reliability 相同。

    2026-12-01 1.3 修复：旧实现只拿到一张 R 图，用 ±delta 各自平移一次再相减，
    两侧都只是同一张图的平移副本，`R(T_delta X)` 这一项根本没算过模型 →
    该 loss 与模型无关，最小化它等价于「把 R 磨平」，是一个假目标。
    正确目标必须由第二次前向提供 R(T_delta X)；拿不到时返回 0 并告警一次，
    绝不退回那个假项。
    """
    def _flat(t):
        if t.dim() == 5:
            B, C, T, H, W = t.shape
            return t.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        return t

    if reliability_shifted is None:
        _warn_e5_missing_target()
        return reliability.new_zeros(())

    v = _flat(reliability)
    vs = _flat(reliability_shifted)
    if vs.shape != v.shape:
        raise ValueError(f"e5: R(T_dX) shape {tuple(vs.shape)} != R(X) {tuple(v.shape)}")
    lhs = vs                                              # R(T_delta X)：带梯度
    rhs = farrow_shift_2d(v.detach() if detach_target else v,
                          dy, dx, phases=phases)          # T_delta R(X)：目标
    return (lhs - rhs).abs().mean()


_E5_WARNED = False


def _warn_e5_missing_target():
    """e5 缺少第二次前向时只告警一次，避免每个 micro-step 刷屏。"""
    global _E5_WARNED
    if not _E5_WARNED:
        _E5_WARNED = True
        import sys
        print("[e5] 缺少 reliability_shifted（R(T_dX) 需要一次额外前向），"
              "该项本次训练被跳过，不使用假的平滑替代项。", file=sys.stderr, flush=True)


def e6_collapse_loss(reliability: torch.Tensor, collapse_map: torch.Tensor,
                     tau_l: float = 0.3, tau_h: float = 0.7,
                     detach_target: bool = True):
    """E6 WPT 监督：BCE(R, M_target)，M_target 为校准软标签。

    reliability: [B,1,H,W]（R 图，token 空间）
    collapse_map: [B,1,h,w]（WPT collapse map），会被 resize 到 R 尺寸
    """
    if collapse_map is None:
        return reliability.new_zeros(())
    tgt = collapse_map.detach() if detach_target else collapse_map
    if tgt.dim() == 5:
        tgt = tgt.mean(dim=2)   # 时间维平均
    # batch 对齐：reliability 常为 [B*T,1,H,W]（frame flatten 到 batch），
    # 而 collapse_map 是 batch 级 [B,1,h,w]。把 tgt 沿 batch 重复 T 次，
    # 使同一帧级监督覆盖每帧的 R 图（T = rel_batch // tgt_batch）。
    if tgt.dim() == 4 and tgt.shape[0] != reliability.shape[0]:
        rb, tb = reliability.shape[0], tgt.shape[0]
        if rb % tb == 0 and tb > 0:
            tgt = tgt.repeat_interleave(rb // tb, dim=0)
    if tgt.shape[-2:] != reliability.shape[-2:]:
        tgt = F.interpolate(tgt.float(), size=reliability.shape[-2:],
                            mode="bilinear", align_corners=False)
    m = ((tgt.float() - tau_l) / max(tau_h - tau_l, 1e-6)).clamp(0.0, 1.0)
    r = reliability.float().clamp(1e-5, 1 - 1e-5)
    return F.binary_cross_entropy(r, m)


def e6_tv_loss(reliability: torch.Tensor):
    """E6 TV 正则：防止 R 出现无意义棋盘跳变。不强制全局均值 0.5。"""
    if reliability.dim() == 5:
        r = reliability.mean(dim=2)
    else:
        r = reliability
    gx = (r[..., 1:] - r[..., :-1]).abs().mean()
    gy = (r[..., 1:, :] - r[..., :-1, :]).abs().mean()
    return gx + gy
