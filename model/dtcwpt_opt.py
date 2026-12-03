#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DTCWPT 独立优化实验（2026-11-30）。

不修改 wavelet_loss.py 的原始 DTCWPT，不改训练路径、不改 checkpoint。
提供四个实现供对照：
  - orig      : 与 wavelet_loss 完全相同的原始实现（基线）
  - fused     : 融合系数配对+平方和，检测/能量层直接出能量图
  - polyphase : 两树批处理共享一次 reshape/切片（Haar 常数多相）
  - joint     : fused + polyphase

数学口径严格保持：Tree A 标准 Haar，Tree B 每级 roll(shift) 后 Haar，
叶子复能量 |c|^2 = A^2 + B^2，三层分解、replicate pad、系数配对规则不变。
"""
import math
import torch

from wavelet_loss import (lwt2, _pad_to_levels, _as_float, _adapt2d,
                          _COLLAPSE_EMA, _haar4, _roll2,
                          dtcwpt_pyramid_coeffs as _orig_pyramid)

_S = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# 基线：直接复用原始实现（确保对照起点一致）
# ---------------------------------------------------------------------------
def pyramid_orig(x, levels=3, shift=1):
    return _orig_pyramid(x, levels=levels, shift=shift)


# ---------------------------------------------------------------------------
# Polyphase：两树批处理共享索引/切片，数学与原始逐点等价
#
# Haar 的多相矩阵是常数 [[1,0],[-P,1]][[1,U],[0,1]][[K,0],[0,1/K]]，
# P=1,U=1/2,K=√2，无 z 多项式 → 没有可分解的长滤波器。
# 唯一可证明的共享：Tree A/B 用【同一个 Haar 算子】，只是 Tree B 输入先 roll。
# 因此把两树沿 batch 维拼起来做一次 lwt2，再拆回，减少 kernel launch/索引开销。
# 不合并不同滤波器、不改相位/延迟/边界。
# ---------------------------------------------------------------------------
def pyramid_polyphase(x, levels=3, shift=1):
    x = _pad_to_levels(_as_float(x), levels)
    xb = _roll2(x, shift, shift)
    # 拼两树成 [2N, H, W]，一次 Haar，输出各 [2N,h,w]，再拆回 (a,b)
    pair = torch.cat([x, xb], dim=0)
    out = {l: {} for l in range(1, int(levels) + 1)}

    def rec(a, b, path, depth):
        if depth >= levels:
            out[levels][path] = (a, b)
            return
        # Tree B 每级必须先 roll（与原始 dtcwpt_pyramid_coeffs 一致）
        merged = _haar4(torch.cat([a, _roll2(b, shift, shift)], dim=0))
        n = a.shape[0]
        subs = [(m[:n], m[n:]) for m in merged]
        lvl = depth + 1
        for (av, bv), ch in zip(subs, 'LHVD'):
            out[lvl][path + ch] = (av, bv)
            rec(av, bv, path + ch, depth + 1)

    # 原始 root 是 rec(x, roll(x), depth=0)，内部对 b 再 roll 一次：
    # 即 Tree B 根节点共 roll 2 次。批处理根必须对齐这个次数。
    root = _haar4(torch.cat([x, _roll2(xb, shift, shift)], dim=0))
    n = x.shape[0]
    for (av, bv), ch in zip([(m[:n], m[n:]) for m in root], 'LHVD'):
        out[1][ch] = (av, bv)
        rec(av, bv, ch, depth=1)
    return out


# ---------------------------------------------------------------------------
# Fused：直接产出复能量图，跳过 tuple 中间张量
#
# 上层只用 dtc_energy(a,b)=a²+b²（检测层/能量层），
# 结构层 Level-3 仍需 (a,b) 做逐系数归一化。
# 因此 fused 只在 Level-1/2 直接给 energy，Level-3 保留 (a,b)。
# ---------------------------------------------------------------------------
def pyramid_fused(x, levels=3, shift=1):
    x = _pad_to_levels(_as_float(x), levels)
    out_e = {l: {} for l in range(1, int(levels) + 1)}   # 能量
    out_c = {}                                            # Level-3 复系数

    def rec(a, b, path, depth):
        aa, ah, av, ad = _haar4(a)
        ba, bh, bv, bd = _haar4(_roll2(b, shift, shift))
        lvl = depth + 1
        for p, ca, cb, ch in (('L', aa, ba, 'L'), ('H', ah, bh, 'H'),
                              ('V', av, bv, 'V'), ('D', ad, bd, 'D')):
            e = ca.pow(2) + cb.pow(2)     # 直接算能量，不保留 tuple
            out_e[lvl][path + ch] = e
            if lvl == levels:
                out_c[path + ch] = (ca, cb)   # 结构层要 a/b
            else:
                rec(ca, cb, path + ch, depth + 1)

    rec(x, _roll2(x, shift, shift), '', depth=0)
    return out_e, out_c


def pyramid_joint(x, levels=3, shift=1):
    """fused + polyphase：两树批处理共享 Haar，直接出能量图。"""
    x = _pad_to_levels(_as_float(x), levels)
    xb = _roll2(x, shift, shift)
    out_e = {l: {} for l in range(1, int(levels) + 1)}
    out_c = {}
    n = x.shape[0]

    def rec(a, b, path, depth):
        # Tree B 每级必须先 roll（与原始一致）
        merged = _haar4(torch.cat([a, _roll2(b, shift, shift)], dim=0))
        subs = [(m[:n], m[n:]) for m in merged]
        lvl = depth + 1
        for (ca, cb), ch in zip(subs, 'LHVD'):
            out_e[lvl][path + ch] = ca.pow(2) + cb.pow(2)
            if lvl == levels:
                out_c[path + ch] = (ca, cb)
            else:
                rec(ca, cb, path + ch, depth + 1)

    # 对齐原始：Tree B 根节点 roll 2 次（xb 一次 + 根 internal 一次）
    root = _haar4(torch.cat([x, _roll2(xb, shift, shift)], dim=0))
    for (ca, cb), ch in zip([(m[:n], m[n:]) for m in root], 'LHVD'):
        out_e[1][ch] = ca.pow(2) + cb.pow(2)
        if levels == 1:
            out_c[ch] = (ca, cb)
        else:
            rec(ca, cb, ch, depth=1)
    return out_e, out_c


def energy_from_pyramid(pyr, path, level):
    """从原始 pyramid 取复能量，供对照验收。"""
    a, b = pyr[level][path]
    return a.pow(2) + b.pow(2)
