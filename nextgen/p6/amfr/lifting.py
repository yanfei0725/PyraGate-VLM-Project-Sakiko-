"""通用 lifting 小波：CDF 5/3 与 9/7 + 有界可学习提升残差（第26轮 T33）。

文档：T33-02 CDF 基础滤波器 / T33-03 有界可学习残差 / T33-04 O-LWT 联合后端 /
      T33-05 三层结构 / T33-06 有界提升增益 / T33-07 基础滤波器锚定。

数学：lifting 每步 y += coef*x 可逆（逆为 y -= coef*x），系数有界不放大。
基础 CDF 固定锚定；可学习增益 tanh(gain)*bound 注入额外可逆 lifting 微步，
gain=0 时退化为纯 CDF。全程无 .item()/无同步，奇数尺寸在 2D 边界 pad 处理。
"""

from __future__ import annotations

import torch
import torch.nn as nn

CDF53 = dict(alpha=-0.5, beta=0.25, gamma=0.0, delta=0.0, zeta=0.0)
CDF97 = dict(alpha=-1.586134342, beta=-0.052980118,
             gamma=0.882911075, delta=0.443506852, zeta=1.149604398)


def _split_last(x: torch.Tensor):
    """最后一维偶/奇拆分（调用前保证为偶数）。"""
    return x[..., 0::2], x[..., 1::2]


def _merge_last(ev: torch.Tensor, od: torch.Tensor) -> torch.Tensor:
    out = torch.stack([ev, od], dim=-1)
    return out.flatten(-2)


def lift1_forward(x: torch.Tensor, c: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """沿最后一维的 CDF lifting 正向。x 最后一维必须为偶数。"""
    ev, od = _split_last(x)
    a, b, g, d = c["alpha"], c["beta"], c["gamma"], c["delta"]
    od = od + a * (torch.roll(ev, 1, -1) + ev)
    ev = ev + b * (torch.roll(od, 1, -1) + od)
    if g:
        ev = ev + g * (torch.roll(od, 1, -1) + od)
    if d:
        od = od + d * (torch.roll(ev, 1, -1) + ev)
    z = c["zeta"]
    if z:
        ev, od = ev * z, od / z
    return ev, od


def lift1_inverse(ev: torch.Tensor, od: torch.Tensor, c: dict) -> torch.Tensor:
    """精确反演 lift1_forward。逆序做相反符号操作。"""
    z = c["zeta"]
    if z:
        ev, od = ev / z, od * z
    a, b, g, d = c["alpha"], c["beta"], c["gamma"], c["delta"]
    if d:
        od = od - d * (torch.roll(ev, 1, -1) + ev)
    if g:
        ev = ev - g * (torch.roll(od, 1, -1) + od)
    ev = ev - b * (torch.roll(od, 1, -1) + od)
    od = od - a * (torch.roll(ev, 1, -1) + ev)
    return _merge_last(ev, od)


def lifting2d(x: torch.Tensor, c: dict):
    """二维可分离 lifting。奇数尺寸复制 pad 到偶数，返回四个 [H/2,W/2] 平面。"""
    import torch.nn.functional as F
    h, w = x.shape[-2:]
    ph, pw = (-h) % 2, (-w) % 2
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    # 先沿 W（最后一维）
    low, high = lift1_forward(x, c)              # [...,H,W/2] each
    # 再沿 H：把 H 轴移到最后
    low_t, high_t = low.movedim(-2, -1), high.movedim(-2, -1)   # [...,W/2,H]
    ll_t, hl_t = lift1_forward(low_t, c)          # [...,W/2,H/2]
    lh_t, hh_t = lift1_forward(high_t, c)
    # 移回：[...,H/2,W/2]
    return (ll_t.movedim(-1, -2), lh_t.movedim(-1, -2),
            hl_t.movedim(-1, -2), hh_t.movedim(-1, -2))


def ilifting2d(ll, lh, hl, hh, c: dict, orig_h=None, orig_w=None) -> torch.Tensor:
    """精确反演 lifting2d。"""
    # 逆 H：移 H 到最后，merge
    ll_t, hl_t = ll.movedim(-2, -1), hl.movedim(-2, -1)
    lh_t, hh_t = lh.movedim(-2, -1), hh.movedim(-2, -1)
    low_t = lift1_inverse(ll_t, hl_t, c)          # [...,W/2,H]
    high_t = lift1_inverse(lh_t, hh_t, c)
    low, high = low_t.movedim(-1, -2), high_t.movedim(-1, -2)   # [...,H,W/2]
    x = lift1_inverse(low, high, c)               # [...,H,W]
    if orig_h is not None and orig_w is not None:
        x = x[..., :orig_h, :orig_w]
    return x


class LearnableLifting(nn.Module):
    """基础 CDF + 有界可学习残差提升（O-LWT 后端），严格可逆。"""

    def __init__(self, base: str = "cdf97", bound: float = 0.1):
        super().__init__()
        self.base_name = base
        self.coefs = CDF97 if base == "cdf97" else CDF53
        self.bound = float(bound)
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, inverse: bool = False):
        if not inverse:
            ll, lh, hl, hh = lifting2d(x, self.coefs)
            g = torch.tanh(self.gain) * self.bound
            # 有界残差提升：detail 被 approx 邻域调制，逆时减同样量
            lh = lh + g * torch.roll(ll, 1, -1)
            hl = hl + g * torch.roll(ll, 1, -2)
            return ll, lh, hl, hh
        ll, lh, hl, hh = x
        g = torch.tanh(self.gain) * self.bound
        lh = lh - g * torch.roll(ll, 1, -1)
        hl = hl - g * torch.roll(ll, 1, -2)
        return ilifting2d(ll, lh, hl, hh, self.coefs)
