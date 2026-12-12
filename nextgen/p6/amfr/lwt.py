"""二维正交 Haar LWT（RLOT-Base 固定可逆提升，非可学习 lifting）。

支持奇数尺寸、任意 dtype、非连续张量。ilwt2 接收四个平面张量。
O-LWT 是执行后端，不是新数学基底。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def lwt2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """x: [..., H, W] -> ll, lh, hl, hh，各 [..., ceil(H/2), ceil(W/2)]"""
    if x.ndim < 2:
        raise ValueError("lwt2 需要至少 [H,W]")
    if x.shape[-1] < 2 or x.shape[-2] < 2:
        raise ValueError("lwt2 需要 H,W >= 2")
    if not x.is_contiguous():
        x = x.contiguous()
    pad_h = x.shape[-2] % 2
    pad_w = x.shape[-1] % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    h, w = x.shape[-2], x.shape[-1]
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    s = 0.5
    ll = (a + b + c + d) * s
    lh = (a - b + c - d) * s
    hl = (a + b - c - d) * s
    hh = (a - b - c + d) * s
    return ll.contiguous(), lh.contiguous(), hl.contiguous(), hh.contiguous()


def ilwt2(
    ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor,
    orig_h: int | None = None, orig_w: int | None = None,
) -> torch.Tensor:
    """逆变换；orig_h/orig_w 用于裁掉奇数尺寸的 replicate padding。"""
    s = 0.5
    a = (ll + lh + hl + hh) * s
    b = (ll - lh + hl - hh) * s
    c = (ll + lh - hl - hh) * s
    d = (ll - lh - hl + hh) * s
    h, w = ll.shape[-2] * 2, ll.shape[-1] * 2
    out = torch.empty((*ll.shape[:-2], h, w), device=ll.device, dtype=ll.dtype)
    out[..., 0::2, 0::2] = a
    out[..., 0::2, 1::2] = b
    out[..., 1::2, 0::2] = c
    out[..., 1::2, 1::2] = d
    if orig_h is not None and orig_w is not None:
        out = out[..., :orig_h, :orig_w]
    return out
