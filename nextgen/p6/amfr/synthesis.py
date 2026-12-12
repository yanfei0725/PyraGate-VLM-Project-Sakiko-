"""AMFR 可逆合成 + 残差校正（文档第22轮 §AMFR 第四段）。

文档要求：
- Reversible Synthesis：可逆合成、边界处理、残差校正。
- 不能因为变换数学上可逆就认为 BF16 数值稳定；必须实测正逆误差。
- 残差校正必须有界，且初始化为恒等，默认不破坏输出。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...contracts.ir import Representation, SpectralBundle
from .dct import dct_2d, idct_2d
from .dtcwt import directional_decompose, directional_reconstruct
from .lwt import ilwt2, lwt2
from .wpt import wpt2_forward, wpt2_inverse


def lwt1_temporal(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """时间维 1D Haar 提升（沿 F 轴），返回 (approx, detail)。奇数帧补齐后截断。"""
    b, c, f, h, w = x.shape
    pad = f % 2
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, 1), mode="replicate")
        f = f + 1
    even = x[:, :, 0::2]
    odd = x[:, :, 1::2]
    s = 0.5 ** 0.5
    approx = (even + odd) * s
    detail = (even - odd) * s
    return approx, detail


def ilwt1_temporal(approx: torch.Tensor, detail: torch.Tensor,
                   orig_f: Optional[int] = None) -> torch.Tensor:
    """时间维 1D 逆提升。"""
    s = 0.5 ** 0.5
    even = (approx + detail) * s
    odd = (approx - detail) * s
    b, c, fh, h, w = even.shape
    out = torch.empty(b, c, fh * 2, h, w, device=even.device, dtype=even.dtype)
    out[:, :, 0::2] = even
    out[:, :, 1::2] = odd
    if orig_f is not None:
        out = out[:, :, :orig_f]
    return out


class ReversibleSynthesizer:
    """按表示类型做逆变换。所有分支都必须与对应 forward 严格互逆。"""

    def synthesize(self, bundle: SpectralBundle) -> torch.Tensor:
        rep = bundle.representation
        c = bundle.coeffs
        if rep == Representation.IDENTITY:
            return c["x"]
        if rep == Representation.DCT:
            return idct_2d(c["dct"])
        if rep == Representation.LWT:
            oh, ow = bundle.meta.get("orig_hw", (None, None))
            return ilwt2(c["ll"], c["lh"], c["hl"], c["hh"], orig_h=oh, orig_w=ow)
        if rep == Representation.DTCWT:
            return directional_reconstruct(c["ll"], c["lh"], c["hl"], c["hh"],
                                           bundle.meta.get("orig_hw", (None, None)))
        if rep == Representation.WPT:
            return wpt2_inverse(c["wpt"])
        raise RuntimeError(f"[amfr] 未知表示 {rep}")


class ResidualCorrection(nn.Module):
    """有界残差校正：y' = y * (1 + tanh(g)) + b，g/b 初始化为 0 → 恒等。

    文档：残差校正必须有界（tanh 限幅），且不能改变可逆性契约（它作用在重建之后）。
    """

    def __init__(self, channels: int):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        # y: [B,C,F,H,W]
        c = y.shape[1]
        g = torch.tanh(self.gain[:c]).view(1, c, 1, 1, 1)
        b = self.bias[:c].view(1, c, 1, 1, 1)
        return y * (1.0 + g) + b
