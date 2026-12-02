"""Fused LayerNorm + GRN（2026-12-02，HOM-3 Engine A 的可热启动归一化替代）。

为什么是它而不是 DyT：
  * DyT 的 ``gamma * tanh(alpha * x) + beta`` 与 LayerNorm **不数值等价**
    （tanh 在 σ 跨度大的扩散模型上会饱和），替换后已训模型的输出分布会偏移，
    必须靠短程适配恢复 —— 属于"改数值口径"，不能默认开。
  * Fused LayerNorm 与 ``nn.LayerNorm`` **是同一个算子**（同一 ATen 融合内核、
    同一 weight/bias、同一 eps），差异只在调用方式：单次 ``F.layer_norm``
    而不是手工 mean/var/normalize 串起来，不产生中间张量。
    因此 weight/bias 可以**逐键直接继承**，热启动是严格等价的。

GRN 的作用与安全边界：
  * Global Response Normalization 让通道之间做响应竞争校准，抑制某一组通道
    的能量淹没其它有效通道（HorNet / ConvNeXt-V2 的做法）。
  * gamma/beta **零初始化** -> ``x + 0*(x*nx) + 0 = x``，起步严格恒等。
  * 所以它满足"零初始化只对新增残差分支成立"这条红线：这是**增量分支**，
    不是替换 —— 默认开启也不会用"接线成功"冒充"能力保持"。

键名契约（分区初始化依赖它）：
  ``<prefix>.weight`` / ``<prefix>.bias``  与 ``nn.LayerNorm`` 完全同名 -> KEEP
  ``<prefix>.grn.gamma`` / ``.grn.beta``   新增 -> 必须归 FRESH
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRNChannel(nn.Module):
    """Global Response Normalization，输入 [..., L, C]（最后一维为通道）。

    ``gx = ||x||_2``（沿 L），``nx = gx / mean_C(gx)``，
    ``y = x + gamma * (x * nx) + beta``。gamma/beta 零初始化 -> 恒等。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(int(dim)))
        self.beta = nn.Parameter(torch.zeros(int(dim)))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 3:
            raise ValueError("GRNChannel 需要至少 [N, L, C]")
        g = self.gamma.to(x.dtype)
        b = self.beta.to(x.dtype)
        # 不做"gamma 全零就短路"的优化：判断零值需要一次 host 同步，
        # 每层每步几十次同步比省下的这次归约昂贵得多。零初始化时
        # 数学上已经严格恒等，直接算即可。
        gx = torch.norm(x, p=2, dim=-2, keepdim=True)          # [..., 1, C]
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return x + g * (x * nx) + b

    def extra_repr(self) -> str:
        return f"dim={self.gamma.numel()} eps={self.eps}"


class FusedLNGRN(nn.Module):
    """LayerNorm（融合内核）+ 零初始化 GRN 残差分支。

    Args:
        dim: 归一化通道数。
        eps: 必须与要被替代的 ``nn.LayerNorm`` 一致（默认 1e-5，与 torch 一致）。
        grn: 是否挂 GRN 分支。False 时退化为纯 Fused LayerNorm（仍严格等价）。
    """

    def __init__(self, dim: int, eps: float = 1e-5, grn: bool = True):
        super().__init__()
        dim = int(dim)
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = float(eps)
        self.grn: Optional[GRNChannel] = GRNChannel(dim) if grn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.layer_norm(x, (self.weight.numel(),),
                         self.weight.to(x.dtype), self.bias.to(x.dtype),
                         self.eps)
        if self.grn is not None:
            y = self.grn(y)
        return y

    @torch.no_grad()
    def absorb_layernorm(self, ln: nn.LayerNorm) -> "FusedLNGRN":
        """从 nn.LayerNorm 逐键继承（形状一致时严格等价）。"""
        if self.weight.numel() == ln.weight.numel():
            self.weight.copy_(ln.weight.detach().to(self.weight.dtype))
        if ln.bias is not None and self.bias.numel() == ln.bias.numel():
            self.bias.copy_(ln.bias.detach().to(self.bias.dtype))
        return self

    def extra_repr(self) -> str:
        return (f"dim={self.weight.numel()} eps={self.eps} "
                f"grn={self.grn is not None}")


def fused_norm_param_count(dim: int, grn: bool = True) -> int:
    n = 2 * int(dim)                      # weight + bias
    if grn:
        n += 2 * int(dim)                 # grn.gamma + grn.beta
    return n
