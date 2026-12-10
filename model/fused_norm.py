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

import os
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# J-05: 统一 GRN 归约 helper
#
# GRNChannel(本文件，reduce=-2)、GRN(hafb.py，reduce=(1,2)) 原先各自手写
# "L2 归约 -> 通道均值 -> 残差校准"。这里提取为唯一实现，归约轴由参数配置；
# 通道维固定为最后一维。默认公式与两个原始实现逐运算一致（严格等价）。
#
# 回滚开关：G4_GRN_FUSED_STAGED=0（默认）走原始逐运算；
#           =1 走 addcmul 分阶段单内核写回（opt-in，非逐位等价，见下）。
# --------------------------------------------------------------------------- #
_G4_GRN_STAGED = os.environ.get("G4_GRN_FUSED_STAGED", "0") == "1"

ReduceAxes = Union[int, tuple]


def _grn_reduce(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
                eps: float, reduce_dims: ReduceAxes) -> torch.Tensor:
    """按 ``reduce_dims`` 做 L2 归约的 GRN（最后一维永远是通道维）。

    严格等价路径与原始实现逐运算一致：
        gx = ||x||_2 over reduce_dims (keepdim)
        nx = gx / (mean_C(gx) + eps)
        y  = x + gamma * (x * nx) + beta

    ``reduce_dims`` 可为 int 或 tuple，因此 [..., L, C] 的 GRNChannel
    (reduce=-2) 与 [N,H,W,C] 的 GRN (reduce=(1,2)) 共用同一实现。
    """
    if isinstance(reduce_dims, int):
        dims: tuple = (reduce_dims,)
    else:
        dims = tuple(reduce_dims)
    gx = torch.norm(x, p=2, dim=dims, keepdim=True)            # [..., 1, C]
    nx = gx / (gx.mean(dim=-1, keepdim=True) + eps)
    if _G4_GRN_STAGED:
        # OPT-IN 分阶段归约：addcmul 把 "逐元素残差写回" 合成一个内核，
        # 少一次 x*nx 临时。实测 fp32 最大差 ~2.4e-7（非逐位等价），
        # 因此默认关闭；打开仅用于性能探针，不改变 state_dict / 签名。
        return torch.addcmul(x, gamma * nx, x) + beta
    return x + gamma * (x * nx) + beta


class GRNChannel(nn.Module):
    """Global Response Normalization，输入 [..., L, C]（最后一维为通道）。

    ``gx = ||x||_2``（沿 L），``nx = gx / mean_C(gx)``，
    ``y = x + gamma * (x * nx) + beta``。gamma/beta 零初始化 -> 恒等。

    ``_grn_reduce_dims`` 为类级可配置归约轴（默认 -2，与原实现一致）；
    构造签名/参数名/state_dict key 完全不变，改轴需显式赋值 -> opt-in。
    """

    _grn_reduce_dims: ReduceAxes = -2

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
        return _grn_reduce(x, g, b, self.eps, self._grn_reduce_dims)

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
        # 单次 F.layer_norm 融合读取；GRN 的归约走统一 helper（分阶段可切）。
        # 默认逐运算与原版一致：weight/bias 各 cast 一次后不再产生中间副本。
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
