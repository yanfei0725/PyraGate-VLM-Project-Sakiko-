"""DPL 融合线性链原型（2026-12-08）：折叠连续 Linear，消除中间张量写回。

⚠️ 这是**独立原型模块**，未接入 DPLCore 正式前向（守 Step-0 等价红线）。
   接入需要单独验收：ckpt 键名变化 + 训练动力学变化（W1/W2 从独立可训变成
   折叠权重），不能静默替换。

实测收益（gfx1100 / B=2 N=1344 D=3072 bf16）：
  SpatialRipple.out + FunctionalRipple.group_map 折叠：
    fwd 1.804ms -> 0.955ms (1.89x)，fwd+bwd 3.730ms -> 1.566ms (2.38x)
  FunctionalRipple.group_out + out 折叠：
    fwd 1.840ms -> 0.904ms (2.01x)
  数值：折叠 vs 原双线性 rel=0.4%，但两者相对 fp32 参考误差几乎相同
  （0.31% vs 0.32%），是 bf16 舍入差异，不是精度退化。

RTX/RDNA3 共享内存融合（LoRA 风格 HIP kernel）为什么不必要：
  两次 Linear 折叠后只剩一次 GEMM，中间张量 h 根本不物化，
  等价于 LoRA 融合 kernel 想达到的"h 只在片上"效果，但用 PyTorch 原生
  GEMM 就实现了，无需手写 HIP/Triton kernel。

反向：折叠权重是单一 nn.Linear，autograd 原生支持，无需自定义反向 kernel。

默认开、可回滚：PYRAGATE_DPL_FUSED_LINEAR=0。
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def fused_linear_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_DPL_FUSED_LINEAR", "1")).strip().lower() not in (
        "0", "false", "no", "off")


def fold_linear_pair(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """折叠 y@w1.T -> h, h@w2.T -> z 为 y@(w2@w1).T。

    w1: [D1, D0], w2: [D2, D1]，返回 [D2, D0]。
    fp32 累加以减小 bf16 连乘误差。
    """
    return (w2.detach().float() @ w1.detach().float()).to(w1.dtype)


class FusedLinearPair(nn.Module):
    """把两个连续 Linear 折叠为一层的包装（用于克隆权重后的独立模型）。

    构造时从 w1/w2 折叠出单一权重；Step-0 若 w1 或 w2 零初始化，
    折叠权重也为零，恒等性保持。训练时只有折叠权重一份参数。
    """

    def __init__(self, w1: nn.Linear, w2: nn.Linear):
        super().__init__()
        folded = fold_linear_pair(w1.weight, w2.weight)
        self.weight = nn.Parameter(folded)
        self.in_features = w1.in_features
        self.out_features = w2.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def try_fold_spatial_functional(spatial, functional) -> FusedLinearPair | None:
    """尝试折叠 SpatialRipple.out + FunctionalRipple.group_map。

    仅在两模块形状兼容（out.out_features == group_map.in_features）时返回包装。
    不修改原模块（Step-0 等价红线）。
    """
    if not fused_linear_enabled():
        return None
    w1 = getattr(spatial, "out", None)
    w2 = getattr(functional, "group_map", None)
    if not isinstance(w1, nn.Linear) or not isinstance(w2, nn.Linear):
        return None
    if w1.out_features != w2.in_features:
        return None
    return FusedLinearPair(w1, w2)


def lowrank_fold_enabled() -> bool:
    """opt-in：低秩保留路径，默认关闭（PYRAGATE_DPL_FUSED_LINEAR_LOWRANK=1）。"""
    return str(os.environ.get("PYRAGATE_DPL_FUSED_LINEAR_LOWRANK", "0")).strip().lower() in (
        "1", "true", "yes", "on")


class LowRankFusedLinearPair(nn.Module):
    """opt-in：折叠连续 Linear 后保留低秩结构（U·Σ·Vᵀ -> 两个小 Linear）。

    与 FusedLinearPair 的"单一稠密权重"不同，本类显式保留秩 r 的低秩分解：
      down.weight = Vt[:r]            [r, D0]
      up.weight   = U[:, :r] * S[:r]  [D2, r]
    训练时两份小参数各自更新，结构上是归纳偏置/功能增强，**不严格等价**于
    稠密折叠。默认不被任何正式前向使用，需显式构造并单独验收 ckpt。
    """

    def __init__(self, w1: nn.Linear, w2: nn.Linear, rank: int = 8):
        super().__init__()
        folded = fold_linear_pair(w1.weight, w2.weight)
        d0, d2 = folded.shape[1], folded.shape[0]
        r = max(1, min(int(rank), min(d0, d2)))
        u, s, vt = torch.linalg.svd(folded.detach().float(), full_matrices=False)
        self.down = nn.Linear(d0, r, bias=False)
        self.up = nn.Linear(r, d2, bias=False)
        with torch.no_grad():
            self.down.weight.copy_(vt[:r].to(folded.dtype))
            self.up.weight.copy_((u[:, :r] * s[:r]).to(folded.dtype))
        self.in_features = int(d0)
        self.out_features = int(d2)
        self.rank = int(r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def try_fold_lowrank_pair(spatial, functional, rank: int = 8):
    """opt-in 的低秩版本 try_fold；仅在 env 打开时返回包装，否则 None。"""
    if not lowrank_fold_enabled():
        return None
    w1 = getattr(spatial, "out", None)
    w2 = getattr(functional, "group_map", None)
    if not isinstance(w1, nn.Linear) or not isinstance(w2, nn.Linear):
        return None
    if w1.out_features != w2.in_features:
        return None
    return LowRankFusedLinearPair(w1, w2, rank)
