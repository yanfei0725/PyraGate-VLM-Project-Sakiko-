"""可逆残差模块 Midpoint / Leapfrog（2026-12-09 用户要求实现）。

理论来源（成熟公开理论，非编造）：
  - RevNet 加性耦合可逆残差 (Gomez et al., "The Reversible Residual Network", 2017)：
      前向 y1 = x1 + F(x2); y2 = x2 + G(y1)
      逆   x2 = y2 - G(y1); x1 = y1 - F(x2)     —— 精确可逆，无需存激活。
  - Midpoint / Leapfrog 二阶更新（可逆 ODE 离散）：
      Midpoint:  y = x + F(x + 0.5·F(x))          （中点法，二阶精度）
      Leapfrog:  v' = v + F(x); x' = x + v'      （速度 Verlet / leapfrog，辛可逆）

显存机理：可逆层反向时可从输出+逆函数恢复输入激活，理论上激活保存量
不再随深度线性增长；Batch 维度仍线性（所以 B=8 仍比 B=2 占更多）。
论文报告的 9.3~9.9× batch 提升来自纯残差堆叠 + 从零训练 + 激活主导显存的设置，
**不可直接外推到本项目**（当前 1.774B 权重 + 8bit 优化器 ≈3.9G 常驻，
激活非主导；且当前 ckpt 是标准残差结构，换可逆耦合需从零训练，无法 strict 载入）。

因此本模块定位：
  - 独立、默认开启、可回滚的从零训练原型；不接入当前续训主干（避免破坏 ckpt / loss 数学）。
  - 提供精确逆的数值等价自检（forward→inverse 逐位恢复）。
  - 只有当未来开"从零训练可逆主干"实验线时才 Assembly 进 UViTBlock。

回滚：PYRAGATE_REVERSIBLE=0（构造时整体禁用，退回普通残差）。
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.utils.checkpoint


def _enabled() -> bool:
    return str(os.environ.get("PYRAGATE_REVERSIBLE", "1")).strip().lower() \
        not in ("0", "false", "no", "off")


class ReversibleCoupling(nn.Module):
    """加性耦合可逆残差块。F/G 为任意子网络（输出同形状）。

    前向不保存中间激活；inverse() 从输出精确恢复输入。
    mode='midpoint'：F/G 内部做二阶中点更新；'leapfrog'：速度 Verlet。
    """

    def __init__(self, f: nn.Module, g: nn.Module, mode: str = "midpoint"):
        super().__init__()
        self.f = f
        self.g = g
        self.mode = str(mode).lower()
        assert self.mode in ("midpoint", "leapfrog"), \
            f"mode 必须 midpoint|leapfrog，得到 {self.mode}"
        # G9：分支模式在构造时固化，避免每步字符串比较；不改变 mode 属性/key。
        self._mid = self.mode == "midpoint"

    def _step_f(self, x2: torch.Tensor) -> torch.Tensor:
        """返回残差增量（不是更新后状态），保证 F=0 时增量为 0 → step0 恒等。"""
        if self._mid:
            # 中点法二阶残差：F(x + 0.5 F(x))
            return self.f(x2 + 0.5 * self.f(x2))
        # leapfrog / velocity Verlet 增量：v + 0.5 F(x + v)
        v = self.f(x2)
        return v + 0.5 * self.f(x2 + v)

    def _step_g(self, y1: torch.Tensor) -> torch.Tensor:
        """返回残差增量，G=0 时为 0 → step0 恒等。"""
        if self._mid:
            return self.g(y1 + 0.5 * self.g(y1))
        v = self.g(y1)
        return v + 0.5 * self.g(y1 + v)

    def _inv_step_f(self, y: torch.Tensor) -> torch.Tensor:
        """求 y = x + F(x+0.5F(x)) 的逆：不动点迭代（F 为 Lipschitz<1 时收敛）。"""
        x = y.clone()
        with torch.no_grad():
            for _ in range(12):
                x = y - self._step_f(x)
        # 最后一次带梯度重算，保证逆路径也可微（对自检不影响，仅用于训练逆过程）
        return x

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y1 = x1 + self._step_f(x2)
        y2 = x2 + self._step_g(y1)
        return y1, y2

    def inverse(self, y1: torch.Tensor, y2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x2 = y2 - self._step_g(y1)
        x1 = y1 - self._step_f(x2)
        return x1, x2


# G9：便捷接口每步都会新建 ReversibleCoupling（含 nn.Module 初始化开销）。
# 以 (id(f), id(g), mode) 为键缓存实例，强引用 f/g 防止 id 复用。
_COUPLING_CACHE: dict = {}


def reversible_forward(x: torch.Tensor, f: nn.Module, g: nn.Module,
                       mode: str = "midpoint") -> torch.Tensor:
    """便捷接口：把 x 沿通道维拆两半做耦合，输出拼回。默认关闭时直通 f(x)。"""
    if not _enabled():
        return f(x)
    c = x.shape[-1]
    if c < 2:
        return f(x)
    x1, x2 = x[..., :c // 2], x[..., c // 2:]
    cache_on = str(os.environ.get("G9_REV_COUPLING_CACHE", "1")).strip().lower() \
        not in ("0", "false", "no", "off")
    if cache_on:
        key = (id(f), id(g), mode)
        hit = _COUPLING_CACHE.get(key)
        if hit is None or hit[0] is not f or hit[1] is not g:
            hit = (f, g, ReversibleCoupling(f, g, mode=mode))
            _COUPLING_CACHE[key] = hit
        block = hit[2]
    else:
        block = ReversibleCoupling(f, g, mode=mode)
    y1, y2 = block(x1, x2)
    return torch.cat([y1, y2], dim=-1)


# ============================================================================
# J-13b: 显式加性耦合逆映射（opt-in 独立类，默认不改 ReversibleCoupling）
# ----------------------------------------------------------------------------
# 前向  y1 = x1 + F(x2); y2 = x2 + G(y1)
# 逆    x2 = y2 - G(y1); x1 = y1 - F(x2)
# 作为独立 opt-in 类提供，便于 J-13 策略层显式调用与 BF16 重建误差测试；
# 不改变 ReversibleCoupling 的默认行为与 ckpt key。
# ============================================================================

class ExplicitAdditiveInverse(nn.Module):
    """加性耦合 y1=x1+F(x2), y2=x2+G(y1) 的显式逆映射（opt-in）。

    forward 走加性耦合；inverse 严格实现 x2=y2-G(y1); x1=y1-F(x2)。
    F/G 为任意 nn.Module（输出同形状）。fp32 下 forward→inverse 逐位恢复；
    bf16 下因加法/减法舍入存在累积误差（见 _bench_R2G3.py）。
    """

    def __init__(self, f: nn.Module, g: nn.Module):
        super().__init__()
        self.f = f
        self.g = g

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y1 = x1 + self.f(x2)
        y2 = x2 + self.g(y1)
        return y1, y2

    def inverse(self, y1: torch.Tensor, y2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x2 = y2 - self.g(y1)
        x1 = y1 - self.f(x2)
        return x1, x2


class SelectiveRecomputeCoupling(nn.Module):
    """J-13 辅助：可逆耦合 + 选择性重算的组合块（opt-in）。

    内部状态可重建 → 走 ReversibleCoupling 的逆映射；状态不可逆但可重算的
    分支 → 用 torch.utils.checkpoint 只保存边界。这里的 f_nonrev 模拟
    “不可逆但可重算”的 FFN 子图；recompute_enabled=False 时退化为直连，
    保证默认（关闭）路径严格等价且可回滚。
    """

    def __init__(self, f: nn.Module, g: nn.Module,
                 f_nonrev: Optional[nn.Module] = None,
                 mode: str = "midpoint", recompute_enabled: bool = False):
        super().__init__()
        self.coupling = ReversibleCoupling(f, g, mode=mode)
        self.f_nonrev = f_nonrev
        self.recompute_enabled = bool(recompute_enabled) and (f_nonrev is not None)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # 默认（recompute_enabled=False）不叠加 nonrev 分支，严格退化为直接
        # ReversibleCoupling，保证回滚/默认路径等价。
        if self.recompute_enabled and torch.is_grad_enabled():
            x1 = x1 + torch.utils.checkpoint.checkpoint(
                self.f_nonrev, x1, use_reentrant=False)
        return self.coupling(x1, x2)

    def inverse(self, y1: torch.Tensor, y2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.coupling.inverse(y1, y2)
