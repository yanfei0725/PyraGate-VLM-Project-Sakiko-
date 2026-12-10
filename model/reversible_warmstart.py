#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""可逆网络热启动继承（WARM 式结构迁移 + 函数对齐）。

## 定位

配合 `reversible_midpoint.py` 使用。那个模块只做「从零训练的可逆耦合原语」；
本模块解决用户提出的核心问题：

> 新可逆残差模块不能因为采用了可逆结构，就丢掉原有主干已经学到的特征表达能力。

设计边界（严格遵守用户要求）：

* **不改现有主干**：本模块是独立文件，不 import sakiko、不 monkey-patch、不改 ckpt。
* **不依赖当前续训权重**：只需要一个「普通残差块对」作为教师，可来自任意 ckpt。
* **从零训练可独立运行**：`ReversiblePair` 只用 F/G 两个子网络，不依赖本模块之外的东西。
* **可逆性 ≠ 更好生成质量、≠ 更快**：本模块不做任何这类声明，只提供结构迁移与对齐信号。

## 结构迁移（为什么需要投影）

普通残差两层：

    h = x + blk_a(x)
    y = h + blk_b(h)

加性耦合需要把通道拆两半：

    x1, x2 = split(x)
    y1 = x1 + F_a(x2)          F_a = out_a(blk_a(in_a(x2)))
    y2 = x2 + G_b(y1)          G_b = out_b(blk_b(in_b(y1)))

`in_*/out_*` 是低秩通道投影（默认 rank=64），它们的存在使得 F/G 输入维度匹配。
**blk_a / blk_b 的原始参数全部保留、直接复用**，不重新初始化。
初始时 F/G 与教师输出并不相等（x2 只是 x 的一半），所以必须用对齐损失短期微调——
这正是用户要求的 `L_align = D_KL(P_rev || P_base)`，而不是声称数学等价。

## 对齐信号（四路，全部可单独关闭）

1. `kl`：输出分布的 KL(P_rev || P_base)（用户明确要求的函数对齐）
2. `latent`：中间 latent 的 MSE
3. `velocity`：速度场 v_rev / v_base 的 MSE
4. `multi_noise`：多个噪声时间步输出对齐（调用方传 list）

## 回滚

    PYRAGATE_REV_WARMSTART=0   warmstart_enabled() → False
    ReversiblePair(..., use_reversible=False) → 直通教师残差（旧行为）
"""

from __future__ import annotations

import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from reversible_midpoint import ReversibleCoupling

__all__ = [
    "warmstart_enabled", "ReversiblePair", "AlignmentLoss",
    "build_warmstart", "align_step",
]


def warmstart_enabled() -> bool:
    v = os.environ.get("PYRAGATE_REV_WARMSTART", "1")
    return str(v).strip().lower() not in ("0", "false", "no", "off", "")


class _LowRankProj(nn.Module):
    """低秩通道投影：rank<dim 时是两层 Linear，否则退化为单层 Linear。

    G9：与 reversible_main._LowRankProj 同构的“预合成 + 分支内缓存”优化；
    由 ReversiblePair 通过 _g9_gen 提供 generation，参数名/key 不变。
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int = 64):
        super().__init__()
        self.rank = int(rank)
        if 0 < self.rank < min(in_dim, out_dim):
            self.down = nn.Linear(in_dim, self.rank, bias=False)
            self.up = nn.Linear(self.rank, out_dim, bias=True)
        else:
            self.down = None
            self.up = nn.Linear(in_dim, out_dim, bias=True)
        object.__setattr__(self, "_g9_gen", None)
        object.__setattr__(self, "_g9_used_gen", None)
        object.__setattr__(self, "_g9_w", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gen = self._g9_gen
        if (self.down is not None and gen is not None
                and gen == self._g9_used_gen and self._g9_w is not None):
            w = self._g9_w
        elif self.down is not None:
            w = torch.mm(self.up.weight, self.down.weight)
            if gen is not None:
                self._g9_used_gen = gen
                self._g9_w = w
        else:
            w = self.up.weight
        return F.linear(x, w, self.up.bias)


class ReversiblePair(nn.Module):
    """把一对普通残差块包装成可逆耦合块，保留原块参数。

    forward(x) → y；inverse(y) → x（精确逆，来自 ReversibleCoupling）。
    teacher_forward(x) → 原普通残差路径的输出，用作对齐目标。
    """

    def __init__(self, blk_a: nn.Module, blk_b: nn.Module, dim: int,
                 mode: str = "midpoint", proj_rank: int = 64,
                 use_reversible: bool = True):
        super().__init__()
        self.blk_a = blk_a
        self.blk_b = blk_b
        self.dim = int(dim)
        self.mode = str(mode).lower()
        self.use_reversible = bool(use_reversible) and warmstart_enabled()
        half = self.dim // 2
        if half < 1:
            raise ValueError(f"dim 太小，无法拆两半: {dim}")
        self.half = half

        # 投影只在可逆路径使用；use_reversible=False 时不创建，避免孤儿参数
        if self.use_reversible:
            self.in_a = _LowRankProj(half, self.dim, proj_rank)
            self.out_a = _LowRankProj(self.dim, half, proj_rank)
            self.in_b = _LowRankProj(half, self.dim, proj_rank)
            self.out_b = _LowRankProj(self.dim, half, proj_rank)
            self.coupling = ReversibleCoupling(
                self._f_net(), self._g_net(), mode=self.mode)
        else:
            self.in_a = self.out_a = self.in_b = self.out_b = None
            self.coupling = None

    def _f_net(self) -> nn.Module:
        return _WrappedBranch(self.in_a, self.blk_a, self.out_a)

    def _g_net(self) -> nn.Module:
        return _WrappedBranch(self.in_b, self.blk_b, self.out_b)

    @staticmethod
    def _split(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = x.shape[-1]
        return x[..., :c // 2], x[..., c // 2:]

    def _tick(self) -> None:
        """G9：递增 generation，使四个低秩投影的合成缓存按轮失效。"""
        self._g9_gen = getattr(self, "_g9_gen", 0) + 1
        for p in (self.in_a, self.out_a, self.in_b, self.out_b):
            if p is not None:
                p._g9_gen = self._g9_gen

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """可逆路径。x 最后一维必须是 self.dim。"""
        if not self.use_reversible:
            return self.teacher_forward(x, *args, **kwargs)
        self._tick()
        x1, x2 = self._split(x)
        y1, y2 = self.coupling(x1, x2)
        return torch.cat([y1, y2], dim=-1)

    def teacher_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """原普通残差路径，作为对齐目标。"""
        h = x + self.blk_a(x, *args, **kwargs)
        return h + self.blk_b(h, *args, **kwargs)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        if not self.use_reversible:
            raise RuntimeError("use_reversible=False 时没有可逆路径")
        self._tick()
        y1, y2 = self._split(y)
        x1, x2 = self.coupling.inverse(y1, y2)
        return torch.cat([x1, x2], dim=-1)

    def freeze_blocks(self):
        """冻结教师块，只训练投影（热启动常用）。"""
        for p in self.blk_a.parameters():
            p.requires_grad_(False)
        for p in self.blk_b.parameters():
            p.requires_grad_(False)

    def unfreeze_blocks(self):
        for p in self.blk_a.parameters():
            p.requires_grad_(True)
        for p in self.blk_b.parameters():
            p.requires_grad_(True)


class _WrappedBranch(nn.Module):
    """in_proj → 原残差块 → out_proj，输出残差增量。"""

    def __init__(self, inp: nn.Module, blk: nn.Module, outp: nn.Module):
        super().__init__()
        self.inp, self.blk, self.outp = inp, blk, outp
        # G9：绑定本地引用，减少每次分支调用的属性查找；投影合成缓存由
        # ReversiblePair 通过 _g9_gen 注入，末尾 outp 直接复用该缓存。
        # 用 object.__setattr__ 避免 nn.Module 把同一子模块重复注册进 state_dict。
        object.__setattr__(self, "_call_inp", inp)
        object.__setattr__(self, "_call_blk", blk)
        object.__setattr__(self, "_call_outp", outp)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self._call_outp(self._call_blk(self._call_inp(x), *args, **kwargs))


class AlignmentLoss(nn.Module):
    """函数对齐：L_align = D_KL(P_rev || P_base) + 可选 latent / velocity / 多噪声项。

    KL 实现：把输出展平为 (B, -1) 后做 softmax 分类分布，
    `kl_div(log_p_base, p_rev)` 即 KL(P_rev || P_base)。
    ⚠ 这是一个「函数对齐代理目标」，不是对生成质量的承诺。
    """

    def __init__(self, kl_weight: float = 1.0, latent_weight: float = 0.0,
                 velocity_weight: float = 0.0, multi_noise_weight: float = 0.0,
                 eps: float = 1e-8):
        super().__init__()
        self.kl_w = float(kl_weight)
        self.lat_w = float(latent_weight)
        self.vel_w = float(velocity_weight)
        self.mn_w = float(multi_noise_weight)
        self.eps = float(eps)
        # G9：base 分布统计缓存（base_out 不要求梯度且 tensor 未变时复用）。
        # _stat/_base_* 为普通属性，不进 state_dict；G9_ALIGN_STAT_CACHE=0 回滚。
        self._stat_cache = str(os.environ.get("G9_ALIGN_STAT_CACHE", "1")).strip().lower() \
            not in ("0", "false", "no", "off")
        self._base_key = None
        self._base_stat = None

    def forward(self, rev_out: torch.Tensor, base_out: torch.Tensor,
                latent_rev: Optional[torch.Tensor] = None,
                latent_base: Optional[torch.Tensor] = None,
                v_rev: Optional[torch.Tensor] = None,
                v_base: Optional[torch.Tensor] = None,
                multi_rev: Optional[Sequence[torch.Tensor]] = None,
                multi_base: Optional[Sequence[torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        parts: Dict[str, torch.Tensor] = {}

        if self.kl_w:
            p_rev = F.softmax(rev_out.reshape(rev_out.shape[0], -1).float(), dim=-1)
            bkey = None
            if self._stat_cache and not base_out.requires_grad:
                bkey = (base_out.data_ptr(), base_out._version,
                        tuple(base_out.shape), str(base_out.dtype), str(base_out.device))
            if bkey is not None and bkey == self._base_key:
                p_base = self._base_stat
            else:
                p_base = F.softmax(base_out.reshape(base_out.shape[0], -1).float(), dim=-1)
                if bkey is not None:
                    self._base_key, self._base_stat = bkey, p_base
            parts["kl"] = self.kl_w * F.kl_div(
                (p_base + self.eps).log(), p_rev, reduction="batchmean")

        if self.lat_w and latent_rev is not None and latent_base is not None:
            parts["latent"] = self.lat_w * F.mse_loss(
                latent_rev.float(), latent_base.float())

        if self.vel_w and v_rev is not None and v_base is not None:
            parts["velocity"] = self.vel_w * F.mse_loss(
                v_rev.float(), v_base.float())

        if self.mn_w and multi_rev is not None and multi_base is not None:
            if len(multi_rev) != len(multi_base):
                raise ValueError("multi_rev / multi_base 长度不一致")
            parts["multi_noise"] = self.mn_w * torch.stack([
                F.mse_loss(a.float(), b.float()) for a, b in zip(multi_rev, multi_base)
            ]).mean()

        parts["total"] = sum(parts.values()) if parts else rev_out.sum() * 0.0
        return parts


def build_warmstart(blk_a: nn.Module, blk_b: nn.Module, dim: int,
                    mode: str = "midpoint", proj_rank: int = 64,
                    use_reversible: Optional[bool] = None) -> ReversiblePair:
    """构造可逆对。默认开启；use_reversible=False 强制走教师残差（回滚）。"""
    if use_reversible is None:
        use_reversible = warmstart_enabled()
    return ReversiblePair(blk_a, blk_b, dim=dim, mode=mode,
                          proj_rank=proj_rank, use_reversible=use_reversible)


def align_step(pair: ReversiblePair, criterion: AlignmentLoss,
               optimizer: torch.optim.Optimizer, x: torch.Tensor,
               *args, **kwargs) -> Dict[str, float]:
    """一次对齐微调：教师 no_grad，学生可微，返回 loss 数值字典。"""
    pair.train()
    with torch.no_grad():
        base_out = pair.teacher_forward(x, *args, **kwargs)
    rev_out = pair(x, *args, **kwargs)
    parts = criterion(rev_out, base_out)
    optimizer.zero_grad(set_to_none=True)
    parts["total"].backward()
    optimizer.step()
    return {k: float(v.detach()) for k, v in parts.items()}


# ============================================================================
# J-13c: warmstart 侧辅助（OP_093/095/096 —— 辅助角色，非显存优化主来源）
# ----------------------------------------------------------------------------
# 这三个算子在 J-13 中只承担“可逆对的热启动 / 函数对齐 / 分支重算辅助”，
# 不单独作为显存优化来源；显存主收益来自 reversible_main.J13BackwardPolicy
# 的策略分配与 reversible_midpoint.ExplicitAdditiveInverse 的显式逆映射。
# 以下均为 opt-in 纯辅助函数：不修改 ReversiblePair 默认行为、不带参数、
# 不进 state_dict。回滚：不调用即可，原有路径完全不变。
# ============================================================================

def j13_pair_plan(pair: ReversiblePair) -> Dict[str, str]:
    """返回 ReversiblePair 在 J-13 下的按子图反向策略建议（opt-in，纯函数）。

      - 可逆分支 F/G（耦合）内部状态可重建 → 'reversible'；
      - blk_a / blk_b 内部不可逆但可重算 → 'selective'；
      - 教师直通路 teacher_forward 重算成本高 → 'normal'。
    只输出策略表供 J13BackwardPolicy 装配，不修改 pair 行为。
    """
    plan: Dict[str, str] = {}
    if getattr(pair, "use_reversible", False):
        plan["f_branch"] = "reversible"
        plan["g_branch"] = "reversible"
        plan["blk_a"] = "selective"
        plan["blk_b"] = "selective"
    else:
        plan["teacher"] = "normal"
    return plan


def j13_selective_branch(pair: ReversiblePair, which: str,
                         x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """opt-in：单独执行一次 F/G 分支前向，供外层策略在 selective / reversible
    之间切换。which ∈ {'f','g'}。不改变 pair.forward 默认行为。
    """
    which = str(which).lower()
    if which == "f":
        return pair._f_net()(x, *args, **kwargs)
    if which == "g":
        return pair._g_net()(x, *args, **kwargs)
    raise ValueError(f"未知分支: {which!r}，应为 'f' 或 'g'")
