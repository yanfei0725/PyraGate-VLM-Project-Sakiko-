#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""可逆残差接入主干（默认关 + 显式开启；2026-12-10 实测翻默认）。

设计边界（严格遵守用户约束）：

* 不改动 UViTBlock 外部接口：输入 [B,N,C] -> 输出 [B,N,C]；
  U-Net 的 skip_feats / repa tap / clsc tap / gidx / head 全部不动。
* 通道拆半加性耦合：y1 = x1 + F(x2); y2 = x2 + G(y1)。
  F/G 复用本块的 attention / FFN 子层（低秩投影 half -> dim -> half）。
* 零初始化 out 投影 => step0 严格恒等（与 AdaLN-Zero gate=0 同语义）。
* 显存：提供 custom-autograd 路径（只保存输出，反向用逆函数重建输入），
  也提供 standard-autograd 路径（逐位等价、便于 A/B 对照）。
  注意：本模块**不**承诺"更快"或"生成质量更好"，可逆性本身不等于这两者。
* 回滚：PYRAGATE_MAIN_REVERSIBLE=1 显式开启；默认 0（关）走原标准残差，
  本模块构造时不创建任何参数（不产生孤儿权重）。
  默认值 2026-12-10 由开翻关，依据见 `main_reversible_enabled()` 的实测表。

显存机理（诚实口径）：
  与 ckpt_scope="block" 的 gradient checkpoint 叠加时，standard 路径会把块内
  激活全部留存，属负优化；只有 custom 路径省掉"每块输入 z"的保存。
  实际收益必须在真实形状上 A/B 实测，本文件不预声明数值。
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "main_reversible_enabled", "custom_backward_enabled",
    "reversible_mode", "reversible_rank", "ReversibleResidual",
]


def _flag(name: str, default: bool = True) -> bool:
    v = str(os.environ.get(name, "1" if default else "0")).strip().lower()
    return v not in ("0", "false", "no", "off", "")


def main_reversible_enabled() -> bool:
    """默认关闭；PYRAGATE_MAIN_REVERSIBLE=1 显式开启。

    2026-12-10 端到端实测（WSL/7900XT, shape=(1,48,4,28,48), accum=4, seed=1234,
    4 步，唯一变量）翻转了默认值：

      | 臂 | bwd   | 总/步 | 峰值显存 |
      |----|-------|-------|----------|
      | 可逆 ON  | 8.38s | 16.0s | 16.72GB |
      | 可逆 OFF | 4.78s | 12.3s | 16.47GB |

    即可逆在这里**既慢 23% 又多吃 250MB**。机理：`sakiko._blk_call` 对可逆块
    跳过 block checkpoint，于是 16 个块的激活全部留存不重算，反向还要额外跑
    一次重建前向，bwd 被抬 75%。本模块文档第 18-21 行早就写明"与 block ckpt
    叠加属负优化"，此前的微基准（22.2ms vs 28.3ms）只测主干孤岛，没算这层，
    结论不成立。故默认改为 OFF，需要时用 =1 显式开回。
    """
    return _flag("PYRAGATE_MAIN_REVERSIBLE", False)


def custom_backward_enabled() -> bool:
    """PYRAGATE_MAIN_REVERSIBLE_CUSTOM_BWD=0 退回标准 autograd（A/B 用）。"""
    return _flag("PYRAGATE_MAIN_REVERSIBLE_CUSTOM_BWD", True)


def reversible_mode() -> str:
    m = str(os.environ.get("PYRAGATE_MAIN_REVERSIBLE_MODE", "midpoint")).strip().lower()
    return m if m in ("midpoint", "leapfrog") else "midpoint"


def reversible_rank() -> int:
    try:
        return max(0, int(os.environ.get("PYRAGATE_MAIN_REVERSIBLE_RANK", "64")))
    except ValueError:
        return 64


class _LowRankProj(nn.Module):
    """half -> dim 或 dim -> half 的低秩通道投影。rank<=0 时退化为全秩 Linear。

    G9 严格等价优化：下投影 W_down 与上投影 W_up 预合成为单一有效矩阵
    ``W = W_up @ W_down``（形状 [out,in]），一次 F.linear 完成；由调用方
    （ReversibleResidual）在每次 forward 提供 generation 号，在下投影分支内
    复用同一合成矩阵（两次 midpoint 分支共享），generation 变化即失效。
    ``_g9_*`` 为普通属性，不进 state_dict；参数名/key 完全不变。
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
        if x.dtype != self.up.weight.dtype:
            x = x.to(self.up.weight.dtype)
        gen = self._g9_gen
        if (self.down is not None and gen is not None
                and gen == self._g9_used_gen and self._g9_w is not None):
            w = self._g9_w
        elif self.down is not None:
            # 合成仍挂在 autograd 图上，梯度照常回传 down/up。
            w = torch.mm(self.up.weight, self.down.weight)
            if gen is not None:
                self._g9_used_gen = gen
                self._g9_w = w
        else:
            w = self.up.weight
        b = self.up.bias
        x = F.linear(x, w, b)
        return x.to(self.up.weight.dtype)

    def zero_init(self):
        """出口投影零初始化：耦合增量 = 0，step0 严格恒等。"""
        nn.init.zeros_(self.up.weight)
        if self.up.bias is not None:
            nn.init.zeros_(self.up.bias)
        if self.down is not None:
            nn.init.zeros_(self.down.weight)
        # 权重被原地改写，作废旧合成缓存。
        self._g9_used_gen = None
        self._g9_w = None


class _SplitHalf:
    """不可学习工具：沿最后一维拆两半。"""

    @staticmethod
    def split(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = x.shape[-1]
        return x[..., :c // 2], x[..., c // 2:]


def _rev_standard(x1, x2, rev, f_fn, g_fn, mode):
    """标准 autograd 的可逆耦合（对照路径，不省激活）。

    故意不写成 torch.autograd.Function：让引擎正常建图，
    保证 F/G 内部的参数梯度逐位正确，作为 custom 路径的 A/B 基准。
    """
    y1 = x1 + rev.step_f(x2, f_fn, mode)
    y2 = x2 + rev.step_g(y1, g_fn, mode)
    return y1, y2


class _RevMemoryFn(torch.autograd.Function):
    """省激活的可逆耦合：只保存输出 y1/y2；反向先逆推 x，再重算前向求梯度。

    与 torch.utils.checkpoint 的区别：不保存块输入，输入由输出+逆函数重建。
    参数梯度用 torch.autograd.grad 在重算图上取得。
    """

    @staticmethod
    def forward(ctx, x1, x2, rev, f_fn, g_fn, mode):
        ctx.rev = rev
        ctx.f_fn = f_fn
        ctx.g_fn = g_fn
        ctx.mode = mode
        y1 = x1 + rev.step_f(x2, f_fn, mode)
        y2 = x2 + rev.step_g(y1, g_fn, mode)
        ctx.save_for_backward(y1.detach(), y2.detach())
        return y1, y2

    @staticmethod
    def backward(ctx, g_y1, g_y2):
        rev, f_fn, g_fn, mode = ctx.rev, ctx.f_fn, ctx.g_fn, ctx.mode
        y1, y2 = ctx.saved_tensors
        # 精确逆加性耦合：x2 = y2 - G(y1); x1 = y1 - F(x2)
        # G9：新的一轮可逆分支，作废旧 generation 的合成投影缓存。
        rev._tick()
        x2 = y2 - rev.step_g(y1, g_fn, mode)
        x1 = y1 - rev.step_f(x2, f_fn, mode)
        with torch.enable_grad():
            # 重算图必须重新合成投影，避免复用 no_grad 阶段无图的缓存 W。
            rev._tick()
            x1r = x1.detach().requires_grad_(True)
            x2r = x2.detach().requires_grad_(True)
            y1r = x1r + rev.step_f(x2r, f_fn, mode)
            y2r = x2r + rev.step_g(y1r, g_fn, mode)
            params = [p for p in rev.parameters() if p.requires_grad]
            # f_fn/g_fn 可能持有 rev 之外的可训参数（例如复用块的子层），
            # 由调用方通过 rev.extra_params 注册。
            params += [p for p in getattr(rev, "extra_params", ()) if p.requires_grad]
            grads = torch.autograd.grad(
                (y1r, y2r), [x1r, x2r] + params,
                grad_outputs=(g_y1, g_y2), allow_unused=True,
            )
            g_x1, g_x2 = grads[0], grads[1]
            for p, gp in zip(params, grads[2:]):
                if gp is not None:
                    if p.grad is None:
                        p.grad = gp.detach().clone()
                    else:
                        p.grad = p.grad + gp.detach()
        return g_x1, g_x2, None, None, None, None


class ReversibleResidual(nn.Module):
    """通道拆半的可逆残差包装。f_fn/g_fn 由调用方按块构造（闭包，吃半维 -> 半维增量）。

    f_fn/g_fn 签名：fn(half_tensor) -> half_tensor_delta。
    rev.extra_params 用于登记 f_fn/g_fn 内部、不属于 rev 的可训参数
    （例如复用块自身的 attn/ffn/norm 权重），供 custom backward 求梯度。
    """

    def __init__(self, dim: int, rank: Optional[int] = None,
                 mode: Optional[str] = None):
        super().__init__()
        self.dim = int(dim)
        self.half = self.dim // 2
        if self.half < 1:
            raise ValueError(f"dim 太小无法拆半: {dim}")
        r = reversible_rank() if rank is None else int(rank)
        self.mode = reversible_mode() if mode is None else str(mode).lower()
        assert self.mode in ("midpoint", "leapfrog"), self.mode

        self.in_a = _LowRankProj(self.half, self.dim, r)
        self.out_a = _LowRankProj(self.dim, self.half, r)
        self.in_b = _LowRankProj(self.half, self.dim, r)
        self.out_b = _LowRankProj(self.dim, self.half, r)
        # step0 恒等：out 投影全零。down 也零初始化，避免首步无意义的随机扰动。
        for p in (self.out_a, self.out_b, self.in_a, self.in_b):
            p.zero_init()
        self.extra_params: Tuple[nn.Parameter, ...] = ()

    def _tick(self) -> None:
        """G9：递增分支 generation，使低秩合成投影缓存按“每轮前向”失效。"""
        self._g9_gen = getattr(self, "_g9_gen", 0) + 1
        for p in (self.in_a, self.out_a, self.in_b, self.out_b):
            if p is not None:
                p._g9_gen = self._g9_gen

    def branch(self, x: torch.Tensor, proj_in: nn.Module, proj_out: nn.Module,
               fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        # 投影/子层可能处于 fp32（混合精度）；耦合增量必须回到输入 dtype，
        # 否则 x1 + delta 会触发 BF16 != FP32 的 matmul/加法错误。
        return proj_out(fn(proj_in(x))).to(x.dtype)

    def step_f(self, x2: torch.Tensor, f_fn, mode: str) -> torch.Tensor:
        if mode == "midpoint":
            return self.branch(x2 + 0.5 * self.branch(x2, self.in_a, self.out_a, f_fn),
                               self.in_a, self.out_a, f_fn)
        v = self.branch(x2, self.in_a, self.out_a, f_fn)
        return v + 0.5 * self.branch(x2 + v, self.in_a, self.out_a, f_fn)

    def step_g(self, y1: torch.Tensor, g_fn, mode: str) -> torch.Tensor:
        if mode == "midpoint":
            return self.branch(y1 + 0.5 * self.branch(y1, self.in_b, self.out_b, g_fn),
                               self.in_b, self.out_b, g_fn)
        v = self.branch(y1, self.in_b, self.out_b, g_fn)
        return v + 0.5 * self.branch(y1 + v, self.in_b, self.out_b, g_fn)

    def inverse(self, y: torch.Tensor, f_fn, g_fn) -> torch.Tensor:
        self._tick()
        y1, y2 = _SplitHalf.split(y)
        x2 = y2 - self.step_g(y1, g_fn, self.mode)
        x1 = y1 - self.step_f(x2, f_fn, self.mode)
        return torch.cat([x1, x2], dim=-1)

    def forward(self, x: torch.Tensor, f_fn, g_fn) -> torch.Tensor:
        self._tick()
        x1, x2 = _SplitHalf.split(x)
        if torch.is_grad_enabled() and x.requires_grad and custom_backward_enabled():
            y1, y2 = _RevMemoryFn.apply(x1, x2, self, f_fn, g_fn, self.mode)
        else:
            y1, y2 = _rev_standard(x1, x2, self, f_fn, g_fn, self.mode)
        return torch.cat([y1, y2], dim=-1)


# ============================================================================
# J-13: Reversible Reconstruction + Selective Recompute（联合算子，opt-in）
# ----------------------------------------------------------------------------
# 默认关闭：未设置 PYRAGATE_J13 时 j13_enabled()=False，下面所有类/函数不改
# 变任何现有默认路径；只有显式构造 J13BackwardPolicy(enabled=True) 或设置
# PYRAGATE_J13=1 才启用。新增代码不创建任何参数、不进 state_dict、不改任何
# 现有类的签名/参数名/key。
#
# 反向策略（按子图可逆性分配）：
#   reversible : 内部状态可重建（加性耦合）→ 用显式逆映射重建，不保存块输入；
#   selective  : 状态不可逆但可重算 → 选择性 checkpoint，只保存边界张量；
#   normal     : 重算成本过高 → 常规 autograd，保存全部激活。
#
# 防嵌套重复重算：outer_checkpoint() 上下文内，selective 子图自动降级为
# normal（直接执行），避免“外层 block checkpoint + 内层 FFN checkpoint”
# 双重保存边界导致的重复重算。
#
# 回滚：PYRAGATE_J13=0 / 不构造本类 → 完全走原有路径。
# ============================================================================

import contextlib as _ctx
import torch.utils.checkpoint as _torch_ckpt


def j13_enabled() -> bool:
    """J-13 总开关：默认关，PYRAGATE_J13=1 开启。"""
    return _flag("PYRAGATE_J13", False)


class J13BackwardPolicy:
    """按子图可逆性分配反向策略的 opt-in 联合算子（J-13）。

    三种策略：
      REVERSIBLE ('reversible'): 内部状态可重建（加性耦合）→ 用逆映射重建输入，
        不保存块输入；梯度由可逆包装自身的 custom backward 负责。
      SELECTIVE ('selective'): 状态不可逆但可重算 → torch.utils.checkpoint，
        只保存子图边界张量，反向重算子图内部。
      NORMAL ('normal'): 重算成本过高 → 常规 autograd，保存全部激活。

    防嵌套重复重算：当外层已声明进入 checkpoint（outer_checkpoint 上下文）时，
    内部 SELECTIVE 子图自动降级为 NORMAL 直接执行，避免双重重算。
    """

    REVERSIBLE = "reversible"
    SELECTIVE = "selective"
    NORMAL = "normal"
    _ALL = (REVERSIBLE, SELECTIVE, NORMAL)

    def __init__(self, assignments=None, default=None, enabled=None):
        self.enabled = j13_enabled() if enabled is None else bool(enabled)
        self.default = default if default in self._ALL else self.NORMAL
        self._assign = {}
        for k, v in dict(assignments or {}).items():
            if v in self._ALL:
                self._assign[str(k)] = v
        self._ckpt_depth = 0
        self.stats = {"reversible": 0, "selective": 0, "normal": 0,
                      "nested_skip": 0}

    def set(self, name: str, strategy: str):
        if strategy not in self._ALL:
            raise ValueError(f"未知 J-13 策略: {strategy!r}")
        self._assign[str(name)] = strategy
        return self

    def strategy_for(self, name: str) -> str:
        if not self.enabled:
            return self.NORMAL
        return self._assign.get(str(name), self.default)

    @_ctx.contextmanager
    def outer_checkpoint(self):
        """声明外层已进入 block checkpoint；内部 selective 子图据此降级防嵌套。"""
        self._ckpt_depth += 1
        try:
            yield self
        finally:
            self._ckpt_depth -= 1

    def run(self, name: str, fn: Callable, *args, **kwargs):
        """按分配策略执行 fn（薄包装，便于 A/B 与统计）。"""
        strat = self.strategy_for(name)
        if strat == self.REVERSIBLE:
            self.stats["reversible"] += 1
            # 可逆路径不缓存输入；反向由 fn 自身的可逆 autograd 负责。
            return fn(*args, **kwargs)
        if strat == self.SELECTIVE:
            if self._ckpt_depth > 0:
                # 外层已 checkpoint → 内层不重复重算（降级为 normal 直接执行）。
                self.stats["nested_skip"] += 1
                return fn(*args, **kwargs)
            self.stats["selective"] += 1
            if torch.is_grad_enabled():
                return _torch_ckpt.checkpoint(fn, *args, use_reentrant=False, **kwargs)
        self.stats["normal"] += 1
        return fn(*args, **kwargs)

    def plan(self) -> dict:
        """返回当前策略快照（只读副本），便于审计与测试。"""
        return {"enabled": self.enabled, "default": self.default,
                "assignments": dict(self._assign), "ckpt_depth": self._ckpt_depth,
                "stats": dict(self.stats)}


def j13_recompute_inputs(reversible, y: torch.Tensor, f_fn, g_fn) -> torch.Tensor:
    """J-13 辅助：从输出 y 用显式逆映射重建块输入（opt-in）。

    等价于 reversible.inverse(y, f_fn, g_fn)；独立函数便于策略层显式调用。
    显式逆映射：x2 = y2 - G(y1); x1 = y1 - F(x2)。
    """
    return reversible.inverse(y, f_fn, g_fn)
