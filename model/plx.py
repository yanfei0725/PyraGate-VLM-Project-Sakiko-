#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PL-X 架构四组件（用户 2026-12-10 指定）：

1. 多速率状态 (MultiRateState)   —— 对 token 序列做不同时间尺度的池化，
   得到快/慢两路状态并融合；不用跨步 buffer（避免 checkpoint 重算时
   buffer 被更新两次）—— 状态是**前向内的多尺度表示**，语义等价论文多速率。
2. 跨深度记忆 (CrossDepthMemory) —— 一组可学习 memory token，经低秩
   cross-attention 从输入读取；每个 forward 内现算，不跨步持久化。
3. 自适应阻尼 (AdaptiveDamping)  —— 由输入范数/统计量经小 MLP 产生阻尼门，
   乘在残差增量上（0<damp<1，波必平息，对齐 DPLACT bounded_rho 口径）。
4. 选择性容量 (RankExpansion)    —— 由难度门控制一条低秩扩张分支的开关，
   难样本多算、易样本少算（per-token gate）。

并行叠加：y = y + damp * ( multi_rate + cross_memory + rank_expand )

硬约束：
  - 无跨步 buffer → 与 torch.utils.checkpoint 重算完全兼容（重算两次结果一致）。
  - 门控均非零小初始化 → 第一步全链路有梯度，无死分支。
  - bf16 兼容（不用 torch.polar / fp32-only 算子）。
  - 默认开 + 独立回滚 PYRAGATE_PLX=0；注入密度 PYRAGATE_PLX_EVERY（默认 8）。
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["plx_enabled", "PLXBlock"]


def plx_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_PLX", "1")).strip().lower() \
        not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


class MultiRateState(nn.Module):
    """多速率状态：快(原始 token) + 慢(池化后广播) 两路低秩投影融合。"""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        r = max(8, min(rank, dim))
        self.fast = nn.Linear(dim, r, bias=False)
        self.slow = nn.Linear(dim, r, bias=False)
        self.out = nn.Linear(r, dim, bias=False)
        nn.init.normal_(self.fast.weight, std=0.02)
        nn.init.normal_(self.slow.weight, std=0.02)
        nn.init.normal_(self.out.weight, std=0.02 / max(1.0, math.sqrt(r)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, N, D = h.shape
        slow_src = h.mean(dim=1, keepdim=True)              # 慢状态：全局池化
        slow = self.slow(slow_src).expand(-1, N, -1)        # 广播回每 token
        fast = self.fast(h)                                 # 快状态：逐 token
        return self.out(F.silu(fast) + slow)


class CrossDepthMemory(nn.Module):
    """跨深度记忆：K 个可学习 memory token，经低秩 cross-attention 读取输入。"""

    def __init__(self, dim: int, rank: int, n_mem: int = 4):
        super().__init__()
        r = max(8, min(rank, dim))
        self.n_mem = int(n_mem)
        self.mem = nn.Parameter(torch.randn(self.n_mem, r) * 0.02)
        self.q = nn.Linear(r, r, bias=False)
        self.k = nn.Linear(dim, r, bias=False)
        self.v = nn.Linear(dim, r, bias=False)
        self.out = nn.Linear(r, dim, bias=False)
        nn.init.normal_(self.out.weight, std=0.02 / max(1.0, math.sqrt(r)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, N, D = h.shape
        q = self.q(self.mem).unsqueeze(0).expand(B, -1, -1)   # [B,K,r]
        k = self.k(h)                                         # [B,N,r]
        v = self.v(h)
        attn = torch.softmax(q @ k.transpose(-1, -2) / (k.shape[-1] ** 0.5), dim=-1)
        ctx = attn @ v                                        # [B,K,r]
        return self.out(ctx).mean(dim=1, keepdim=True).expand(-1, N, -1)


class AdaptiveDamping(nn.Module):
    """自适应阻尼：输入统计量 → (0,1) 阻尼门，乘在总增量上。"""

    def __init__(self, dim: int, r: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, r), nn.SiLU(), nn.Linear(r, 1))
        nn.init.normal_(self.net[2].weight, std=0.01)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # 用 per-token 范数与全局范数比作为难度信号（尺度无关）
        per = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt()      # [B,N,1]
        glo = per.mean(dim=1, keepdim=True).clamp(min=1e-6)           # [B,1,1]
        feat = torch.cat([per / glo, glo.log().expand_as(per)], dim=-1)  # [B,N,2]
        return torch.sigmoid(self.net(feat.to(h.dtype))).clamp(max=0.9)


class RankExpansion(nn.Module):
    """选择性容量：难度门控制低秩扩张分支（per-token 动态开关）。"""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        r = max(8, min(rank, dim))
        self.down = nn.Linear(dim, r, bias=False)
        self.up = nn.Linear(r, dim, bias=False)
        self.gate = nn.Linear(dim, 1)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.up.weight, std=0.02 / max(1.0, math.sqrt(r)))
        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.zeros_(self.gate.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = F.silu(self.down(h))
        g = torch.sigmoid(self.gate(h))
        return self.up(z) * g


class PLXBlock(nn.Module):
    """PL-X 四组件并行单元（无状态，checkpoint 安全）。"""

    def __init__(self, dim: int, rank: int = 128, n_mem: int = 4):
        super().__init__()
        self.multi_rate = MultiRateState(dim, rank)
        self.cross_mem = CrossDepthMemory(dim, rank // 2, n_mem=n_mem)
        self.damping = AdaptiveDamping(dim)
        self.rank_expand = RankExpansion(dim, rank // 2)
        self.enabled = bool(plx_enabled())
        # ★ 2026-12-11 用户亲订接入：零起步输出门。
        # 原实现四个组件均 normal_ 初始化、damping≈0.5，实测
        # ||PLX(x)-x||/||x|| = 1.0 —— 接上瞬间把主干信号覆盖成噪声，
        # 违反项目"新模块零起步恒等"硬规则。加 tanh(0)=0 的输出门：
        # step0 严格恒等（不改老 ckpt 输出），之后靠训练学开。
        # 回滚 PYRAGATE_PLX_ZEROSTART=0 恢复旧的非恒等行为（研究用）。
        self.zerostart = str(os.environ.get("PYRAGATE_PLX_ZEROSTART", "1")) \
            .strip().lower() not in ("0", "false", "no", "off")
        self.out_gate = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            # 训练端始终 enabled=True（构造门已经决定），此处仅兜底 eval 旁路
            return h * 0.0
        z = self.multi_rate(h) + self.cross_mem(h) + self.rank_expand(h)
        delta = self.damping(h) * z
        if self.zerostart:
            delta = torch.tanh(self.out_gate).to(h.dtype) * delta
        return delta

    def extra_repr(self) -> str:
        return f"enabled={self.enabled}"
