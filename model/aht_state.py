# -*- coding: utf-8 -*-
"""ASC（Asynchronous State Consistency）状态信封与一致性协议脚手架。

原则文档要点
------------
AHT 允许不同计算单元使用不同噪声时间；若没有状态一致性约束，会出现
Structure 认为物体在左、Rendering 画在右，或时序身份连续而局部外观跳变等
不一致。ASC 不是普通额外 loss，而是**状态传输协议**：

- 每条链输出带噪声时间标记的状态；
- 状态交换时记录来源链、时间步、版本、置信度；
- 接收链按自身噪声状态决定如何消费；
- 冲突时做约束校验，而不是盲目平均两个结果；
- 缓存键必须纳入噪声时间、链路、版本、条件分支，不同时间状态不能错复用。

本模块为 L1 脚手架：只定义信封结构、兼容性判定与缓存键；一致性损失/约束校验
在后续阶段接入训练器，当前不进 loss、不持参数。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch


@dataclass
class ASCState:
    """带元数据的链上状态信封。

    Attributes:
        h: 状态表示张量（任意形状，保留梯度）。
        sigma: 该状态对应的噪声时钟 [B,1] 或标量。
        confidence: 置信度 [B,1]，0~1；缺省按全 1。
        version: 状态版本号（同一链内每次更新自增）。
        source: 来源链/单元名（``struct`` / ``render_coarse`` /
            ``render_fine`` / ``temporal`` / ``hwm``）。
        cond_branch: 条件分支标识（full/partial/uncond 等），进缓存键。
    """

    h: torch.Tensor
    sigma: Optional[torch.Tensor] = None
    confidence: Optional[torch.Tensor] = None
    version: int = 0
    source: str = ""
    cond_branch: str = "full"

    def cache_key(self, sigma_round: int = 2) -> Tuple[Any, ...]:
        """缓存键：链路 + 量化噪声时间 + 版本 + 条件分支。

        注意：h 是张量不进哈希；键只描述「这份状态属于哪个时间/版本/分支」，
        避免把不同噪声状态或不同条件分支的缓存错误复用。
        """
        sig = None
        if self.sigma is not None:
            sig = round(float(self.sigma.detach().float().mean()), sigma_round)
        return (self.source, sig, int(self.version), self.cond_branch)

    def compatible(self, other: "ASCState", sigma_tol: float = 0.15) -> bool:
        """两份状态是否可互相消费/融合。

        判定：同一条件分支；版本差在窗口内；噪声时钟足够接近。
        跨链交换时允许 σ 有差异（异步本就不同步），超过 tol 视为冲突，
        走约束校验而不是直接融合。
        """
        if self.cond_branch != other.cond_branch:
            return False
        if abs(self.version - other.version) > 1:
            return False
        if self.sigma is None or other.sigma is None:
            return True
        s0 = float(self.sigma.detach().float().mean())
        s1 = float(other.sigma.detach().float().mean())
        return abs(s0 - s1) <= sigma_tol

    def merge(self, other: "ASCState") -> Tuple[Optional[torch.Tensor], str]:
        """置信度加权融合；不兼容时返回 (None, "conflict")，不盲目平均。

        后续阶段可在 conflict 分支接 HWM 约束校验/冲突仲裁；脚手架只给协议出口。
        """
        if not self.compatible(other):
            return None, "conflict"
        c0 = 1.0 if self.confidence is None else self.confidence
        c1 = 1.0 if other.confidence is None else other.confidence
        w0 = torch.as_tensor(c0, dtype=self.h.dtype, device=self.h.device)
        w1 = torch.as_tensor(c1, dtype=self.h.dtype, device=self.h.device)
        denom = (w0 + w1).clamp(min=1e-6)
        fused = (w0 * self.h + w1 * other.h) / denom
        return fused, "merged"


def state_bus_to_cache_prefix(bus: Optional[Dict[str, ASCState]]) -> Tuple[Any, ...]:
    """把状态总线的缓存键汇总成前缀，供运行层（X3D/TeaCache）扩展缓存键。"""
    if not bus:
        return ()
    return tuple(bus[k].cache_key() for k in sorted(bus.keys()))
