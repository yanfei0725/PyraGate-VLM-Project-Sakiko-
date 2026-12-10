"""因果收益反馈（Causal Utility Feedback）。

方案 27s §二.5：
    U(P_i) = ΔQ_receiver - λ C(P_i)
贡献必须来自"接收端任务表现的变化"，不能只看 Gate 值/注意力权重/梯度大小。

这里提供两层：
  * ``CausalUtilityEvaluator``：在线轻量代理。用接收端注意力峰值 x 包置信度
    减去通信成本，做逐类型 EMA，只用于**调整发送优先级**，不当作因果证据；
  * ``paired_counterfactual``：离线配对反事实。同一 batch 跑两次前向
    （开/关某类包），用真实 loss 差估 ΔQ。结论以这个为准。
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Iterable, Optional

import torch

from .packets import PacketType


class CausalUtilityEvaluator:
    def __init__(self, decay: float = 0.95, cost: float = 0.01,
                 floor: float = 0.0):
        self.decay = float(decay)
        self.cost = float(cost)
        self.floor = float(floor)
        self.ema: Dict[str, float] = {p.value: 0.0 for p in PacketType.ordered()}
        self.count: Dict[str, int] = {p.value: 0 for p in PacketType.ordered()}

    def update(self, ptype: PacketType | str, attention_peak: float,
               confidence: float) -> float:
        key = ptype.value if isinstance(ptype, PacketType) else str(ptype)
        u = float(attention_peak) * float(confidence) - self.cost
        self.ema[key] = self.decay * self.ema.get(key, 0.0) + (1 - self.decay) * u
        self.count[key] = self.count.get(key, 0) + 1
        return self.ema[key]

    def priority(self, ptype: PacketType | str) -> float:
        key = ptype.value if isinstance(ptype, PacketType) else str(ptype)
        # 映射到 [0.25, 1]：长期无效的包降频但不归零，避免完全断供。
        u = self.ema.get(key, 0.0)
        return float(min(1.0, max(0.25, 0.5 + 2.0 * u)))

    def report(self) -> dict:
        return {"ema": dict(self.ema), "count": dict(self.count),
                "priority": {k: self.priority(k) for k in self.ema}}

    def reset(self) -> None:
        for k in self.ema:
            self.ema[k] = 0.0
            self.count[k] = 0


@torch.no_grad()
def paired_counterfactual(forward_fn: Callable[[], torch.Tensor],
                          disable_fn: Callable[[], object]) -> float:
    """离线配对反事实：返回 ``loss(开) - loss(关)``。

    用法::

        base = paired_counterfactual(lambda: model(batch), lambda: nullcontext())
        # 若要单独测某类包：
        with disable_packet(PacketType.MOTION):
            cf = model(batch)
        delta = base_loss - cf_loss

    约定：正数 = 该包降低了 loss（有正收益）。本函数只做一次开关对照，
    多次重复请自行包循环并取中位数，避免单次噪声。
    """
    on = float(forward_fn().detach().float().mean())
    ctx = disable_fn()
    if hasattr(ctx, "__enter__"):
        with ctx:
            off = float(forward_fn().detach().float().mean())
    else:  # 允许 disable_fn 自己完成开关并返回标量
        off = float(ctx)
    return on - off


@contextmanager
def disable_packet(flag: dict, ptype: PacketType):
    """临时把某类包从控制计划里关掉（配合 SCF 的 type_gain 使用）。"""
    old = flag.get(ptype.value, 1.0)
    flag[ptype.value] = 0.0
    try:
        yield flag
    finally:
        flag[ptype.value] = old
