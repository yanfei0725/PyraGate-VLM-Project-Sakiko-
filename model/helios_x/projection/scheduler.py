"""HX7 · Layer 5 Compute Scheduler（选择性调用 / 跨深度复用 / 预算控制）。

继承块不是每层都调用——那会把外部模型计算量叠满。按三层证据决定：
  1. alignment.accepted  : 对齐质量不过阈值 → 不调用（无法对齐不迁移）
  2. importance/结构 token: 重要 token 硬保留，其余按预算稀疏
  3. budget_ratio        : 每步允许调用的最大比例

跨深度复用：已算过的继承结果按 (layer, data_ptr, version) 缓存，
同一子图重复读取不重复执行 F_s。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from .alignment import AlignmentResult


@dataclass
class CallDecision:
    """单个块/token 的调用裁决。"""

    invoke: bool
    reason: str
    layer: int
    token_indices: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))


@dataclass
class ScheduleReport:
    layers: List[int]
    decisions: List[CallDecision]
    reuse_hits: int
    total_invoked: int

    def as_dict(self) -> dict:
        return {
            "layers": self.layers,
            "invoke_layers": [d.layer for d in self.decisions if d.invoke],
            "reuse_hits": self.reuse_hits,
            "total_invoked": self.total_invoked,
            "reasons": {d.layer: d.reason for d in self.decisions},
        }


class ComputeScheduler:
    """按对齐质量 + 预算 + 跨深度复用决定继承块调用。纯控制逻辑，无参数。"""

    def __init__(
        self,
        *,
        budget_ratio: float = 0.5,
        require_alignment: bool = True,
        max_cache: int = 16,
    ):
        self.budget_ratio = min(1.0, max(0.0, float(budget_ratio)))
        self.require_alignment = bool(require_alignment)
        self.max_cache = int(max_cache)
        self._cache: Dict[Any, torch.Tensor] = {}
        self._order: List[Any] = []

    def _cache_get(self, key: Any) -> Optional[torch.Tensor]:
        if key in self._cache:
            self._order.remove(key)
            self._order.append(key)
            return self._cache[key]
        return None

    def _cache_put(self, key: Any, value: torch.Tensor) -> None:
        if key in self._cache:
            self._order.remove(key)
        elif len(self._order) >= self.max_cache:
            old = self._order.pop(0)
            self._cache.pop(old, None)
        self._cache[key] = value
        self._order.append(key)

    def decide(
        self,
        *,
        layer: int,
        alignment: Optional[AlignmentResult],
        importance: Optional[torch.Tensor] = None,
        hard_keep: Optional[torch.Tensor] = None,
        num_tokens: Optional[int] = None,
    ) -> CallDecision:
        """决定某层是否调用继承块，以及作用在哪些 token。

        importance: [N] 分数；hard_keep: [N] bool，重要 token 硬保留。

        ★ 所有索引张量必须跟随输入 device（importance 优先，其次 hard_keep）。
          否则 GPU 上返回 CPU 索引，GCFProjection.index_copy 会因跨设备崩溃。
        """
        if self.require_alignment and (alignment is None or not alignment.accepted):
            return CallDecision(False, "alignment_rejected", layer)
        device = None
        for t in (importance, hard_keep):
            if isinstance(t, torch.Tensor):
                device = t.device
                break
        if device is None:
            device = torch.device("cpu")
        n = int(num_tokens or (importance.numel() if importance is not None else 0))
        if n == 0:
            return CallDecision(False, "empty_tokens", layer)
        if hard_keep is None:
            hard_keep = torch.zeros(n, dtype=torch.bool, device=device)
        else:
            hard_keep = hard_keep.reshape(-1).bool().to(device)
        keep_n = int(hard_keep.sum().item())
        # 硬保留 token 始终调用；其余按预算
        quota = max(keep_n, int(round(n * self.budget_ratio)))
        if importance is None:
            return CallDecision(True, f"budget_quota={quota}/{n}", layer,
                                torch.arange(n, dtype=torch.long, device=device))
        imp = importance.reshape(-1).float().to(device)
        budget = max(keep_n, int(round(self.budget_ratio * imp.numel())))
        idx = torch.topk(imp, min(budget, imp.numel())).indices
        idx = torch.unique(torch.cat([idx, torch.nonzero(hard_keep).flatten()]))
        return CallDecision(True, f"importance_topk+hard_keep={idx.numel()}/{n}", layer, idx)

    def cached_inherit(
        self,
        key: Any,
        compute,
    ) -> tuple[torch.Tensor, bool]:
        """跨深度复用：命中缓存直接返回，否则计算并缓存。返回 (值, 是否命中)。"""
        hit = self._cache_get(key)
        if hit is not None:
            return hit, True
        val = compute()
        self._cache_put(key, val)
        return val, False

    def clear(self) -> None:
        self._cache.clear()
        self._order.clear()

    def schedule(
        self,
        *,
        num_layers: int,
        alignments: List[Optional[AlignmentResult]],
    ) -> ScheduleReport:
        """一次性给所有层做调度（审计用，不执行前向）。"""
        decisions = []
        hits = 0
        invoked = 0
        for j in range(int(num_layers)):
            al = alignments[j] if j < len(alignments) else None
            d = self.decide(layer=j, alignment=al, num_tokens=1)
            decisions.append(d)
            if d.invoke:
                invoked += 1
        return ScheduleReport(list(range(int(num_layers))), decisions, hits, invoked)


__all__ = ["CallDecision", "ScheduleReport", "ComputeScheduler"]
