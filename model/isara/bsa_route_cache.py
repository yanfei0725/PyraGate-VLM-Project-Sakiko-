"""
BSA Route Cache（P1-2，2026-12-08）——RAPID 风格的路由结果缓存，独立模块。

设计原则（对齐 BSA_X3D 审计报告 P1-2 与用户红线）：
  1. **默认开启、stats-only 接线**：按用户 2026-12-06 硬规则，新模块默认开，
     并由 attn_backend 的 bsa_sparse 路径调用记录路由统计；不改任何前向数值。
     回滚：`PYRAGATE_BSA_ROUTE_CACHE=0` 后 put/get 直接 no-op。
  2. **先验证相似度再谈复用**：提供 `route_similarity()`，先量化"相邻去噪步的
     稀疏模式是否相似"。不相似则复用无意义——这是启用缓存的先决条件。
  3. **缓存原始重要性分数，不是 Boolean Mask**（报告要求）：有了分数才能动态调
     稀疏率而不重跑完整路由。
  4. **训练期只统计、不复用**：沿用 sdsx/scf.py 的 `not grad_enabled` 范式；
     本模块默认不区分梯度状态，由调用方保证——文档明确训练禁跨步激活复用。

缓存条目（对齐文档 BSA_RouteCache）：
  block_importance / selected_blocks / head_type / sparsity_budget /
  routing_confidence / route_age / error_estimate
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

__all__ = ["RouteCacheEntry", "BSARouteCache", "route_similarity",
           "route_cache_enabled", "get_global_route_cache"]


def route_cache_enabled() -> bool:
    raw = str(os.environ.get("PYRAGATE_BSA_ROUTE_CACHE", "1")).lower()
    return raw not in ("0", "false", "no", "off")


@dataclass
class RouteCacheEntry:
    """一步的 BSA 路由快照。layer_id/head_group 由调用方填入，缺省视为不适用。"""
    step: int
    block_importance: Any = None       # 原始分数 tensor/np/list，由调用方决定
    selected_blocks: Any = None
    head_type: str = "unknown"         # spatial | temporal | mixed
    sparsity_budget: float = 0.0
    routing_confidence: float = 0.0
    route_age: int = 0
    error_estimate: float = 0.0
    created_at: float = field(default_factory=time.time)


class BSARouteCache:
    """轻量路由缓存：按 (layer_id, head_group) 分桶，每桶保留最近 max_age 条。

    不持有 CUDA 张量所有权：调用方若传入 tensor，请自行 .detach().cpu()，
    否则缓存会延长其存活（这正是 X3D 热路径踩过的坑）。
    """

    def __init__(self, max_age: int = 4, max_entries: int = 512,
                 enabled: Optional[bool] = None):
        self.max_age = int(max_age)
        self.max_entries = int(max_entries)
        self.enabled = route_cache_enabled() if enabled is None else bool(enabled)
        self._buckets: Dict[tuple, List[RouteCacheEntry]] = {}
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _bucket(layer_id: Optional[int], head_group: Optional[int]) -> tuple:
        return (layer_id if layer_id is not None else -1,
                head_group if head_group is not None else -1)

    def put(self, entry: RouteCacheEntry,
            layer_id: Optional[int] = None, head_group: Optional[int] = None) -> None:
        if not self.enabled:
            return
        b = self._bucket(layer_id, head_group)
        lst = self._buckets.setdefault(b, [])
        lst.append(entry)
        # 老化：只保留最近 max_age 条
        if self.max_age > 0:
            del lst[:-self.max_age]
        # 总量上限：超了清最老的桶
        if sum(len(v) for v in self._buckets.values()) > self.max_entries:
            oldest = min(self._buckets, key=lambda k: self._buckets[k][0].created_at)
            self._buckets.pop(oldest, None)

    def get(self, step: int,
            layer_id: Optional[int] = None, head_group: Optional[int] = None,
            max_age_steps: Optional[int] = None) -> Optional[RouteCacheEntry]:
        """取最近的、年龄不超过 max_age_steps 的路由快照。
        缺省 max_age_steps 取实例的 max_age（避免与 put 的老化窗口不一致）。"""
        if max_age_steps is None:
            max_age_steps = self.max_age
        if not self.enabled:
            return None
        b = self._bucket(layer_id, head_group)
        lst = self._buckets.get(b) or []
        for e in reversed(lst):
            if 0 <= step - e.step <= max_age_steps:
                self._hits += 1
                return e
        self._misses += 1
        return None

    def stats(self) -> dict:
        return {"enabled": self.enabled, "hits": self._hits, "misses": self._misses,
                "buckets": len(self._buckets),
                "entries": sum(len(v) for v in self._buckets.values())}


def route_similarity(prev: Any, cur: Any, eps: float = 1e-8) -> dict:
    """量化相邻两步稀疏模式相似度——启用 Route Cache 的先决条件检查。

    支持 list / numpy / torch tensor（后者不 import torch，用 .flatten()/运算接口）。
    返回：
      cosine   余弦相似度（1=完全一致）
      overlap  若输入是 0/1 mask：Jaccard 重叠；否则为 None
      mean_abs_diff  平均绝对差
    用法：把相邻去噪步的 selected_blocks/mask 传进来；若 cosine 长期 <0.9，
    说明稀疏模式不稳定，复用无意义，不要启用 Route Cache。
    """
    def _flat(x):
        if hasattr(x, "detach"):
            x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
        if hasattr(x, "reshape"):
            x = x.reshape(-1)
        else:
            x = [float(v) for v in x]
        return x

    a, b = _flat(prev), _flat(cur)
    if len(a) != len(b) or len(a) == 0:
        return {"cosine": 0.0, "overlap": None, "mean_abs_diff": float("inf"),
                "note": "shape mismatch or empty"}
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = sum(float(x) ** 2 for x in a) ** 0.5
    nb = sum(float(y) ** 2 for y in b) ** 0.5
    cos = dot / max(na * nb, eps)
    mad = sum(abs(float(x) - float(y)) for x, y in zip(a, b)) / len(a)
    overlap = None
    try:
        sa = {i for i, v in enumerate(a) if float(v) > 0.5}
        sb = {i for i, v in enumerate(b) if float(v) > 0.5}
        union = sa | sb
        overlap = len(sa & sb) / max(len(union), 1)
    except Exception:
        pass
    return {"cosine": round(cos, 6), "overlap": overlap,
            "mean_abs_diff": round(mad, 6),
            "note": "cosine>=0.9 且 overlap 稳定才建议启用 Route Cache"}


_GLOBAL_CACHE: Optional[BSARouteCache] = None


def get_global_route_cache() -> BSARouteCache:
    """进程内单例，供 attn_backend 默认 stats-only 接线使用。"""
    global _GLOBAL_CACHE
    if _GLOBAL_CACHE is None:
        _GLOBAL_CACHE = BSARouteCache(max_age=int(os.environ.get("BSA_ROUTE_MAX_AGE", "4")),
                                      max_entries=int(os.environ.get("BSA_ROUTE_MAX_ENTRIES", "512")))
    return _GLOBAL_CACHE
