"""Phase C：Causal-X3D 统一缓存层（G-Cache / T-Cache / L-Cache / Sigma-aware，docx §6 / §10.1）。

设计纪律
--------
- 独立分支，纯 Python 标准库实现缓存管理机制（不 import torch），不进主干前向。
- 复用 causal_cache.CausalCacheInvalidationGraph 做因果失效传播，缓存 value_ref
  只存"引用"（真实张量由调用方持有），本模块不分配/持有 GPU 张量。
- 四种缓存对应 docx：
    G-Cache（Global）：全局/场景级静态条件缓存，跨步复用，Prompt 变化时全失效。
    T-Cache（Temporal）：跨帧状态缓存，事件转换触发失效。
    L-Cache（Local）：局部 tile 缓存，因果依赖变化时局部失效。
    Sigma-aware：按 σ 区间分桶，端点附近强制不复用（σ>=0.9 每段重算）。
- 默认全 miss（baseline 等价）：只有显式 register 的条目才参与复用。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from causal_cache import (CausalCacheInvalidationGraph, CacheBudget,
                              InvalidationRecord, INVALIDATE_FULL)
    from causal_graph import CausalSceneGraph
    _HAS_CAUSAL = True
except Exception:                                    # pragma: no cover
    _HAS_CAUSAL = False
    CausalCacheInvalidationGraph = Any                # type: ignore
    CausalSceneGraph = Any                            # type: ignore


CACHE_G = "G"       # 全局静态条件
CACHE_T = "T"       # 跨帧时序状态
CACHE_L = "L"       # 局部 tile
CACHE_SIGMA = "S"   # sigma 桶

_SIGMA_BUCKETS = 8


@dataclass
class CacheDecision:
    cache_kind: str
    key: str
    hit: bool
    sigma: float
    reason: str
    version: int = 0


@dataclass
class X3DCacheStats:
    g_entries: int = 0
    t_entries: int = 0
    l_entries: int = 0
    s_entries: int = 0
    hits: int = 0
    misses: int = 0
    endpoint_forced: int = 0
    invalidations: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "G": self.g_entries, "T": self.t_entries,
            "L": self.l_entries, "S": self.s_entries,
            "hits": self.hits, "misses": self.misses,
            "endpoint_forced_recompute": self.endpoint_forced,
            "invalidations": self.invalidations,
        }


class CausalX3DCache:
    """把四类缓存统一到一张因果失效图上。"""

    def __init__(self, budget: Optional[CacheBudget] = None,
                 endpoint_sigma: float = 0.9) -> None:
        self.graph = CausalCacheInvalidationGraph(
            budget=budget or CacheBudget())
        self._kind: Dict[str, str] = {}
        self._hits = 0
        self._misses = 0
        self._endpoint_forced = 0
        self._invalidations = 0
        self.endpoint_sigma = float(endpoint_sigma)

    @staticmethod
    def make_key(kind: str, scope: str, sigma: float = 0.0) -> str:
        """稳定的缓存 key：kind|scope[|sigma_bucket]。"""
        if kind == CACHE_SIGMA:
            b = min(_SIGMA_BUCKETS - 1, max(0, int(sigma * _SIGMA_BUCKETS)))
            return f"{kind}|{scope}|b{b}"
        return f"{kind}|{scope}"

    def _sigma_range(self, kind: str, sigma: float) -> Tuple[float, float]:
        if kind != CACHE_SIGMA:
            return (0.0, 1.0)
        b = min(_SIGMA_BUCKETS - 1, max(0, int(sigma * _SIGMA_BUCKETS)))
        lo, hi = b / _SIGMA_BUCKETS, (b + 1) / _SIGMA_BUCKETS
        # 端点桶强制窄化，避免 σ≈1 复用导致误差累积（GPT 端点审计结论）
        if b == _SIGMA_BUCKETS - 1:
            lo = max(lo, self.endpoint_sigma)
        return (lo, hi)

    def register(self, kind: str, scope: str, depends_on: Sequence[str],
                 sigma: float = 0.0, version: int = 0, step: int = 0) -> str:
        key = self.make_key(kind, scope, sigma)
        self.graph.register(key, depends_on, self._sigma_range(kind, sigma),
                            version=version, step=step)
        self._kind[key] = kind
        return key

    def read(self, kind: str, scope: str, sigma: float, version: int, step: int,
             e_feature: float = 0.0, e_causal: float = 0.0,
             e_temporal: float = 0.0,
             endpoint_force_recompute: bool = True) -> CacheDecision:
        """读取缓存。默认策略保守：端点高 σ 强制重算（baseline 等价）。"""
        key = self.make_key(kind, scope, sigma)
        if (endpoint_force_recompute and sigma >= self.endpoint_sigma
                and kind in (CACHE_L, CACHE_SIGMA)):
            self._endpoint_forced += 1
            self._misses += 1
            return CacheDecision(kind, key, False, sigma,
                                 f"σ={sigma:.2f}≥{self.endpoint_sigma} 端点段强制重算")
        e = self.graph.get(key, sigma, version, step,
                           e_feature=e_feature, e_causal=e_causal,
                           e_temporal=e_temporal)
        if e is None:
            self._misses += 1
            return CacheDecision(kind, key, False, sigma, "未命中/失效", version)
        self._hits += 1
        return CacheDecision(kind, key, True, sigma, "命中", e.version)

    def write(self, kind: str, scope: str, sigma: float, value: Any, step: int) -> str:
        key = self.make_key(kind, scope, sigma)
        self.graph.put(key, value, step)
        return key

    def on_change(self, node_id: str, csg: CausalSceneGraph,
                  step: int, prompt_changed: bool = False
                  ) -> List[InvalidationRecord]:
        """节点变化 -> 因果传播失效；Prompt 变化 -> G/T/L/S 全清。"""
        if prompt_changed:
            self.graph.clear()
            self._kind.clear()
            self._invalidations += 1
            return []
        recs = self.graph.on_node_change(node_id, csg, step)
        self._invalidations += len(recs)
        return recs

    def stats(self) -> X3DCacheStats:
        s = X3DCacheStats()
        for k, kind in self._kind.items():
            if kind == CACHE_G:
                s.g_entries += 1
            elif kind == CACHE_T:
                s.t_entries += 1
            elif kind == CACHE_L:
                s.l_entries += 1
            elif kind == CACHE_SIGMA:
                s.s_entries += 1
        s.hits, s.misses = self._hits, self._misses
        s.endpoint_forced = self._endpoint_forced
        s.invalidations = self._invalidations
        return s


__all__ = [
    "CausalX3DCache", "CacheDecision", "X3DCacheStats",
    "CACHE_G", "CACHE_T", "CACHE_L", "CACHE_SIGMA",
]
