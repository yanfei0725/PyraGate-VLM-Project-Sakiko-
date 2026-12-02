"""Causal Cache Invalidation Graph + 缓存误差预算（docx §6.1-6.5）。

纯 Python 标准库，不 import torch。
复用事实：项目里 TileCache 是死代码且无 sigma-aware；TierCache 是唯一
sigma-aware 失效实现（未初始化/强制刷新/version/σ越界/特征漂移）。
本模块把两者合并并加上"因果依赖失效传播"。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from causal_graph import CausalSceneGraph


@dataclass
class CacheBudget:
    """docx §6.5：E_cache = E_feature + λ_c*E_causal + λ_t*E_temporal"""
    lambda_c: float = 0.5
    lambda_t: float = 0.3
    error_threshold: float = 0.25
    max_reuse_steps: int = 4
    max_time_span: float = 0.5
    max_entries: int = 512


@dataclass
class CacheEntry:
    key: str
    value_ref: Any = None
    version: int = 0
    sigma_range: Tuple[float, float] = (0.0, 1.0)
    depends_on: List[str] = field(default_factory=list)  # 依赖的 CausalNode id
    created_step: int = 0
    last_used_step: int = 0
    confidence: float = 1.0
    force_verify: bool = False

    def in_sigma_range(self, sigma: float) -> bool:
        lo, hi = self.sigma_range
        return lo <= sigma <= hi


# docx §6.4 四种失效等级
INVALIDATE_FULL = "full"                # 完全失效：删除缓存
INVALIDATE_LOCAL = "local"              # 局部失效：仅标记相关 tile
INVALIDATE_CONFIDENCE = "confidence_only"  # 仅降低置信度
INVALIDATE_VERIFY = "force_verify"      # 保留缓存但强制验证


@dataclass
class InvalidationRecord:
    cache_key: str
    action: str
    reason: str
    trigger_node: str


@dataclass
class CausalCacheInvalidationGraph:
    """缓存 -> 所依赖的因果节点 反向索引；节点变化时传播失效。"""
    entries: Dict[str, CacheEntry] = field(default_factory=dict)
    node_to_caches: Dict[str, Set[str]] = field(default_factory=dict)
    budget: CacheBudget = field(default_factory=CacheBudget)

    def register(self, key: str, depends_on: Sequence[str],
                 sigma_range: Tuple[float, float] = (0.0, 1.0),
                 version: int = 0, step: int = 0) -> None:
        """注册一个缓存条目及其因果依赖。"""
        if len(self.entries) >= self.budget.max_entries:
            self.clear()
        self.entries[key] = CacheEntry(
            key=key, version=version, sigma_range=sigma_range,
            depends_on=list(depends_on), created_step=step, last_used_step=step,
        )
        for nid in depends_on:
            self.node_to_caches.setdefault(nid, set()).add(key)

    def get(self, key: str, sigma: float, version: int, step: int,
            e_feature: float = 0.0, e_causal: float = 0.0,
            e_temporal: float = 0.0) -> Optional[CacheEntry]:
        """读取缓存；任一失效条件命中则返回 None（强制重算）。"""
        e = self.entries.get(key)
        if e is None:
            return None
        if version != e.version:
            self._invalidate(key, INVALIDATE_FULL, "version 变化")
            return None
        if not e.in_sigma_range(sigma):
            return None  # σ 区间不兼容，不删除（别的区间可能还有效）
        if e.force_verify:
            e.force_verify = False
            return None
        if step - e.last_used_step > self.budget.max_reuse_steps:
            self._invalidate(key, INVALIDATE_FULL, "超过最大连续复用步数")
            return None
        err = (e_feature + self.budget.lambda_c * e_causal
               + self.budget.lambda_t * e_temporal)
        if err > self.budget.error_threshold:
            self._invalidate(key, INVALIDATE_FULL, f"缓存误差 {err:.3f} 超预算")
            return None
        e.last_used_step = step
        return e

    def put(self, key: str, value: Any, step: int) -> None:
        e = self.entries.get(key)
        if e is not None:
            e.value_ref = value
            e.last_used_step = step
            e.confidence = 1.0
            e.force_verify = False

    def on_node_change(self, node_id: str, csg: CausalSceneGraph,
                       step: int) -> List[InvalidationRecord]:
        """docx §6.4：节点变化 -> 沿因果后继传播缓存失效。

        失效等级判定：
        - 直接依赖该节点        -> full
        - 依赖物理因果后继      -> local
        - 依赖 PRECEDES/语义后继 -> confidence_only
        - 存在 CONTRADICTS      -> force_verify
        """
        phys = {x[0] for x in csg.downstream(node_id, direct_only=True)}
        sem = {x[0] for x in csg.downstream(node_id, direct_only=False)} - phys
        contrad = set(csg.downstream(node_id, direct_only=False)
                      )  # 保守起见全部纳入校验候选
        affected_nodes = {node_id} | phys | sem
        records: List[InvalidationRecord] = []

        for nid in sorted(affected_nodes):
            for key in sorted(self.node_to_caches.get(nid, set())):
                e = self.entries.get(key)
                if e is None:
                    continue
                if nid == node_id:
                    action, reason = INVALIDATE_FULL, "上游状态直接变化"
                elif nid in phys:
                    action, reason = INVALIDATE_LOCAL, "物理因果后继受影响"
                else:
                    action, reason = INVALIDATE_CONFIDENCE, "语义/时序后继受影响"
                self._invalidate(key, action, reason)
                records.append(InvalidationRecord(key, action, reason, node_id))

        # 矛盾约束节点：即使缓存保留也必须强制验证
        for src, dst in csg.contradictions():
            if src == node_id or dst == node_id:
                for nid in (src, dst):
                    for key in sorted(self.node_to_caches.get(nid, set())):
                        if key in self.entries and key not in {r.cache_key for r in records}:
                            self.entries[key].force_verify = True
                            records.append(InvalidationRecord(
                                key, INVALIDATE_VERIFY, "存在 CONTRADICTS 约束", node_id))
        return records

    def _invalidate(self, key: str, action: str, reason: str) -> None:
        e = self.entries.get(key)
        if e is None:
            return
        if action == INVALIDATE_FULL:
            self.entries.pop(key, None)
            for nid in e.depends_on:
                s = self.node_to_caches.get(nid)
                if s:
                    s.discard(key)
        elif action == INVALIDATE_LOCAL:
            e.confidence = min(e.confidence, 0.5)
            e.force_verify = True
        elif action == INVALIDATE_CONFIDENCE:
            e.confidence = min(e.confidence, 0.75)

    def clear(self) -> None:
        """模型权重更新 / Prompt-AST 变化时全部失效（docx §6.5）。"""
        self.entries.clear()
        self.node_to_caches.clear()

    def stats(self) -> Dict[str, Any]:
        return {
            "entries": len(self.entries),
            "tracked_nodes": len(self.node_to_caches),
            "low_confidence": sum(1 for e in self.entries.values()
                                  if e.confidence < 1.0),
            "force_verify": sum(1 for e in self.entries.values()
                                if e.force_verify),
        }


__all__ = [
    "CacheBudget", "CacheEntry", "CausalCacheInvalidationGraph",
    "InvalidationRecord", "INVALIDATE_FULL", "INVALIDATE_LOCAL",
    "INVALIDATE_CONFIDENCE", "INVALIDATE_VERIFY",
]
