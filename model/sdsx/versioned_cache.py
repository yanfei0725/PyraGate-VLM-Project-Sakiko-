"""版本化状态缓存（Versioned State Cache）。

方案 27s §二.6：状态没明显变化时，不重复投影/重复 cross-attention。
缓存键 = (方向, 包类型)；命中条件同时检查：
  * 相对状态变化 ``state_delta < state_thresh``；
  * 噪声级落在登记的有效区间 ``[sigma_lo, sigma_hi]``；
  * 年龄 ``age <= max_age``（默认最多跨 2 层，禁止无限复用）。

缓存内容 detach：复用是"控制平面的近似"，不应把旧计算图带回新层。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .packets import TypedPacket


@dataclass
class CacheEntry:
    packet: TypedPacket
    state_delta: float
    sigma: float
    age: int = 0


class VersionedStateCache:
    def __init__(self, max_age: int = 2, state_thresh: float = 0.05,
                 sigma_lo: float = 0.0, sigma_hi: float = 1.0,
                 max_entries: int = 128):
        self.max_age = int(max_age)
        self.state_thresh = float(state_thresh)
        self.sigma_lo = float(sigma_lo)
        self.sigma_hi = float(sigma_hi)
        self.max_entries = int(max_entries)
        self._entries: Dict[Tuple[str, str], CacheEntry] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _key(self, source: str, ptype: str) -> Tuple[str, str]:
        return (str(source), str(ptype))

    def get(self, source: str, ptype: str, state_delta: float,
            sigma: float) -> Optional[TypedPacket]:
        key = self._key(source, ptype)
        e = self._entries.get(key)
        if e is None:
            self.misses += 1
            return None
        if float(state_delta) > self.state_thresh:
            self.misses += 1
            return None
        if not (self.sigma_lo <= float(sigma) <= self.sigma_hi):
            self.misses += 1
            return None
        if e.age > self.max_age:
            self.misses += 1
            return None
        e.age += 1
        self.hits += 1
        return e.packet

    def put(self, source: str, packet: TypedPacket, state_delta: float,
            sigma: float) -> None:
        if len(self._entries) >= self.max_entries:
            # 简单淘汰：清最老的一条，避免无界增长。
            oldest = max(self._entries.items(), key=lambda kv: kv[1].age)[0]
            self._entries.pop(oldest, None)
            self.evictions += 1
        self._entries[self._key(source, packet.ptype.value)] = CacheEntry(
            packet=packet.detach(), state_delta=float(state_delta),
            sigma=float(sigma), age=0)

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total else 0.0,
            "evictions": self.evictions,
        }
