"""UEIRVerifier：空间 / 时间 / 因果 / 多模态四项一致性检查。

纯 stdlib，返回问题字符串列表（空=通过）。不做任何写入，不改世界状态。
空间规则沿用 GraphNode.validate:65-67 的归一化 bbox 约束。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from .types import CAUSAL_CONDITIONS, MODALITY_KINDS, UEIR, UEIRTemporal

__all__ = ["UEIRVerifier"]


def _tref_sig(ref: Optional[Any]) -> str:
    if isinstance(ref, UEIRTemporal):
        return f"temporal:{ref.sync_group}:{ref.fps}:{ref.duration}:{ref.t0}:{ref.t1}"
    return f"ref:{ref!r}"


def _ordered(value: Any) -> bool:
    try:
        lo, hi = float(value[0]), float(value[1])
    except (TypeError, IndexError, ValueError):
        return False
    return 0.0 <= lo <= hi <= 1.0


class UEIRVerifier:
    """无状态验证器；四个 check_* 可独立调用。"""

    def check_spatial(self, ueir: UEIR) -> List[str]:
        """bbox 合法性 + 显著碰撞报告。"""
        errs: List[str] = []
        boxes: List[Tuple[str, Tuple[float, float, float, float]]] = []
        for eid, geom in ueir.geometries.items():
            if len(geom.bbox) != 4:
                errs.append(f"{eid}: bbox 必须四分量 {geom.bbox!r}")
                continue
            x1, y1, x2, y2 = geom.bbox
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                errs.append(f"{eid}: 非法 region {geom.bbox}")
                continue
            boxes.append((eid, geom.bbox))
        for i, (a_id, a) in enumerate(boxes):
            ax1, ay1, ax2, ay2 = a
            a_area = (ax2 - ax1) * (ay2 - ay1)
            for b_id, b in boxes[i + 1:]:
                bx1, by1, bx2, by2 = b
                ow = min(ax2, bx2) - max(ax1, bx1)
                oh = min(ay2, by2) - max(ay1, by1)
                if ow > 0.0 and oh > 0.0:
                    overlap = ow * oh
                    smaller = min(a_area, (bx2 - bx1) * (by2 - by1))
                    if smaller > 0.0 and overlap / smaller > 0.25:
                        errs.append(f"collision: {a_id} 与 {b_id} bbox 重叠 {overlap / smaller:.2f}")
        return errs

    def check_temporal(self, ueir: UEIR) -> List[str]:
        """区间有序 + 落在全局窗口 + 同步组一致。"""
        errs: List[str] = []
        t = ueir.temporal
        if float(t.fps) <= 0.0 or float(t.duration) <= 0.0:
            errs.append(f"temporal: fps={t.fps} duration={t.duration} 必须 >0")
        if not _ordered((t.t0, t.t1)):
            errs.append(f"temporal: [t0,t1] 无序或越界 {(t.t0, t.t1)}")
        for evid, ev in ueir.events.items():
            if not _ordered(ev.time_range):
                errs.append(f"{evid}: time 区间反序/越界 {ev.time_range}")
            elif float(ev.time_range[0]) < float(t.t0) or float(ev.time_range[1]) > float(t.t1):
                errs.append(f"{evid}: time {ev.time_range} 超出全局窗口 {(t.t0, t.t1)}")
        for i, c in enumerate(ueir.causalities):
            if not _ordered(c.time_range):
                errs.append(f"causality[{i}]: time 区间反序/越界 {c.time_range}")
        # 同一 temporal_ref 的模态必须声称同一同步组
        group_by_ref: Dict[str, Set[str]] = defaultdict(set)
        for m in ueir.modalities:
            ref = m.temporal_ref
            group = ref.sync_group if isinstance(ref, UEIRTemporal) else str(ref)
            group_by_ref[_tref_sig(ref)].add(group)
        for ref_sig, groups in group_by_ref.items():
            if len(groups) > 1:
                errs.append(f"temporal: {ref_sig} 同步组不一致 {sorted(groups)}")
        return errs

    def check_causal(self, ueir: UEIR) -> List[str]:
        """因果边无环 + 条件完备（cause/effect 存在于 events，condition 合法）。"""
        errs: List[str] = []
        event_ids = set(ueir.events)
        adj: Dict[str, List[str]] = defaultdict(list)
        for i, c in enumerate(ueir.causalities):
            if c.condition not in CAUSAL_CONDITIONS:
                errs.append(f"causality[{i}]: 非法 condition={c.condition!r}")
            if c.cause not in event_ids:
                errs.append(f"causality[{i}]: cause={c.cause!r} 不在 events")
            if c.effect not in event_ids:
                errs.append(f"causality[{i}]: effect={c.effect!r} 不在 events")
            if not c.cause or not c.effect:
                errs.append(f"causality[{i}]: cause/effect 不能为空")
            else:
                adj[c.cause].append(c.effect)

        # DFS 三色标记；遇到灰色回边即环
        color: Dict[str, int] = {}
        stack: List[Tuple[str, int]] = []

        def visit(node: str) -> None:
            color[node] = 1
            stack.append((node, 0))
            while stack:
                cur, pos = stack[-1]
                neigh = adj.get(cur, [])
                if pos >= len(neigh):
                    color[cur] = 2
                    stack.pop()
                    continue
                stack[-1] = (cur, pos + 1)
                nxt = neigh[pos]
                if color.get(nxt, 0) == 1:
                    errs.append(f"causal cycle: {' -> '.join(n for n, _ in stack)} -> {nxt}")
                elif color.get(nxt, 0) == 0:
                    color[nxt] = 1
                    stack.append((nxt, 0))

        for node in sorted(set(adj) | {v for vs in adj.values() for v in vs}):
            if color.get(node, 0) == 0:
                visit(node)
        return errs

    def check_modality(self, ueir: UEIR) -> List[str]:
        """多模态共享 entity_id 一致：同实体的 temporal_ref 必须相同，且 kind 不重复。"""
        errs: List[str] = []
        by_entity: Dict[str, List[Any]] = defaultdict(list)
        for m in ueir.modalities:
            if m.kind not in MODALITY_KINDS:
                errs.append(f"modality: 非法 kind={m.kind!r}")
            if not m.ref:
                errs.append(f"modality {m.kind}: ref 为空")
            if m.entity_id not in ueir.entities:
                errs.append(f"modality {m.kind}: entity_id={m.entity_id!r} 不在 entities")
            if m.temporal_ref is None:
                errs.append(f"modality {m.kind}: 缺 temporal_ref")
            by_entity[m.entity_id].append(m)
        for eid, mods in by_entity.items():
            sigs = {_tref_sig(m.temporal_ref) for m in mods}
            if len(sigs) > 1:
                errs.append(f"modality: entity_id={eid!r} 的 temporal_ref 不一致 {sorted(sigs)}")
            kinds = [m.kind for m in mods]
            if len(kinds) != len(set(kinds)):
                errs.append(f"modality: entity_id={eid!r} 存在重复 kind {kinds}")
        return errs

    def check_all(self, ueir: UEIR) -> List[str]:
        return (self.check_spatial(ueir) + self.check_temporal(ueir)
                + self.check_causal(ueir) + self.check_modality(ueir))
