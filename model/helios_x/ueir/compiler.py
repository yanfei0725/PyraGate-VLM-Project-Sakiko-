"""UEIRCompiler：UEIR -> CompiledPlan（复用 CompiledScene 张量契约）。

张量契约（与 ast_compiler_adapter.CompiledScene:116-133 一致）：
  slot_region[N,4] / slot_pyramid[N] / slot_conf[N] / slot_feat[N,C] / edges[E,3]
新增 state_deltas + ueir_version，保证现有下游条件接口零改动。
零参数、无随机权重；diff/recompile 只重编变化子树。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from .schema import UEIRSchema
from .types import (
    Change,
    StateDelta,
    UEIR,
    UEIRGeometry,
    UEIRRelation,
)

__all__ = ["CompiledPlan", "UEIRCompiler"]

# 与生产 ast_compiler_adapter 的 role/tier 编码保持同一口径
_ROLE_CODES: Mapping[str, int] = {
    "scene": 0, "object": 1, "relation": 2, "action": 3,
    "event": 4, "region": 5, "background": 6,
}
_ENTITY_ROLE: Mapping[str, int] = {
    "object": 1, "person": 1, "environment": 0, "sound_source": 5,
}
_ENTITY_TIER: Mapping[str, int] = {
    "object": 0, "person": 1, "environment": 0, "sound_source": 1,
}
_ENTITY_PYRAMID: Mapping[str, int] = {
    "object": 1, "person": 1, "environment": 0, "sound_source": 2,
}
_KIND_CODES: Mapping[str, int] = {
    "spatial": 0, "ownership": 1, "interaction": 2,
    "temporal": 3, "causal": 4, "identity": 5,
}
FEAT_DIM = 10  # role one-hot(0..6) + tier one-hot(7,8) + time lo/hi(8,9) 紧凑复用生产布局


@dataclass
class CompiledPlan:
    """编译产物：张量字段与 CompiledScene 同名同语义。"""

    slot_region: torch.Tensor                       # [N,4]
    slot_pyramid: torch.Tensor                      # [N]
    slot_conf: torch.Tensor                         # [N]
    slot_feat: torch.Tensor                         # [N,C]
    edges: torch.Tensor                             # [E,3] (src_idx, dst_idx, relation_code)
    node_ids: List[str] = field(default_factory=list)
    id_to_index: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    state_deltas: List[StateDelta] = field(default_factory=list)
    ueir_version: int = 0
    recompiled_entity_ids: FrozenSet[str] = frozenset()

    def to_device(self, device: Any, dtype: Optional[torch.dtype] = None) -> "CompiledPlan":
        for k in ("slot_region", "slot_pyramid", "slot_conf", "slot_feat", "edges"):
            t = getattr(self, k)
            setattr(self, k, t.to(device=device, dtype=(dtype or t.dtype)))
        return self


class UEIRCompiler:
    """确定性 UEIR 编译器。max_slots/max_edges 只影响张量上限，无学习参数。"""

    def __init__(self, max_slots: int = 16, max_edges: int = 64,
                 schema: Optional[UEIRSchema] = None) -> None:
        self.max_slots = int(max_slots)
        self.max_edges = int(max_edges)
        self.schema = schema or UEIRSchema()
        self.last_recompiled_ids: FrozenSet[str] = frozenset()

    # ---------------- 主入口 ----------------
    def compile(self, ueir: UEIR, world: Any = None) -> CompiledPlan:
        warnings = [str(issue) for issue in self.schema.validate(ueir)]
        ids = list(ueir.entities)[: self.max_slots]
        rows = {eid: self._encode_entity(eid, ueir) for eid in ids}
        self.last_recompiled_ids = frozenset(ids)
        return self._build_plan(ueir, world, warnings, rows, self.last_recompiled_ids)

    def recompile(
        self,
        old: UEIR,
        new: UEIR,
        world: Any = None,
        previous: Optional[CompiledPlan] = None,
    ) -> CompiledPlan:
        """增量编译：未变化的 entity slot 直接复用 previous 的张量行。"""
        if previous is None:
            return self.compile(new, world)
        changes = self.diff(old, new)
        changed: set = {c.object_id for c in changes if c.domain == "entity"}
        # 依赖传播：几何/事件/关系变化影响对应实体的 slot 编码（USM deps 语义）
        changed |= {c.object_id for c in changes if c.domain == "geometry"}
        for c in changes:
            if c.domain == "event":
                ev = new.events.get(c.object_id) or old.events.get(c.object_id)
                if ev is not None and ev.actor:
                    changed.add(ev.actor)
            elif c.domain == "relation":
                r = new.relations.get(c.object_id) or old.relations.get(c.object_id)
                if r is not None:
                    changed.add(r.source)
                    changed.add(r.target)

        prev_pos = {eid: i for i, eid in enumerate(previous.node_ids)}
        rows: Dict[str, Tuple[Sequence[float], int, float, Sequence[float]]] = {}
        for eid in list(new.entities)[: self.max_slots]:
            i = prev_pos.get(eid)
            if eid not in changed and i is not None and i < previous.slot_region.shape[0]:
                rows[eid] = (
                    previous.slot_region[i].tolist(),
                    int(previous.slot_pyramid[i].item()),
                    float(previous.slot_conf[i].item()),
                    previous.slot_feat[i].tolist(),
                )
            else:
                rows[eid] = self._encode_entity(eid, new)
        self.last_recompiled_ids = frozenset(changed)
        warnings = [str(issue) for issue in self.schema.validate(new)]
        return self._build_plan(new, world, warnings, rows, self.last_recompiled_ids)

    # 常用别名，便于下游按语义调用
    compile_incremental = recompile
    compile_delta = recompile

    # ---------------- 编码 ----------------
    def _encode_entity(
        self, eid: str, ueir: UEIR
    ) -> Tuple[Sequence[float], int, float, Sequence[float]]:
        ent = ueir.entities[eid]
        geom: Optional[UEIRGeometry] = ueir.geometries.get(eid)
        region = tuple(geom.bbox) if geom is not None else (0.0, 0.0, 1.0, 1.0)
        pyramid = (int(geom.pyramid_level) if geom is not None
                   else _ENTITY_PYRAMID.get(ent.entity_type, 1))
        conf = float(ent.confidence)

        feat = [0.0] * FEAT_DIM
        role = _ENTITY_ROLE.get(ent.entity_type, 1)
        tier = _ENTITY_TIER.get(ent.entity_type, 0)
        feat[role] = 1.0
        feat[7 + tier] = 1.0
        # 时间片优先取该实体参与的第一个事件，否则用全局时间基准
        t_lo, t_hi = ueir.temporal.t0, ueir.temporal.t1
        for ev in ueir.events.values():
            if ev.actor == eid or ev.target == eid:
                t_lo, t_hi = ev.time_range
                break
        feat[8], feat[9] = float(t_lo), float(t_hi)
        return region, pyramid, conf, feat

    def _build_plan(
        self,
        ueir: UEIR,
        world: Any,
        warnings: List[str],
        rows: Mapping[str, Tuple[Sequence[float], int, float, Sequence[float]]],
        recompiled: FrozenSet[str],
    ) -> CompiledPlan:
        ids = list(ueir.entities)[: self.max_slots]
        region = torch.zeros(self.max_slots, 4, dtype=torch.float32)
        pyramid = torch.zeros(self.max_slots, dtype=torch.long)
        conf = torch.zeros(self.max_slots, dtype=torch.float32)
        feat = torch.zeros(self.max_slots, FEAT_DIM, dtype=torch.float32)
        for i, eid in enumerate(ids):
            r, p, c, f = rows[eid]
            region[i] = torch.tensor(r, dtype=torch.float32)
            pyramid[i] = int(p)
            conf[i] = float(c)
            feat[i] = torch.tensor(f, dtype=torch.float32)

        idx = {eid: i for i, eid in enumerate(ids)}
        elist: List[List[int]] = []
        for r in list(ueir.relations.values())[: self.max_edges]:
            si, di = idx.get(r.source), idx.get(r.target)
            if si is None or di is None:
                warnings.append(f"编译跳过悬空边 {r.relation_id}")
                continue
            cat = self.schema.relation_category(r.kind)
            elist.append([si, di, _KIND_CODES.get(cat or "", 5)])
        for c in ueir.causalities[: max(0, self.max_edges - len(elist))]:
            si, di = idx.get(c.cause), idx.get(c.effect)
            if si is None or di is None:
                continue
            elist.append([si, di, _KIND_CODES["causal"]])
        edges = (torch.tensor(elist, dtype=torch.long) if elist
                 else torch.zeros(0, 3, dtype=torch.long))

        return CompiledPlan(
            slot_region=region, slot_pyramid=pyramid, slot_conf=conf,
            slot_feat=feat, edges=edges,
            node_ids=list(ids), id_to_index=dict(idx),
            warnings=warnings,
            state_deltas=self._state_deltas(ueir, world),
            ueir_version=int(ueir.version),
            recompiled_entity_ids=frozenset(recompiled),
        )

    @staticmethod
    def _state_deltas(ueir: UEIR, world: Any) -> List[StateDelta]:
        """只输出世界状态中缺失/落后的 state 引用，编译本身不写 world。"""
        deltas: List[StateDelta] = []
        for s in ueir.states.values():
            cur_rev = -1
            if world is not None:
                snap = getattr(world, s.state_type, None)
                entities = getattr(snap, "entities", None) if snap is not None else None
                cur = entities.get(s.entity_id) if isinstance(entities, dict) else None
                if cur is not None:
                    cur_rev = int(getattr(cur, "revision", -1))
            if cur_rev < int(s.revision):
                deltas.append(StateDelta(snapshot=s.state_type, eid=s.entity_id,
                                         field="revision", value=int(s.revision)))
        return deltas

    # ---------------- 增量 diff ----------------
    def diff(self, old: UEIR, new: UEIR) -> List[Change]:
        """返回 added/removed/modified 列表；只用于定位变化子树。"""
        changes: List[Change] = []
        for domain, attr in (("entity", "entities"), ("relation", "relations"),
                             ("state", "states"), ("event", "events"),
                             ("geometry", "geometries")):
            om: Dict[str, Any] = getattr(old, attr)
            nm: Dict[str, Any] = getattr(new, attr)
            for key in sorted(set(om) | set(nm)):
                if key not in om:
                    changes.append(Change(domain, key, "added"))
                elif key not in nm:
                    changes.append(Change(domain, key, "removed"))
                elif _sig(om[key]) != _sig(nm[key]):
                    changes.append(Change(domain, key, "modified"))
        for domain, attr in (("causality", "causalities"), ("modality", "modalities")):
            osig = {_sig(x) for x in getattr(old, attr)}
            nsig = {_sig(x) for x in getattr(new, attr)}
            for sig in sorted(osig - nsig):
                changes.append(Change(domain, sig, "removed"))
            for sig in sorted(nsig - osig):
                changes.append(Change(domain, sig, "added"))
        if _sig(old.temporal) != _sig(new.temporal):
            changes.append(Change("temporal", "temporal", "modified"))
        if int(old.version) != int(new.version):
            changes.append(Change("ueir", "version", "modified"))
        return changes


def _sig(obj: Any) -> str:
    """稳定签名：同一对象内容得到同一字符串，用于增量比较。"""
    try:
        return repr(sorted(asdict(obj).items(), key=lambda kv: kv[0]))
    except Exception:
        return repr(obj)
