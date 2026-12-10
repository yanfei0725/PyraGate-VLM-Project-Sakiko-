"""UEIRSchema：类型检查 + 实体/关系白名单 + 属性类型注册表。

校验规则逐条复用生产源码已有语义：
  * EntityRecord.validate (scene_ir.py:74-83)：entity_id 非空、confidence∈[0,1]、provenance 白名单；
  * EventRecord.validate (scene_ir.py:96-104)：event_id/actor 非空、time 区间有序；
  * GraphNode.validate (ast_compiler_adapter.py:57-70)：归一化 bbox / time_range 合法性；
  * SceneGraph.validate (ast_compiler_adapter.py:91-103)：关系边悬空检查。
AttributeValue 类型不符返回 error，不做静默转换（契约 §2）。
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional

from .types import (
    CAUSAL_CONDITIONS,
    ENTITY_TYPES,
    MODALITY_KINDS,
    PROVENANCES,
    RELATION_KINDS,
    RELATION_PREDICATES,
    STATE_TYPES,
    AttributeType,
    AttributeValue,
    UEIR,
    UEIRAttribute,
    UEIRCausality,
    UEIREntity,
    UEIRGeometry,
    UEIRIssue,
    UEIRModality,
    UEIRRelation,
    UEIRState,
    UEIRTemporal,
    UEIREvent,
)

__all__ = ["UEIRSchema", "DEFAULT_ATTRIBUTE_TYPES"]


# 默认注册表只含生产代码中已出现的属性键（world_state.EntityState.features:
# held/graspable/visible + 常用几何属性），未知键必须显式 register_attribute。
DEFAULT_ATTRIBUTE_TYPES: Mapping[str, AttributeType] = {
    "held": AttributeType.BOOL,
    "graspable": AttributeType.FLOAT,
    "visible": AttributeType.FLOAT,
    "color": AttributeType.STR,
    "label": AttributeType.STR,
    "position": AttributeType.FLOAT_TUPLE,
    "size": AttributeType.FLOAT_TUPLE,
}


class UEIRSchema:
    """UEIR 编译前校验器。构造参数均为可选覆盖，默认即契约白名单。"""

    entity_types: FrozenSet[str] = ENTITY_TYPES
    relation_kinds: FrozenSet[str] = RELATION_KINDS
    relation_predicates: Mapping[str, str] = RELATION_PREDICATES
    state_types: FrozenSet[str] = STATE_TYPES
    provenances: FrozenSet[str] = PROVENANCES
    causal_conditions: FrozenSet[str] = CAUSAL_CONDITIONS
    modality_kinds: FrozenSet[str] = MODALITY_KINDS
    time_unit: str = "normalized_0_1"

    def __init__(
        self,
        entity_types: Optional[Iterable[str]] = None,
        relation_kinds: Optional[Iterable[str]] = None,
        attribute_types: Optional[Mapping[str, Any]] = None,
        relation_predicates: Optional[Mapping[str, str]] = None,
        provenances: Optional[Iterable[str]] = None,
        time_unit: Optional[str] = None,
    ) -> None:
        if entity_types is not None:
            self.entity_types = frozenset(str(x) for x in entity_types)
        if relation_kinds is not None:
            self.relation_kinds = frozenset(str(x) for x in relation_kinds)
        if relation_predicates is not None:
            self.relation_predicates = dict(relation_predicates)
        if provenances is not None:
            self.provenances = frozenset(str(x) for x in provenances)
        if time_unit is not None:
            self.time_unit = str(time_unit)
        # 实例级注册表：不修改类/模块级默认值，避免跨实例串扰。
        self.attribute_types: Dict[str, AttributeType] = {
            k: AttributeType.coerce(v) for k, v in DEFAULT_ATTRIBUTE_TYPES.items()
        }
        if attribute_types:
            for k, v in attribute_types.items():
                self.register_attribute(k, v)

    # ---------------- 注册表 ----------------
    def register_attribute(self, key: str, value_type: Any) -> None:
        self.attribute_types[str(key)] = AttributeType.coerce(value_type)

    def relation_category(self, kind: str) -> Optional[str]:
        """把细粒度谓词解析为大类；已是大类则原样返回。"""
        k = str(kind)
        if k in self.relation_kinds:
            return k
        return self.relation_predicates.get(k)

    # ---------------- 单项检查（字符串接口沿用契约签名） ----------------
    def check_entity(self, e: UEIREntity) -> List[str]:
        errs: List[str] = []
        if not e.entity_id:
            errs.append("EntityRecord 缺 entity_id")
        if e.entity_type not in self.entity_types:
            errs.append(f"{e.entity_id}: 未知 entity_type={e.entity_type!r}")
        if not (0.0 <= float(e.confidence) <= 1.0):
            errs.append(f"{e.entity_id}: confidence={e.confidence} 越界")
        if e.provenance not in self.provenances:
            errs.append(f"{e.entity_id}: 未知 provenance={e.provenance!r}")
        if int(e.state_version) < 0:
            errs.append(f"{e.entity_id}: state_version={e.state_version} <0")
        if not isinstance(e.identity, str):
            errs.append(f"{e.entity_id}: identity 非 str")
        if not isinstance(e.attributes, dict):
            errs.append(f"{e.entity_id}: attributes 非 dict")
            return errs
        for key, value in e.attributes.items():
            errs.extend(self._check_attribute(key, value, e.entity_id))
        return errs

    def _check_attribute(self, key: str, value: AttributeValue, eid: str) -> List[str]:
        if key not in self.attribute_types:
            return [f"{eid}: 属性键 {key!r} 未在 schema 注册"]
        expected = self.attribute_types[key]
        raw = value.value if isinstance(value, UEIRAttribute) else value
        if not expected.check(raw):
            return [f"{eid}: 属性 {key!r} 类型不符，期望 {expected.value}，得到 {type(raw).__name__}"]
        return []

    def check_relation(self, r: UEIRRelation) -> List[str]:
        errs: List[str] = []
        if not r.relation_id:
            errs.append("Relation 缺 relation_id")
        if self.relation_category(r.kind) is None:
            errs.append(f"{r.relation_id}: 未知 relation kind={r.kind!r}")
        if not r.source:
            errs.append(f"{r.relation_id}: 缺 source")
        if not r.target:
            errs.append(f"{r.relation_id}: 缺 target")
        if not (0.0 <= float(r.confidence) <= 1.0):
            errs.append(f"{r.relation_id}: confidence 越界")
        errs.extend(_check_range(r.time_range, f"{r.relation_id}: time_range"))
        if r.provenance not in self.provenances:
            errs.append(f"{r.relation_id}: 未知 provenance={r.provenance!r}")
        return errs

    def check_geometry(self, g: UEIRGeometry) -> List[str]:
        errs: List[str] = []
        if len(g.bbox) != 4:
            errs.append(f"bbox 必须四分量: {g.bbox!r}")
            return errs
        x1, y1, x2, y2 = g.bbox
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            errs.append(f"非法 region {g.bbox}")
        if int(g.pyramid_level) not in (0, 1, 2):
            errs.append(f"pyramid_level={g.pyramid_level} 不在 0/1/2")
        if not isinstance(g.geometry_known, bool):
            errs.append("geometry_known 非 bool")
        return errs

    def check_state(self, s: UEIRState) -> List[str]:
        errs: List[str] = []
        if not s.state_id:
            errs.append("State 缺 state_id")
        if s.state_type not in self.state_types:
            errs.append(f"{s.state_id}: 非法 state_type={s.state_type!r}")
        if not s.entity_id:
            errs.append(f"{s.state_id}: 缺 entity_id")
        if int(s.revision) < 0:
            errs.append(f"{s.state_id}: revision<0")
        return errs

    def check_event(self, e: UEIREvent) -> List[str]:
        errs: List[str] = []
        if not e.event_id:
            errs.append("EventRecord 缺 event_id")
        if not e.actor:
            errs.append(f"{e.event_id}: 缺 actor")
        errs.extend(_check_range(e.time_range, f"{e.event_id}: time"))
        if not (0.0 <= float(e.confidence) <= 1.0):
            errs.append(f"{e.event_id}: confidence 越界")
        return errs

    def check_causality(self, c: UEIRCausality) -> List[str]:
        errs: List[str] = []
        if not c.cause or not c.effect:
            errs.append("Causality 缺 cause/effect")
        if c.condition not in self.causal_conditions:
            errs.append(f"非法 causal condition={c.condition!r}")
        errs.extend(_check_range(c.time_range, "causality time_range"))
        return errs

    def check_temporal(self, t: UEIRTemporal) -> List[str]:
        errs: List[str] = []
        if float(t.fps) <= 0.0:
            errs.append(f"fps={t.fps} 必须 >0")
        if float(t.duration) <= 0.0:
            errs.append(f"duration={t.duration} 必须 >0")
        errs.extend(_check_range((t.t0, t.t1), "temporal [t0,t1]"))
        return errs

    def check_modality(self, m: UEIRModality) -> List[str]:
        errs: List[str] = []
        if m.kind not in self.modality_kinds:
            errs.append(f"未知 modality kind={m.kind!r}")
        if not m.ref:
            errs.append(f"modality {m.kind}: 缺 ref")
        if not m.entity_id:
            errs.append(f"modality {m.kind}: 缺 entity_id")
        if m.temporal_ref is None:
            errs.append(f"modality {m.kind}: 缺 temporal_ref")
        return errs

    # ---------------- 顶层校验 ----------------
    def validate(self, ir: UEIR) -> List[UEIRIssue]:
        """编译前拒绝非法实体/关系组合；返回 UEIRIssue 列表（空=合法）。"""
        issues: List[UEIRIssue] = []

        def add(code: str, path: str, errs: Iterable[str]) -> None:
            for err in errs:
                issues.append(UEIRIssue(code=code, message=err, severity="error", path=path))

        add("entity", "entities", (e for eid, ent in ir.entities.items()
                                   for e in ([f"entity key={eid} 与 entity_id={ent.entity_id} 不一致"]
                                             if eid != ent.entity_id else [])
                                   + self.check_entity(ent)))
        add("geometry", "geometries", (e for eid, g in ir.geometries.items()
                                       for e in self.check_geometry(g)))
        add("relation", "relations", (e for rid, r in ir.relations.items()
                                      for e in ([f"relation key={rid} 与 relation_id={r.relation_id} 不一致"]
                                                if rid != r.relation_id else [])
                                      + self.check_relation(r)))
        add("state", "states", (e for sid, s in ir.states.items()
                                for e in self.check_state(s)))
        add("event", "events", (e for evid, ev in ir.events.items()
                                for e in ([f"event key={evid} 与 event_id={ev.event_id} 不一致"]
                                          if evid != ev.event_id else [])
                                + self.check_event(ev)))
        add("causality", "causalities", (e for c in ir.causalities for e in self.check_causality(c)))
        add("temporal", "temporal", self.check_temporal(ir.temporal))
        add("modality", "modalities", (e for m in ir.modalities for e in self.check_modality(m)))

        # SceneGraph.validate:94-103 悬空边语义
        for rid, r in ir.relations.items():
            if r.source not in ir.entities:
                issues.append(UEIRIssue("relation", path=f"relations[{rid}]",
                                        message=f"关系悬空 source={r.source}"))
            if r.target not in ir.entities:
                issues.append(UEIRIssue("relation", path=f"relations[{rid}]",
                                        message=f"关系悬空 target={r.target}"))
        for evid, ev in ir.events.items():
            if ev.actor not in ir.entities:
                issues.append(UEIRIssue("event", path=f"events[{evid}]",
                                        message=f"event actor={ev.actor} 不在 entities"))
            if ev.target is not None and ev.target not in ir.entities:
                issues.append(UEIRIssue("event", path=f"events[{evid}]",
                                        message=f"event target={ev.target} 不在 entities"))
        for sid, s in ir.states.items():
            if s.entity_id not in ir.entities:
                issues.append(UEIRIssue("state", path=f"states[{sid}]",
                                        message=f"state entity_id={s.entity_id} 不在 entities"))
        for c in ir.causalities:
            if c.cause not in ir.events:
                issues.append(UEIRIssue("causality", path="causalities",
                                        message=f"causal cause={c.cause} 不在 events"))
            if c.effect not in ir.events:
                issues.append(UEIRIssue("causality", path="causalities",
                                        message=f"causal effect={c.effect} 不在 events"))
        for m in ir.modalities:
            if m.entity_id not in ir.entities:
                issues.append(UEIRIssue("modality", path="modalities",
                                        message=f"modality entity_id={m.entity_id} 不在 entities"))
        return issues


def _check_range(value: Any, label: str) -> List[str]:
    try:
        lo, hi = float(value[0]), float(value[1])
    except (TypeError, IndexError, ValueError):
        return [f"{label} 非法: {value!r}"]
    if not (0.0 <= lo <= hi <= 1.0):
        return [f"{label} 非法区间 {value!r}（需 0<=lo<=hi<=1）"]
    return []
