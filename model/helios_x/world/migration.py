"""HX2 · 四套世界状态 → 一套：逐字段迁移映射（契约 §3.2）。

来源（全部为 duck typing 读取，不 import 生产树、不修改生产树）：
  * unified_semantic_map (USM) : entities / states / relations / revisions
  * scene_ir                   : entities(EntityState4) / relations / timebase / coordinate_frame
  * semantic_world_plan        : nodes / edges（只读计划视图）
  * world_state                : 唯一活跃源 —— 已有值优先，不覆盖

冲突优先级：
  * 快照字段：world_state 活跃源 > USM.State > EntityState4
  * 属性键：user_prompt > observed > model_predicted > rule_parser > generated
  * 关系：按 (src, dst, kind) 去重，kind 经映射表规范化
孤儿模块（USM / scene_ir）只作类型定义源，不实例化运行时状态。
纯 stdlib；import 无副作用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .delta import GENERATED_SNAPSHOT, SNAPSHOTS, StateDelta
from .state import CoordinateFrame, Timebase

__all__ = [
    "ORPHAN_TYPE_SOURCES",
    "ATTR_PROVENANCE_PRIORITY",
    "RELATION_ALIASES",
    "MigrationResult",
    "normalize_relation",
    "orphan_type_sources",
    "migrate_usm_states",
    "migrate_scene_ir_states",
    "migrate_entity_attributes",
    "migrate_relations",
    "migrate_timebase_and_frame",
    "migrate_version",
    "migrate_all",
    "apply_migration",
    "migrate_to_ueir",
]

RelationTriple = Tuple[str, str, str]

# §3.4：孤儿模块转纯类型定义源，关闭运行时实例化（此处只声明，不读环境变量）。
ORPHAN_TYPE_SOURCES: Dict[str, Tuple[str, ...]] = {
    "unified_semantic_map": (
        "UEIREntity", "UEIREvent", "UEIRRelation", "UEIRState", "type_definition_only"
    ),
    "scene_ir": (
        "Timebase", "CoordinateFrame", "EntityState4", "EntityRecord",
        "EventRecord", "type_definition_only",
    ),
    "semantic_world_plan": ("read_only_plan_view", "no_new_world_state"),
}

# §3.2：属性键冲突优先级，数值越大越优先。
ATTR_PROVENANCE_PRIORITY: Dict[str, int] = {
    "user_prompt": 5,
    "observed": 4,
    "model_predicted": 3,
    "rule_parser": 2,
    "generated": 1,
    "unknown": 0,
}

# §3.2：GraphEdge.relation / scene_ir relation 名 → _RELATION_KINDS 统一词表。
RELATION_ALIASES: Dict[str, str] = {
    "contains": "inside",
    "contain": "inside",
    "inside": "inside",
    "left_of": "near",
    "right_of": "near",
    "above": "above",
    "below": "under",
    "near": "near",
    "on": "on",
    "under": "under",
    "behind": "behind",
    "interacts": "touches",
    "interact": "touches",
    "touches": "touches",
    "touch": "touches",
    "attached_to": "on",
    "occludes": "behind",
    "holds": "holds",
    "owns": "owns",
    "has": "has",
    "follows": "follows",
    "before": "before",
    "during": "during",
    "after": "after",
    "causes": "causes",
    "enables": "enables",
    "prevents": "prevents",
    "same_as": "same_as",
    "part_of": "part_of",
}


def normalize_relation(kind: Any) -> str:
    """把各来源的关系名映射到统一词表；未知名原样小写保留（不丢信息）。"""
    k = str(kind or "").strip().lower()
    return RELATION_ALIASES.get(k, k)


def orphan_type_sources() -> Dict[str, Tuple[str, ...]]:
    """返回孤儿模块→类型定义源映射的副本（声明性，无副作用）。"""
    return {k: tuple(v) for k, v in ORPHAN_TYPE_SOURCES.items()}


# ---------------- 活跃源优先：读取辅助 ----------------
def _snapshot_obj(world: Any, snapshot: str) -> Any:
    if world is None:
        return None
    return getattr(world, snapshot, None)


def _active_entity(world: Any, snapshot: str, eid: str) -> Any:
    snap = _snapshot_obj(world, snapshot)
    if snap is None:
        return None
    if hasattr(snap, "get"):
        try:
            return snap.get(eid)
        except TypeError:
            pass
    ents = getattr(snap, "entities", None)
    if isinstance(ents, Mapping):
        return ents.get(eid)
    return None


def _entity_fields(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    out: Dict[str, Any] = {}
    for k in ("eid", "entity_id", "pos", "rot", "vel", "visible", "confidence",
              "attrs", "attributes", "state", "provenance"):
        if hasattr(obj, k):
            out[k] = getattr(obj, k)
    return out


def _active_keys(obj: Any) -> Set[str]:
    if obj is None:
        return set()
    fields = _entity_fields(obj)
    keys = set(fields) - {"eid", "entity_id", "provenance", "state"}
    attrs = fields.get("attrs") or fields.get("attributes") or {}
    if isinstance(attrs, Mapping):
        keys.update(str(k) for k in attrs)
    return keys


def _payload(value: Any) -> Dict[str, Any]:
    """EntityState4 的四态值 / USM.State.payload → dict；None 视为不存在。"""
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    fields = _entity_fields(value)
    fields.pop("eid", None)
    fields.pop("entity_id", None)
    fields.pop("provenance", None)
    fields.pop("state", None)
    return fields


def _filtered_payload(payload: Mapping[str, Any], active: Any) -> Dict[str, Any]:
    """活跃源已有的字段不再写入；空 payload 不产生 delta。"""
    locked = _active_keys(active)
    return {k: v for k, v in payload.items() if str(k) not in locked}


# ---------------- 逐字段迁移函数 ----------------
def migrate_usm_states(usm: Any, world: Any = None) -> List[StateDelta]:
    """USM.State(state_type=observed/target/predicted/generated) → 四快照。

    generated 态在此补齐（§3.2 新增快照）；world_state 已有字段优先，
    因此 active_world 中已存在的 eid/字段不再重复写入。
    """
    out: List[StateDelta] = []
    states = getattr(usm, "states", {}) or {}
    for state in (states.values() if isinstance(states, Mapping) else states):
        kind = str(getattr(state, "state_type", ""))
        if kind not in SNAPSHOTS:
            continue
        eid = str(getattr(state, "entity_id", ""))
        if not eid:
            continue
        payload = _filtered_payload(
            _payload(getattr(state, "payload", None)), _active_entity(world, kind, eid)
        )
        if payload:
            out.append(StateDelta(kind, eid, "value", payload, "merge"))
    return out


def migrate_scene_ir_states(scene_ir: Any, world: Any = None) -> List[StateDelta]:
    """EntityState4 的 observed/target/predicted/generated → 四快照。

    对同一 eid/快照，generated 与 observed 等互不覆盖；generated 单独进 generated。
    """
    out: List[StateDelta] = []
    ents = getattr(scene_ir, "entities", {}) or {}
    for eid, rec in (ents.items() if isinstance(ents, Mapping) else enumerate(ents)):
        eid = str(eid)
        st4 = getattr(rec, "state", None)
        if st4 is None and isinstance(rec, Mapping):
            st4 = rec.get("state")
        for snap in SNAPSHOTS:
            value = getattr(st4, snap, None) if st4 is not None else None
            if isinstance(st4, Mapping):
                value = st4.get(snap)
            if value is None:
                continue
            payload = _filtered_payload(_payload(value), _active_entity(world, snap, eid))
            if payload:
                out.append(StateDelta(snap, eid, "value", payload, "merge"))
    return out


def migrate_entity_attributes(
    usm: Any = None,
    scene_ir: Any = None,
    world: Any = None,
) -> Tuple[List[StateDelta], Dict[str, Dict[str, Any]]]:
    """三源属性合并为类型化字典，键冲突按 provenance 优先级决定。

    返回 (只含新增键的 delta 列表, 每个实体的最终属性字典)。
    world_state 活跃源已有的属性键被锁定，任何孤儿来源都不能覆盖。
    """
    candidates: Dict[str, Dict[str, Tuple[int, int, Any]]] = {}

    def offer(
        eid: str,
        key: str,
        value: Any,
        provenance: Any,
        source_rank: int,
        *,
        priority: Optional[int] = None,
    ) -> None:
        # active_world 的属性键是事实源，优先级高于任何孤儿来源的 provenance。
        pri = priority if priority is not None else ATTR_PROVENANCE_PRIORITY.get(
            str(provenance or "").lower(), 0)
        bucket = candidates.setdefault(str(eid), {})
        old = bucket.get(str(key))
        new = (pri, source_rank, value)
        if old is None or new[:2] > old[:2]:
            bucket[str(key)] = new

    # 源 0：USM.Entity.attributes（值多为 str，弱类型但不丢弃）
    usm_ents = getattr(usm, "entities", {}) or {}
    for _, ent in (usm_ents.items() if isinstance(usm_ents, Mapping) else enumerate(usm_ents)):
        eid = str(getattr(ent, "entity_id", ""))
        if not eid:
            continue
        attrs = getattr(ent, "attributes", {}) or {}
        prov = getattr(ent, "provenance", "rule_parser")
        for k, v in (attrs.items() if isinstance(attrs, Mapping) else []):
            offer(eid, str(k), v, prov, 0)

    # 源 1：scene_ir.EntityRecord.attributes（任意类型）
    ir_ents = getattr(scene_ir, "entities", {}) or {}
    for eid, rec in (ir_ents.items() if isinstance(ir_ents, Mapping) else enumerate(ir_ents)):
        eid = str(eid)
        attrs = getattr(rec, "attributes", {}) or {}
        prov = getattr(rec, "provenance", "user_prompt")
        for k, v in (attrs.items() if isinstance(attrs, Mapping) else []):
            offer(eid, str(k), v, prov, 1)

    # 源 2：活跃 world_state 自身属性 —— 最高优先且锁定
    if world is not None:
        for snap in SNAPSHOTS:
            sobj = _snapshot_obj(world, snap)
            ents = getattr(sobj, "entities", {}) if sobj is not None else {}
            if not isinstance(ents, Mapping):
                continue
            for eid, ent in ents.items():
                _fields = _entity_fields(ent)
                attrs = _fields.get("attrs") or _fields.get("attributes") or {}
                if not isinstance(attrs, Mapping):
                    continue
                for k, v in attrs.items():
                    offer(str(eid), str(k), v, "observed", 2, priority=10 ** 6)

    final: Dict[str, Dict[str, Any]] = {}
    deltas: List[StateDelta] = []
    for eid, bucket in candidates.items():
        chosen = {k: entry[2] for k, entry in bucket.items()}
        final[eid] = chosen
        active_ent = _active_entity(world, "observed", eid)
        locked = _active_keys(active_ent)
        newly = {k: v for k, v in chosen.items() if k not in locked}
        if newly:
            # 属性写入 observed 快照；逐键 delta 保证不含实体其它字段。
            for k, v in newly.items():
                deltas.append(StateDelta("observed", eid, k, v))
    return deltas, final


def _iter_relation_triples(source: Any) -> Iterable[RelationTriple]:
    """从 USM.relations / scene_ir.relations / GraphEdge 列表提取 (src,dst,kind)。"""
    if source is None:
        return
    if isinstance(source, Mapping):
        items = source.values()
    elif isinstance(source, (list, tuple, set)):
        items = source
    else:
        # scene_ir.relations / USM.relations / semantic_world_plan.edges
        items = getattr(source, "relations", None) or getattr(source, "edges", None) or []
        if isinstance(items, Mapping):
            items = items.values()
    for item in items:
        # semantic_world_plan.PlanEdge 把真正的边放在 .edge 里。
        if not isinstance(item, Mapping) and getattr(item, "edge", None) is not None:
            inner = item.edge
            if (getattr(inner, "source", None) or getattr(inner, "src_id", None)
                    or getattr(inner, "kind", None) or getattr(inner, "relation", None)):
                item = inner
        # scene_ir.relations 是 [(src, dst, kind)] 元组列表，直接识别为三元组。
        if isinstance(item, (tuple, list)) and len(item) == 3:
            yield (str(item[0]), str(item[1]), normalize_relation(item[2]))
            continue
        if isinstance(item, Mapping):
            a = item.get("source", item.get("src_id", item.get("src", item.get("a"))))
            b = item.get("target", item.get("dst_id", item.get("dst", item.get("b"))))
            k = item.get("kind", item.get("relation", item.get("rel")))
        else:
            a = getattr(item, "source", None) or getattr(item, "src_id", None) \
                or getattr(item, "src", None)
            b = getattr(item, "target", None) or getattr(item, "dst_id", None) \
                or getattr(item, "dst", None)
            k = getattr(item, "kind", None) or getattr(item, "relation", None) \
                or getattr(item, "rel", None)
        if a is None or b is None or k is None:
            continue
        yield (str(a), str(b), normalize_relation(k))


def migrate_relations(
    usm: Any = None,
    scene_ir: Any = None,
    semantic_world_plan: Any = None,
    world: Any = None,
) -> Tuple[List[StateDelta], Set[RelationTriple]]:
    """三源关系合并，按 (src,dst,kind) 去重；活跃源关系先占位，后面不得重复写入。"""
    unique: Set[RelationTriple] = set()
    order: List[RelationTriple] = []

    # 活跃源关系先占位：登记为事实，但不产生写回 delta（不重复写入）。
    active: Set[RelationTriple] = set()
    for snap in SNAPSHOTS:
        sobj = _snapshot_obj(world, snap)
        if sobj is not None:
            for triple in _iter_relation_triples(list(getattr(sobj, "relations", ()) or ())):
                active.add(triple)
                unique.add(triple)
    for src in (usm, scene_ir, semantic_world_plan):
        for triple in _iter_relation_triples(src):
            if triple not in unique:
                unique.add(triple)
                if triple not in active:
                    order.append(triple)

    deltas = [
        StateDelta("observed", a, "relation", (a, b, k), "add")
        for a, b, k in order
    ]
    return deltas, unique


def migrate_timebase_and_frame(scene_ir: Any = None) -> Tuple[Timebase, CoordinateFrame]:
    """scene_ir.Timebase / CoordinateFrame 迁入，默认值 fps=24/duration=6 保留。"""
    tb = getattr(scene_ir, "timebase", None) if scene_ir is not None else None
    cf = getattr(scene_ir, "coordinate_frame", None) if scene_ir is not None else None
    timebase = Timebase(
        fps=float(getattr(tb, "fps", 24.0)),
        duration=float(getattr(tb, "duration", 6.0)),
        time_unit=str(getattr(tb, "time_unit", "seconds")),
    )
    frame = CoordinateFrame(
        type=str(getattr(cf, "type", "world_xyz")),
        handedness=str(getattr(cf, "handedness", "right")),
        up_axis=str(getattr(cf, "up_axis", "y")),
    )
    return timebase, frame


def migrate_version(usm: Any = None, scene_ir: Any = None) -> Tuple[int, Dict[str, int]]:
    """USM 四平面 revision → 单一 version 种子 + 分平面戳。"""
    stamps: Dict[str, int] = {}
    revs = getattr(usm, "revisions", {}) or {}
    if isinstance(revs, Mapping):
        for k, v in revs.items():
            stamps[str(k)] = int(v)
    ir_rev = getattr(scene_ir, "revision", None) if scene_ir is not None else None
    if ir_rev is not None:
        stamps["scene_ir"] = int(ir_rev)
    seed = max(stamps.values()) if stamps else 0
    return seed, stamps


@dataclass
class MigrationResult:
    """迁移产物：可直接 commit 的增量 + 元信息（不直接改任何源模块）。"""

    deltas: List[StateDelta] = field(default_factory=list)
    entity_attrs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    relations: Set[RelationTriple] = field(default_factory=set)
    generated_eids: Set[str] = field(default_factory=set)
    timebase: Timebase = field(default_factory=Timebase)
    coordinate_frame: CoordinateFrame = field(default_factory=CoordinateFrame)
    version_seed: int = 0
    revision_stamps: Dict[str, int] = field(default_factory=dict)

    @property
    def changed_fields(self) -> Set[Tuple[str, str, str]]:
        return {d.key for d in self.deltas}


def migrate_all(
    usm: Any = None,
    scene_ir: Any = None,
    semantic_world_plan: Any = None,
    active_world: Any = None,
) -> MigrationResult:
    """§3.2 全表迁移：三套孤儿/计划视图 → 唯一状态增量。"""
    result = MigrationResult()
    result.deltas.extend(migrate_usm_states(usm, active_world))
    result.deltas.extend(migrate_scene_ir_states(scene_ir, active_world))
    attr_deltas, result.entity_attrs = migrate_entity_attributes(usm, scene_ir, active_world)
    result.deltas.extend(attr_deltas)
    rel_deltas, result.relations = migrate_relations(
        usm, scene_ir, semantic_world_plan, active_world)
    result.deltas.extend(rel_deltas)
    result.timebase, result.coordinate_frame = migrate_timebase_and_frame(scene_ir)
    result.version_seed, result.revision_stamps = migrate_version(usm, scene_ir)

    # generated 快照来源：USM.State(generated) + EntityState4.generated，单独登记。
    for d in result.deltas:
        if d.snapshot == GENERATED_SNAPSHOT:
            result.generated_eids.add(d.eid)
    return result


def apply_migration(
    world: Any,
    usm: Any = None,
    scene_ir: Any = None,
    semantic_world_plan: Any = None,
) -> int:
    """把迁移增量提交到唯一状态，返回新 version。源对象一律不被修改。"""
    result = migrate_all(usm, scene_ir, semantic_world_plan, active_world=world)
    world.timebase = result.timebase
    world.coordinate_frame = result.coordinate_frame
    world.version = max(int(getattr(world, "version", 0)), result.version_seed)
    world.revision_stamps.update(result.revision_stamps)
    return world.commit(result.deltas)


def migrate_to_ueir(
    result: MigrationResult,
    usm: Any = None,
    scene_ir: Any = None,
) -> Any:
    """§3.2 的 UEIR 行：从同一批源派生 HX1 UEIR 对象（延迟导入，不产生副作用）。

    若 helios_x.ueir 不可用则抛 ImportError；正常路径不修改 result / 源对象。
    """
    from ..ueir import (  # 延迟导入：HX2 可独立使用
        UEIR,
        UEIREntity,
        UEIRGeometry,
        UEIRRelation,
        UEIRState,
        UEIRTemporal,
    )

    ir = UEIR(version=result.version_seed)
    # 实体：USM + EntityRecord，entity_id 主键去重，user_prompt 优先。
    usm_ents = getattr(usm, "entities", {}) or {}
    sources: List[Tuple[int, Any]] = []
    for ent in (usm_ents.values() if isinstance(usm_ents, Mapping) else usm_ents):
        sources.append((ATTR_PROVENANCE_PRIORITY.get(
            str(getattr(ent, "provenance", "")).lower(), 0), ent))
    ir_ents = getattr(scene_ir, "entities", {}) or {}
    for eid, rec in (ir_ents.items() if isinstance(ir_ents, Mapping) else enumerate(ir_ents)):
        sources.append((ATTR_PROVENANCE_PRIORITY.get(
            str(getattr(rec, "provenance", "")).lower(), 0) + 1, rec))

    best: Dict[str, Tuple[int, Any]] = {}
    for rank, ent in sorted(sources, key=lambda x: x[0]):
        eid = str(getattr(ent, "entity_id", ""))
        if not eid:
            continue
        if eid not in best or rank >= best[eid][0]:
            best[eid] = (rank, ent)
    for eid, (_, ent) in best.items():
        ir.entities[eid] = UEIREntity(
            entity_id=eid,
            entity_type=str(getattr(ent, "entity_type", "object") or "object"),
            identity=str(getattr(ent, "identity", eid) or eid),
            attributes=dict(result.entity_attrs.get(eid, {})),
            confidence=float(getattr(ent, "confidence", 1.0)),
            provenance=str(getattr(ent, "provenance", "rule_parser") or "rule_parser"),
        )
        region = dict(result.entity_attrs.get(eid, {})).get("region")
        if region is not None:
            ir.geometries[eid] = UEIRGeometry(bbox=tuple(float(v) for v in region))

    # 关系：复用已去重的 (src,dst,kind) 集合。
    for i, (a, b, k) in enumerate(sorted(result.relations)):
        ir.relations[f"r{i}"] = UEIRRelation(f"r{i}", k, a, b)

    # State：由 delta 逆推出 state 引用（只存 world_ref + revision，不内嵌 payload）。
    for d in result.deltas:
        if d.snapshot not in SNAPSHOTS or d.eid not in ir.entities:
            continue
        key = (d.snapshot, d.eid)
        sid = f"s_{d.snapshot}_{d.eid}"
        if sid in ir.states:
            continue
        ir.states[sid] = UEIRState(
            sid, d.eid, d.snapshot,
            world_ref=f"{d.snapshot}:{d.eid}",
            revision=int(result.revision_stamps.get("world", 0)),
        )

    ir.temporal = UEIRTemporal(
        fps=result.timebase.fps,
        duration=result.timebase.duration,
        time_unit=result.timebase.time_unit,
    )
    return ir
