# -*- coding: utf-8 -*-
"""Scene IR —— USPG 统一场景数据契约（L0 契约层，纯数据，不碰模型）。

来源：USPG / X3D-AR 方案调研 + 实现设计
      the X3D/AR audit note §1.1

职责边界（必须遵守）
------------------
1. 本模块**只有 dataclass + 纯函数**，无 torch、无 RNG、无 nn.Module、
   不消耗随机数、不进前向。它不算"构造即弃的孤儿模块"——L1 的 USCC / SCF
   会消费它；未接线时它只服务于数据管线和单元测试。
2. 统一身份：Entity ID / Event ID / Coordinate Frame / Timebase / Revision
   全场景唯一，替代 AST / WorldState 各建一套 ID 的现状。
3. 四态分离：Observed / Target / Predicted / Generated。
   **Generated 是观测结果，不是权威事实，绝不能写回 Target。**
   这条用 ``assert_generated_not_authoritative`` 硬检查，违反即抛异常。
4. Revision 单调：任何被接受的状态事务都必须 ``bump_revision()``。

回滚开关：``PYRAGATE_SCENE_IR=0`` 时数据管线不构造 IR，走现有 SceneAST 直通路。
默认 1（开启）。配置字段缺失按开启处理。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def ir_enabled() -> bool:
    """L0 契约是否启用；默认开，env=0/false/off/none 回滚到旧直通路。"""
    v = os.environ.get("PYRAGATE_SCENE_IR")
    if v is None:
        return True
    return str(v).strip().lower() not in {"0", "false", "no", "off", "none", ""}


@dataclass
class Timebase:
    fps: float = 24.0
    duration: float = 6.0
    time_unit: str = "seconds"


@dataclass
class CoordinateFrame:
    type: str = "world_xyz"
    handedness: str = "right"
    up_axis: str = "y"


@dataclass
class EntityState4:
    """同一实体的四态。四者互不覆盖，尤其 generated 不得覆盖 target。"""
    observed: Optional[Dict[str, Any]] = None
    target: Optional[Dict[str, Any]] = None
    predicted: Optional[Dict[str, Any]] = None
    generated: Optional[Dict[str, Any]] = None

    def active_states(self) -> List[str]:
        return [k for k in ("observed", "target", "predicted", "generated")
                if getattr(self, k) is not None]


@dataclass
class EntityRecord:
    entity_id: str
    entity_type: str = "object"
    attributes: Dict[str, Any] = field(default_factory=dict)
    state: EntityState4 = field(default_factory=EntityState4)
    confidence: float = 1.0
    provenance: str = "user_prompt"

    def validate(self) -> List[str]:
        errs: List[str] = []
        if not self.entity_id:
            errs.append("EntityRecord 缺 entity_id")
        if not (0.0 <= float(self.confidence) <= 1.0):
            errs.append(f"{self.entity_id}: confidence={self.confidence} 越界")
        if self.provenance not in {"user_prompt", "observed", "model_predicted",
                                   "generated", "unknown"}:
            errs.append(f"{self.entity_id}: 未知 provenance={self.provenance!r}")
        return errs


@dataclass
class EventRecord:
    event_id: str
    event_type: str
    actor: str
    target: Optional[str] = None
    time: Tuple[float, float] = (0.0, 1.0)
    preconditions: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)

    def validate(self) -> List[str]:
        errs: List[str] = []
        if not self.event_id:
            errs.append("EventRecord 缺 event_id")
        if not self.actor:
            errs.append(f"{self.event_id}: 缺 actor")
        if float(self.time[0]) > float(self.time[1]):
            errs.append(f"{self.event_id}: time 区间反序 {self.time}")
        return errs


@dataclass
class SceneIR:
    """统一场景中间表示。所有场景相关模块共用这一份身份与版本体系。"""
    schema_version: str = "1.0"
    scene_id: str = ""
    revision: int = 0
    timebase: Timebase = field(default_factory=Timebase)
    coordinate_frame: CoordinateFrame = field(default_factory=CoordinateFrame)
    entities: Dict[str, EntityRecord] = field(default_factory=dict)
    events: Dict[str, EventRecord] = field(default_factory=dict)
    relations: List[Tuple[str, str, str]] = field(default_factory=list)
    uncertainty: Dict[str, float] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)

    # ---------------- 校验 ----------------
    def validate(self) -> List[str]:
        errs: List[str] = []
        for eid, ent in self.entities.items():
            if eid != ent.entity_id:
                errs.append(f"entity key={eid} 与 entity_id={ent.entity_id} 不一致")
            errs.extend(ent.validate())
        for evid, ev in self.events.items():
            if evid != ev.event_id:
                errs.append(f"event key={evid} 与 event_id={ev.event_id} 不一致")
            errs.extend(ev.validate())
            if ev.actor not in self.entities:
                errs.append(f"event {evid} actor={ev.actor} 不在 entities")
            if ev.target is not None and ev.target not in self.entities:
                errs.append(f"event {evid} target={ev.target} 不在 entities")
        for a, b, rel in self.relations:
            if a not in self.entities:
                errs.append(f"relation 悬空 src={a}")
            if b not in self.entities:
                errs.append(f"relation 悬空 dst={b}")
            if not rel:
                errs.append(f"relation {a}->{b} 缺类型")
        self.assert_generated_not_authoritative()
        return errs

    def assert_generated_not_authoritative(self) -> None:
        """硬约束：generated 只能是观测，不能成为 target 的来源。

        provenance='generated' 的实体若同时带有 target 态，视为把模型自己
        生成的结果当成用户目标——方案明确禁止。这里直接抛异常。
        """
        for eid, ent in self.entities.items():
            if ent.provenance == "generated" and ent.state.target is not None:
                raise ValueError(
                    f"[SceneIR] 实体 {eid} provenance=generated 却携带 target 态；"
                    "生成结果不得覆盖/充当权威目标状态")

    def bump_revision(self) -> int:
        """任何被接受的状态事务后调用，保证版本单调可追踪。"""
        self.revision += 1
        return self.revision

    # ---------------- 序列化 ----------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneIR":
        d = dict(data)
        tb = d.get("timebase") or {}
        cf = d.get("coordinate_frame") or {}
        d["timebase"] = Timebase(**tb) if not isinstance(tb, Timebase) else tb
        d["coordinate_frame"] = (CoordinateFrame(**cf)
                                 if not isinstance(cf, CoordinateFrame) else cf)
        ents: Dict[str, EntityRecord] = {}
        for k, v in (d.get("entities") or {}).items():
            if isinstance(v, EntityRecord):
                ents[k] = v
                continue
            v = dict(v)
            st = v.get("state") or {}
            v["state"] = (EntityState4(**st) if not isinstance(st, EntityState4) else st)
            ents[k] = EntityRecord(**v)
        d["entities"] = ents
        evs: Dict[str, EventRecord] = {}
        for k, v in (d.get("events") or {}).items():
            if isinstance(v, EventRecord):
                evs[k] = v
            else:
                v = dict(v)
                if isinstance(v.get("time"), list):
                    v["time"] = tuple(v["time"])
                evs[k] = EventRecord(**v)
        d["events"] = evs
        d["relations"] = [tuple(x) for x in (d.get("relations") or [])]
        known = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_json(cls, s: str) -> "SceneIR":
        return cls.from_dict(json.loads(s))

    # ---------------- 桥接现有模块 ----------------
    @classmethod
    def from_ast_and_world(cls, ast, world=None, scene_id: str = "") -> "SceneIR":
        """从现有 SceneAST + PersistentWorldStateGraph 构造 IR（不重写它们）。

        这是与 L1 的接口边界：AST 提供实体/关系/事件结构，WorldState 提供
        已观测/目标/预测状态。两边 ID 通过 ``entity_id`` 直接对齐。
        """
        ir = cls(scene_id=scene_id)
        if ast is not None:
            for n in getattr(ast, "nodes", {}).values() if isinstance(
                    getattr(ast, "nodes", None), dict) else getattr(ast, "entities", []):
                nid = str(getattr(n, "nid", None) or getattr(n, "id", ""))
                if not nid:
                    continue
                attrs = dict(getattr(n, "attrs", {}) or {})
                ir.entities[nid] = EntityRecord(
                    entity_id=nid,
                    entity_type=str(getattr(n, "ntype", "entity")),
                    attributes=attrs,
                    confidence=float(getattr(n, "confidence", 1.0)),
                    provenance="model_predicted",
                )
            for a, b, rel in (getattr(ast, "edges", None) or []):
                ir.relations.append((str(a), str(b), str(rel)))
            # 时间基准尽力从 AST 推断，缺失用默认，不编造
            tr = getattr(ast, "time_range", None)
            if isinstance(tr, (tuple, list)) and len(tr) == 2:
                ir.timebase.duration = float(tr[1]) - float(tr[0])
        if world is not None:
            for eid in (world.entity_ids() if hasattr(world, "entity_ids") else []):
                rec = ir.entities.get(eid)
                if rec is None:
                    rec = EntityRecord(entity_id=eid, provenance="observed")
                    ir.entities[eid] = rec
                ent = world.get(eid)
                if ent is None:
                    continue
                state_dict = {
                    "pos": list(getattr(ent, "pos", ()) or ()),
                    "vel": list(getattr(ent, "vel", ()) or ()),
                    "visibility": float(getattr(ent, "visibility", 1.0)),
                }
                # WorldState 的 observe/predict/set_target 分别写入对应态
                if rec.state.observed is None:
                    rec.state.observed = dict(state_dict)
                rec.provenance = "observed"
        return ir

    def summary(self) -> str:
        return (f"SceneIR(rev={self.revision} entities={len(self.entities)} "
                f"events={len(self.events)} relations={len(self.relations)})")
