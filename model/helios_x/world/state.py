"""HX2 · PersistentWorldStateGraph 扩展版（唯一世界状态所有者）。

契约来源：HELIOS_X_UEIR_TYPE_SYSTEM_CONTRACT.md §3.2/§3.3、
HELIOS_X_UNIFIED_ARCHITECTURE_DESIGN.md §1.2/§1.3。

  * 四快照 observed / predicted / target / generated（generated 为新增）。
  * version:int，每次 commit 单调 +1。
  * commit(delta) 只写 (snapshot, eid, field) 定位到的值，绝不整快照覆盖。
  * 订阅广播：订阅者（Core 1..6）只读快照 + 收 StateDelta，不持有状态。
  * 硬约束：generated 写入不可能改变 target —— 入口过滤、写入隔离、出口断言三层设防。

纯 torch/stdlib；import 无副作用；不接入任何生产链路。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple

from .delta import (
    ENTITY_FIELDS,
    GENERATED_SNAPSHOT,
    SNAPSHOTS,
    StateDelta,
    StateDeltaBatch,
    iter_deltas,
)

__all__ = [
    "STATE_DIM",
    "Timebase",
    "CoordinateFrame",
    "EntityState",
    "WorldSnapshot",
    "PersistentWorldStateGraph",
]


STATE_DIM: int = 16
_VEC3 = (0.0, 0.0, 0.0)


@dataclass
class Timebase:
    """来自 scene_ir.Timebase:39-42，默认值原样保留。"""

    fps: float = 24.0
    duration: float = 6.0
    time_unit: str = "seconds"

    def __post_init__(self) -> None:
        self.fps = float(self.fps)
        self.duration = float(self.duration)


@dataclass
class CoordinateFrame:
    """来自 scene_ir.CoordinateFrame:46-49，默认值原样保留。"""

    type: str = "world_xyz"
    handedness: str = "right"
    up_axis: str = "y"


@dataclass
class EntityState:
    """从生产 EntityState 逐字段照搬（eid/pos/rot/vel/visible/confidence/attrs）。"""

    eid: str
    pos: Tuple[float, float, float] = _VEC3
    rot: Tuple[float, float, float] = _VEC3
    vel: Tuple[float, float, float] = _VEC3
    visible: float = 1.0
    confidence: float = 1.0
    attrs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.eid = str(self.eid)
        self.pos = tuple(float(v) for v in self.pos)
        self.rot = tuple(float(v) for v in self.rot)
        self.vel = tuple(float(v) for v in self.vel)
        self.visible = float(self.visible)
        self.confidence = float(self.confidence)
        if not isinstance(self.attrs, dict):
            self.attrs = dict(self.attrs or {})

    def as_dict(self) -> Dict[str, Any]:
        return {
            "eid": self.eid,
            "pos": self.pos,
            "rot": self.rot,
            "vel": self.vel,
            "visible": self.visible,
            "confidence": self.confidence,
            "attrs": dict(self.attrs),
        }

    def features(self, dim: int = STATE_DIM) -> List[float]:
        v = list(self.pos) + list(self.rot) + list(self.vel) + [
            float(self.visible), float(self.confidence),
            float(self.attrs.get("held", 0.0)),
            float(self.attrs.get("graspable", 1.0)),
        ]
        if len(v) < dim:
            v += [0.0] * (dim - len(v))
        return v[:dim]


@dataclass
class WorldSnapshot:
    """一个状态的实体字典 + 关系集合。"""

    entities: Dict[str, EntityState] = field(default_factory=dict)
    relations: Set[Tuple[str, str, str]] = field(default_factory=set)

    def get(self, eid: str) -> Optional[EntityState]:
        return self.entities.get(str(eid))

    def has_relation(self, a: str, b: str, kind: str) -> bool:
        triple = (str(a), str(b), str(kind))
        return triple in self.relations or (str(b), str(a), str(kind)) in self.relations

    def to_features(self, dim: int = STATE_DIM) -> Any:
        """torch.Tensor [N,dim]；torch 延迟导入，保证 import 零依赖副作用。"""
        import torch

        if not self.entities:
            return torch.zeros(0, dim)
        return torch.tensor([e.features(dim) for e in self.entities.values()],
                            dtype=torch.float32)


class PersistentWorldStateGraph:
    """唯一可变世界状态。Core 只读 ``view()`` 并输出 StateDelta，由本类单点 commit。"""

    def __init__(self) -> None:
        self.observed = WorldSnapshot()
        self.predicted = WorldSnapshot()
        self.target = WorldSnapshot()
        self.generated = WorldSnapshot()  # §3.2 新增快照
        # 四个快照的 relations 集合与 self.relations 共享同一对象，两个视图始终一致。
        self.relations: Dict[str, Set[Tuple[str, str, str]]] = {
            s: getattr(self, s).relations for s in SNAPSHOTS
        }
        self.timebase = Timebase()
        self.coordinate_frame = CoordinateFrame()
        self.version: int = 0
        # USM 四平面 revision -> 分平面戳；全局 version 与之解耦，只由 commit 递增。
        self.revision_stamps: Dict[str, int] = {}
        self._subscribers: Dict[int, Callable[..., Any]] = {}
        self._next_sub_id: int = 0
        self.broadcast_log: List[Tuple[StateDelta, int]] = []

    # ---------------- 订阅 ----------------
    def subscribe(self, callback: Callable[..., Any]) -> int:
        """返回订阅 token。广播依次调用 ``callback(delta, version)``；
        只接受一个参数的订阅者退化为 ``callback(delta)``。"""
        if not callable(callback):
            raise TypeError("订阅者必须可调用")
        self._next_sub_id += 1
        token = self._next_sub_id
        self._subscribers[token] = callback
        return token

    def unsubscribe(self, token: int) -> bool:
        return self._subscribers.pop(token, None) is not None

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    # ---------------- 读视图 ----------------
    def view(self, snapshot: str = "observed") -> WorldSnapshot:
        if snapshot not in SNAPSHOTS:
            raise ValueError(f"非法 snapshot: {snapshot!r}")
        return getattr(self, snapshot)

    def get(self, eid: str, snapshot: str = "observed") -> Optional[EntityState]:
        return self.view(snapshot).get(eid)

    def entity_ids(self, snapshot: str = "observed") -> List[str]:
        return list(self.view(snapshot).entities)

    def to_features(self, snapshot: str = "observed", dim: int = STATE_DIM) -> Any:
        return self.view(snapshot).to_features(dim)

    # ---------------- commit ----------------
    def commit(self, delta: Any, *, broadcast: bool = True) -> int:
        """应用增量并把 version +1，返回新版本。

        ``delta`` 可为单个 StateDelta、StateDeltaBatch 或其可迭代集合。
        只写 delta 显式携带的字段；generated 的 delta 在三层设防下无法触碰 target。
        """
        deltas = list(iter_deltas(delta))
        for d in deltas:
            self._apply_delta(d)
        self.version += 1
        if broadcast:
            for d in deltas:
                for cb in list(self._subscribers.values()):
                    self._broadcast_one(cb, d, self.version)
        return self.version

    def _apply_delta(self, d: StateDelta) -> None:
        snap: WorldSnapshot = getattr(self, d.snapshot)
        eid = d.eid
        before = self._target_fingerprint() if d.snapshot == GENERATED_SNAPSHOT else None
        # 第一层设防：generated 的 payload 里任何 target 相关键就地剔除。
        value = self._sanitize_generated_value(d.value) if before is not None else d.value

        if d.field == "relation":
            triple = tuple(str(x) for x in value)
            if len(triple) != 3:
                raise ValueError(f"relation delta 需要 (src,dst,kind)，收到 {value!r}")
            if d.action == "remove":
                snap.relations.discard(triple)
            else:
                snap.relations.add(triple)
        else:
            ent = snap.entities.get(eid)
            if ent is None:
                base = None if d.snapshot == "observed" else self.observed.entities.get(eid)
                # 复制 base：避免 observed/predicted/target 共享对象导致跨快照串写。
                ent = replace(base, eid=eid, attrs=dict(base.attrs)) if base is not None \
                    else EntityState(eid=eid)
            snap.entities[eid] = self._apply_fields(ent, d.snapshot, d.field, value, d.action)

        # 第三层设防：出口断言，任何绕过前两层的实现改动都会立刻暴露。
        if before is not None and self._target_fingerprint() != before:
            raise AssertionError("硬约束违反：generated 写入改变了 target")

    @staticmethod
    def _apply_fields(
        ent: EntityState, snapshot: str, name: str, value: Any, action: str
    ) -> EntityState:
        if name == "value" and isinstance(value, Mapping):
            kw: Dict[str, Any] = {}
            for k in ENTITY_FIELDS:
                if k in value:
                    kw[k] = value[k]
            extra = {k: v for k, v in value.items() if k not in ENTITY_FIELDS and k != "eid"}
            if extra or "attrs" in kw:
                kw["attrs"] = {**ent.attrs, **dict(kw.get("attrs") or {}), **extra}
            for k in ("pos", "rot", "vel"):
                if k in kw:
                    kw[k] = tuple(float(x) for x in kw[k])
            for k in ("visible", "confidence"):
                if k in kw:
                    kw[k] = float(kw[k])
            return replace(ent, **kw)
        if name == "revision":
            return replace(ent, attrs={**ent.attrs, "__revision__": int(value)})
        if name == "attrs":
            merged = dict(value or {}) if action == "replace" else {**ent.attrs, **dict(value or {})}
            return replace(ent, attrs=merged)
        if name in ENTITY_FIELDS:
            if name == "attrs":
                val = dict(value or {})
            elif name in ("pos", "rot", "vel"):
                val = tuple(float(x) for x in value)
            else:
                val = float(value)
            return replace(ent, **{name: val})
        # 未知 field 一律视作属性键（color / held ...），不新建顶层字段。
        return replace(ent, attrs={**ent.attrs, name: value})

    @staticmethod
    def _sanitize_generated_value(value: Any) -> Any:
        """generated payload 中任何 target 相关键就地剔除，杜绝间接写回。"""
        if not isinstance(value, Mapping):
            return value
        clean = dict(value)
        for k in ("target", "target_attrs", "target_state"):
            clean.pop(k, None)
        for k in list(clean):
            if str(k).startswith("target:") or str(k).startswith("target."):
                clean.pop(k, None)
        return clean

    def _target_fingerprint(self) -> Tuple[Any, ...]:
        snap = self.target
        ents = tuple(sorted(
            (eid, e.pos, e.rot, e.vel, e.visible, e.confidence,
             tuple(sorted((str(k), repr(v)) for k, v in e.attrs.items())))
            for eid, e in snap.entities.items()
        ))
        return (ents, tuple(sorted(snap.relations)))

    def _broadcast_one(self, cb: Callable[..., Any], d: StateDelta, version: int) -> None:
        self.broadcast_log.append((d, version))
        try:
            cb(d, version)
        except TypeError:
            cb(d)

    # ---------------- 便捷写入（全部经过 commit） ----------------
    def observe(self, eid: str, **kw: Any) -> EntityState:
        batch = StateDeltaBatch([StateDelta("observed", eid, k, v) for k, v in kw.items()])
        self.commit(batch)
        return self.observed.entities[str(eid)]

    def predict(self, eid: str, **kw: Any) -> EntityState:
        batch = StateDeltaBatch([StateDelta("predicted", eid, k, v) for k, v in kw.items()])
        self.commit(batch)
        return self.predicted.entities[str(eid)]

    def set_target(self, eid: str, **kw: Any) -> EntityState:
        batch = StateDeltaBatch([StateDelta("target", eid, k, v) for k, v in kw.items()])
        self.commit(batch)
        return self.target.entities[str(eid)]

    def generate(self, eid: str, **kw: Any) -> EntityState:
        """generated 专用写入；出口断言保证 target 指纹不变。"""
        before_generated = self._target_fingerprint()
        batch = StateDeltaBatch([
            StateDelta("generated", eid, k, self._sanitize_generated_value(v))
            for k, v in kw.items()
        ])
        self.commit(batch)
        if self._target_fingerprint() != before_generated:
            raise AssertionError("generate() 修改了 target")
        return self.generated.entities[str(eid)]

    def add_relation(self, a: str, b: str, kind: str, snapshot: str = "observed") -> None:
        self.commit(StateDelta(snapshot, str(a), "relation", (str(a), str(b), str(kind)), "add"))

    # ---------------- 一致性 / 元信息 ----------------
    def identity_consistency(self) -> float:
        o = set(self.observed.entities)
        p = set(self.predicted.entities)
        t = set(self.target.entities)
        if not o:
            return 1.0
        score = 1.0
        if p:
            score *= len(o & p) / max(1, len(o | p))
        if t:
            score *= len(o & t) / max(1, len(o | t))
        return float(score)

    def consistency(self) -> Dict[str, Any]:
        return {
            "identity": self.identity_consistency(),
            "version": self.version,
            "n_observed": len(self.observed.entities),
            "n_predicted": len(self.predicted.entities),
            "n_target": len(self.target.entities),
            "n_generated": len(self.generated.entities),
        }

    def snapshot_names(self) -> Tuple[str, ...]:
        return SNAPSHOTS
