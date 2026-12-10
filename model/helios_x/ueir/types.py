"""UEIR 九类对象与容器类型（HELIOS-X 阶段 2 契约 §1）。

纯 stdlib 实现，无 torch 依赖、无随机权重、无 import 副作用。
字段逐项来自 HELIOS_X_UEIR_TYPE_SYSTEM_CONTRACT.md §1，来源行号见契约文档。

设计要点：
  * State 不内嵌四态 payload，只存 world_ref + revision（version 别名）。
  * 所有时间统一归一化到 [0,1]；整数帧索引在入口按 fps*duration 换算。
  * Attribute 契约上不单独建对象，这里提供 UEIRAttribute 作为类型化值包装；
    Entity.attributes 仍存原始 AttributeValue，schema 对两种形态都接受。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "DEFAULT_FPS", "DEFAULT_DURATION",
    "STATE_TYPES", "ENTITY_TYPES", "RELATION_KINDS", "RELATION_PREDICATES",
    "PROVENANCES", "CAUSAL_CONDITIONS", "MODALITY_KINDS",
    "AttributeValue", "AttributeType", "normalize_time_range",
    "UEIRIssue", "Change", "StateDelta",
    "UEIRCoordinateFrame", "UEIREntity", "UEIRAttribute", "UEIRGeometry",
    "UEIRRelation", "UEIRState", "UEIREvent", "UEIRCausality",
    "UEIRTemporal", "UEIRModality", "UEIR",
]

DEFAULT_FPS: float = 24.0
DEFAULT_DURATION: float = 6.0

# §1.5 四态白名单（来自 USM State.__post_init__:90-92）
STATE_TYPES: FrozenSet[str] = frozenset({"observed", "target", "predicted", "generated"})
# §1.1 实体类型枚举
ENTITY_TYPES: FrozenSet[str] = frozenset({"object", "person", "environment", "sound_source"})
# §1.4 关系大类白名单
RELATION_KINDS: FrozenSet[str] = frozenset(
    {"spatial", "ownership", "interaction", "temporal", "causal", "identity"}
)
# §1.4 细粒度谓词 -> 大类，源自 USM _RELATION_KINDS:95-103
RELATION_PREDICATES: Mapping[str, str] = MappingProxyType({
    "above": "spatial", "inside": "spatial", "behind": "spatial",
    "near": "spatial", "on": "spatial", "under": "spatial",
    "holds": "ownership", "owns": "ownership", "has": "ownership",
    "touches": "interaction", "follows": "interaction",
    "before": "temporal", "during": "temporal", "after": "temporal",
    "causes": "causal", "enables": "causal", "prevents": "causal",
    "same_as": "identity", "part_of": "identity",
})
PROVENANCES: FrozenSet[str] = frozenset(
    {"rule_parser", "user_prompt", "observed", "model_predicted", "generated"}
)
CAUSAL_CONDITIONS: FrozenSet[str] = frozenset({"causes", "enables", "prevents"})
MODALITY_KINDS: FrozenSet[str] = frozenset({"video", "audio", "3d"})

AttributeValue = Union[str, float, bool, Tuple[float, ...]]


class AttributeType(str, Enum):
    """属性注册表的值类型。"""

    STR = "str"
    FLOAT = "float"
    BOOL = "bool"
    FLOAT_TUPLE = "float_tuple"

    @classmethod
    def coerce(cls, value: Any) -> "AttributeType":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value))
        except ValueError as exc:
            raise ValueError(f"未知 AttributeType: {value!r}") from exc

    def check(self, value: Any) -> bool:
        """严格类型检查：bool 与 float 不互换，避免静默转换。"""
        if isinstance(value, UEIRAttribute):
            value = value.value
        if self is AttributeType.STR:
            return isinstance(value, str)
        if self is AttributeType.BOOL:
            return type(value) is bool
        if self is AttributeType.FLOAT:
            return type(value) in (float, int)
        if self is AttributeType.FLOAT_TUPLE:
            return (isinstance(value, tuple) and len(value) > 0
                    and all(type(v) in (float, int) for v in value))
        return False


def normalize_time_range(
    value: Sequence[Any],
    fps: float = DEFAULT_FPS,
    duration: float = DEFAULT_DURATION,
) -> Tuple[float, float]:
    """把时间区间归一化为 [0,1] float。

    整数帧索引按 fps*duration 换算（契约 §1.6：帧索引在 Compiler 入口除总帧数）。
    已经落在 [0,1] 的值原样保留，不 reorder、不 clamp：非法区间留给 schema/verifier 报告。
    """
    seq = tuple(value)
    if len(seq) != 2:
        raise ValueError(f"time_range 必须二分量: {value!r}")
    total_frames = max(1e-9, float(fps) * float(duration))
    out = []
    for v in seq:
        if isinstance(v, bool):
            out.append(1.0 if v else 0.0)
        else:
            f = float(v)
            out.append(f if 0.0 <= f <= 1.0 else f / total_frames)
    return (out[0], out[1])


@dataclass(frozen=True)
class UEIRIssue:
    """Schema 校验返回的问题项（error 为编译前拒绝项）。"""

    code: str
    message: str
    severity: str = "error"
    path: str = ""

    def __str__(self) -> str:
        loc = f" [{self.path}]" if self.path else ""
        return f"{self.severity}:{self.code}{loc} {self.message}"


@dataclass(frozen=True)
class Change:
    """UEIRCompiler.diff 返回的增量变更项。"""

    domain: str   # entity / relation / state / event / causality / modality / temporal
    object_id: str
    action: str   # added / removed / modified


@dataclass
class StateDelta:
    """写回 PersistentWorldStateGraph 的增量（只含变化的 snapshot/eid/field）。

    本定义与 world 组的 StateDelta 结构兼容，本包不依赖 world 包即可独立运行。
    """

    snapshot: str
    eid: str
    field: str = "value"
    value: Any = None


@dataclass
class UEIRCoordinateFrame:
    """来自 scene_ir.CoordinateFrame:46。"""

    type: str = "world_xyz"
    handedness: str = "right"
    up_axis: str = "y"


@dataclass
class UEIREntity:
    """§1.1 Entity。attributes 的键需在 schema 注册。"""

    entity_id: str
    entity_type: str = "object"
    identity: str = ""
    attributes: Dict[str, AttributeValue] = field(default_factory=dict)
    confidence: float = 1.0
    provenance: str = "rule_parser"
    state_version: int = 0

    def __post_init__(self) -> None:
        self.entity_id = str(self.entity_id)
        self.entity_type = str(self.entity_type)
        self.identity = str(self.identity)
        self.confidence = float(self.confidence)
        self.state_version = int(self.state_version)


@dataclass
class UEIRAttribute:
    """§1.2 类型化属性值的显式包装（可选形态）。"""

    key: str
    value: AttributeValue
    value_type: Optional[AttributeType] = None

    def __post_init__(self) -> None:
        if self.value_type is None:
            v = self.value
            if isinstance(v, bool):
                self.value_type = AttributeType.BOOL
            elif isinstance(v, str):
                self.value_type = AttributeType.STR
            elif isinstance(v, tuple):
                self.value_type = AttributeType.FLOAT_TUPLE
            else:
                self.value_type = AttributeType.FLOAT
        else:
            self.value_type = AttributeType.coerce(self.value_type)


@dataclass
class UEIRGeometry:
    """§1.3 Geometry。bbox 为归一化 (x1,y1,x2,y2)。"""

    frame: UEIRCoordinateFrame = field(default_factory=UEIRCoordinateFrame)
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    topology: Union[str, Sequence[Tuple[str, str]]] = "box"
    pyramid_level: int = 1
    geometry_known: bool = True

    def __post_init__(self) -> None:
        self.bbox = tuple(float(v) for v in self.bbox)  # type: ignore[assignment]
        self.pyramid_level = int(self.pyramid_level)
        self.geometry_known = bool(self.geometry_known)


@dataclass
class UEIRRelation:
    """§1.4 Relation。kind 可为大类或 _RELATION_KINDS 中的细粒度谓词。"""

    relation_id: str
    kind: str
    source: str
    target: str
    confidence: float = 1.0
    time_range: Tuple[float, float] = (0.0, 1.0)
    provenance: str = "rule_parser"

    def __post_init__(self) -> None:
        self.confidence = float(self.confidence)
        self.time_range = normalize_time_range(self.time_range)


@dataclass
class UEIRState:
    """§1.5 State：只持有 world_ref + revision，不内嵌四态 payload。"""

    state_id: str
    entity_id: str
    state_type: str
    world_ref: str = ""
    revision: int = 0

    def __post_init__(self) -> None:
        if self.state_type not in STATE_TYPES:
            raise ValueError(f"非法状态类型: {self.state_type}")
        self.revision = int(self.revision)
        self.world_ref = str(self.world_ref)

    @property
    def version(self) -> int:
        """契约任务书所称 version 即本字段 revision。"""
        return self.revision


@dataclass
class UEIREvent:
    """§1.6 Event。time_range 统一归一化 [0,1]。"""

    event_id: str
    event_type: str = "UNKNOWN"
    actor: str = ""
    target: Optional[str] = None
    time_range: Tuple[float, float] = (0.0, 1.0)
    preconditions: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)
    confidence: float = 1.0

    def __post_init__(self) -> None:
        self.time_range = normalize_time_range(self.time_range)
        self.confidence = float(self.confidence)

    @classmethod
    def from_frames(
        cls,
        event_id: str,
        frame_range: Tuple[int, int],
        temporal: "UEIRTemporal",
        **kwargs: Any,
    ) -> "UEIREvent":
        """整数帧索引入口：按 temporal 的 fps*duration 换算后构造。"""
        return cls(event_id=event_id,
                   time_range=normalize_time_range(frame_range, temporal.fps, temporal.duration),
                   **kwargs)


@dataclass
class UEIRCausality:
    """§1.7 Causality。condition ∈ causes/enables/prevents。"""

    cause: str
    effect: str
    condition: str = "causes"
    soft: bool = False
    time_range: Tuple[float, float] = (0.0, 1.0)

    def __post_init__(self) -> None:
        self.soft = bool(self.soft)
        self.time_range = normalize_time_range(self.time_range)


@dataclass
class UEIRTemporal:
    """§1.7b Temporal：全局时间基准 + 跨模态同步组。"""

    fps: float = DEFAULT_FPS
    duration: float = DEFAULT_DURATION
    time_unit: str = "seconds"
    t0: float = 0.0
    t1: float = 1.0
    sync_group: str = ""

    def __post_init__(self) -> None:
        self.fps = float(self.fps)
        self.duration = float(self.duration)
        self.t0, self.t1 = normalize_time_range((self.t0, self.t1), self.fps, self.duration)

    @property
    def total_frames(self) -> float:
        return max(1e-9, self.fps * self.duration)

    def normalize(self, value: Sequence[Any]) -> Tuple[float, float]:
        return normalize_time_range(value, self.fps, self.duration)


@dataclass
class UEIRModality:
    """§1.8 Modality：video/audio/3d 通过同一 entity_id 共享实体。"""

    kind: str
    ref: str
    entity_id: str
    temporal_ref: Optional[Union[str, UEIRTemporal]] = None


@dataclass
class UEIR:
    """UEIR 顶层容器：九类对象的唯一集合，version 只读引用世界版本。"""

    version: int = 0
    entities: Dict[str, UEIREntity] = field(default_factory=dict)
    geometries: Dict[str, UEIRGeometry] = field(default_factory=dict)
    relations: Dict[str, UEIRRelation] = field(default_factory=dict)
    states: Dict[str, UEIRState] = field(default_factory=dict)
    events: Dict[str, UEIREvent] = field(default_factory=dict)
    causalities: List[UEIRCausality] = field(default_factory=list)
    temporal: UEIRTemporal = field(default_factory=UEIRTemporal)
    modalities: List[UEIRModality] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.version = int(self.version)

    @property
    def entity_ids(self) -> FrozenSet[str]:
        return frozenset(self.entities)

    @property
    def event_ids(self) -> FrozenSet[str]:
        return frozenset(self.events)
