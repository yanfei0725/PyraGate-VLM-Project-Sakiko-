"""HX2 · StateDelta：只携带变化的 (snapshot, eid, field, value)。

设计约束（契约 §3.2 / §3.3）：
  * 一个 StateDelta 描述**一处**变化，不做全量覆盖。
  * 合法 snapshot 只有 observed / predicted / target / generated 四态。
  * 与 HX1 ``ueir.types.StateDelta`` 的字段形状完全一致（snapshot/eid/field/value），
    因此 HX1 Compiler 产出的 StateDelta 可以直接交给 HX2 WorldState.commit。
  * 纯 stdlib，无 import 副作用，不依赖生产树。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "SNAPSHOTS",
    "GENERATED_SNAPSHOT",
    "ENTITY_FIELDS",
    "DELTA_ACTIONS",
    "StateDelta",
    "StateDeltaBatch",
    "iter_deltas",
    "diff_entity_state",
    "make_attr_deltas",
]

# 四态顺序固定，generated 排最后（契约 §3.1：第三套缺 generated）。
SNAPSHOTS: Tuple[str, ...] = ("observed", "predicted", "target", "generated")
GENERATED_SNAPSHOT: str = "generated"

# EntityState 的可直接寻址字段；其余 field 落入 attrs 字典。
ENTITY_FIELDS: Tuple[str, ...] = (
    "pos", "rot", "vel", "visible", "confidence", "attrs",
)

# set=赋值 / merge=字典合并 / replace=整字段替换 / add|remove=关系集合操作。
DELTA_ACTIONS: Tuple[str, ...] = ("set", "merge", "replace", "add", "remove")


@dataclass
class StateDelta:
    """单个变化项。字段即契约中唯一允许的四个键 + action。"""

    snapshot: str
    eid: str
    field: str = "value"
    value: Any = None
    action: str = "set"

    def __post_init__(self) -> None:
        self.snapshot = str(self.snapshot)
        if self.snapshot not in SNAPSHOTS:
            raise ValueError(f"非法 snapshot: {self.snapshot!r}，应为 {SNAPSHOTS}")
        self.eid = str(self.eid)
        self.field = str(self.field)
        self.action = str(self.action)
        if self.action not in DELTA_ACTIONS:
            raise ValueError(f"非法 action: {self.action!r}，应为 {DELTA_ACTIONS}")

    @property
    def key(self) -> Tuple[str, str, str]:
        """去重键 (snapshot, eid, field)。"""
        return (self.snapshot, self.eid, self.field)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "snapshot": self.snapshot,
            "eid": self.eid,
            "field": self.field,
            "value": self.value,
            "action": self.action,
        }


@dataclass
class StateDeltaBatch:
    """一组变化项。仅用于把多个 Core 输出打包，不改变单项结构。"""

    deltas: List[StateDelta] = field(default_factory=list)

    def add(self, delta: StateDelta) -> "StateDeltaBatch":
        self.deltas.append(delta)
        return self

    def extend(self, deltas: Iterable[StateDelta]) -> "StateDeltaBatch":
        self.deltas.extend(deltas)
        return self

    def __iter__(self) -> Iterator[StateDelta]:
        return iter(self.deltas)

    def __len__(self) -> int:
        return len(self.deltas)


def iter_deltas(delta: Any) -> Iterator[StateDelta]:
    """接受单个 StateDelta、StateDeltaBatch 或 StateDelta 可迭代对象。"""
    if isinstance(delta, StateDelta):
        yield delta
        return
    if isinstance(delta, StateDeltaBatch):
        yield from delta.deltas
        return
    if delta is None:
        return
    for item in delta:
        if not isinstance(item, StateDelta):
            raise TypeError(f"commit 只接受 StateDelta，收到 {type(item).__name__}")
        yield item


def _entity_fields(obj: Any) -> Dict[str, Any]:
    """从 dataclass 或 Mapping 提取实体字段（duck typing，不依赖生产类）。"""
    if isinstance(obj, Mapping):
        return {k: obj[k] for k in ENTITY_FIELDS if k in obj}
    out: Dict[str, Any] = {}
    for k in ENTITY_FIELDS:
        if hasattr(obj, k):
            out[k] = getattr(obj, k)
    return out


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except Exception:  # torch.Tensor 等无法直接 bool 比较时退化为保守判定
        return a is b


def diff_entity_state(
    old: Any,
    new: Any,
    snapshot: str,
    eid: str,
    *,
    compare_attrs: bool = True,
) -> List[StateDelta]:
    """逐字段比较两个实体，返回**只含差异字段**的 delta 列表。

    ``old`` 为 None 时表示新建实体，此时仍只输出 new 中存在的字段，
    不把整份状态当作 delta 广播。
    """
    old_fields = _entity_fields(old) if old is not None else {}
    new_fields = _entity_fields(new)
    out: List[StateDelta] = []
    for k, v in new_fields.items():
        if k == "attrs" and not compare_attrs:
            continue
        if k not in old_fields or not _same(old_fields[k], v):
            out.append(StateDelta(snapshot=snapshot, eid=eid, field=k, value=v))
    return out


def make_attr_deltas(
    eid: str,
    attrs: Mapping[str, Any],
    snapshot: str,
    *,
    skip_keys: Optional[Sequence[str]] = None,
) -> List[StateDelta]:
    """把属性字典拆成逐键 delta（只输出传入的键，不含实体其它字段）。"""
    skip = set(skip_keys or ())
    return [
        StateDelta(snapshot=snapshot, eid=eid, field=str(k), value=v)
        for k, v in attrs.items() if str(k) not in skip
    ]
