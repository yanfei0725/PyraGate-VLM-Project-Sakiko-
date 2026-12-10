"""HX3 · Core 统一契约（阶段1 §2.2）。

契约（每个核心对外只暴露三样）：
  state_in   : 类型化状态视图，只引用 WorldState / UEIR，不复制状态值。
  compute()  : 核心计算，返回 (张量, 状态增量)；绝不直接写全局状态。
  state_out  : 校验并打包 StateDelta，由 WorldState 单点提交、版本 +1。

关键约束：**核心不持有状态**。state_in 只在单次 compute 调用期间作为参数传递，
不挂到 self 上；默认核心为恒等起步（不改输出、不产生增量）。

纯 torch/stdlib，import 无副作用，默认不接入任何生产链路。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import torch
from torch import nn

# HX2 是唯一世界状态 / StateDelta 的事实来源；独立取出本包时退化为同形状本地定义。
try:
    from ..world.delta import StateDelta, StateDeltaBatch, iter_deltas
except ImportError:  # pragma: no cover - 仅当 world 包不可用时生效
    from dataclasses import dataclass as _dataclass

    @_dataclass
    class StateDelta:  # type: ignore[no-redef]
        snapshot: str
        eid: str
        field: str = "value"
        value: Any = None
        action: str = "set"

    @_dataclass
    class StateDeltaBatch:  # type: ignore[no-redef]
        deltas: List[StateDelta] = field(default_factory=list)

        def add(self, delta: StateDelta) -> "StateDeltaBatch":
            self.deltas.append(delta)
            return self

        def __iter__(self):
            return iter(self.deltas)

        def __len__(self) -> int:
            return len(self.deltas)

    def iter_deltas(delta: Any):  # type: ignore[no-redef]
        if isinstance(delta, StateDelta):
            yield delta
        elif isinstance(delta, StateDeltaBatch):
            yield from delta.deltas
        elif delta is None:
            return
        else:
            yield from delta


__all__ = [
    "StateDelta",
    "StateDeltaBatch",
    "iter_deltas",
    "StateView",
    "as_state_view",
    "ComputeResult",
    "Core",
    "commit_state_delta",
]


@dataclass(frozen=True)
class StateView:
    """只读类型化状态视图：持有 source 引用与版本，不复制任何状态值。"""

    source: Any = None
    snapshot: str = "observed"
    version: int = 0

    def get(self, eid: str, field_name: str = "value", default: Any = None) -> Any:
        """从 WorldState / Mapping / duck 对象读取单个实体字段。"""
        src = self.source
        if src is None:
            return default
        if isinstance(src, Mapping):
            entity = src.get(eid, default)
            if entity is default:
                return default
            if isinstance(entity, Mapping):
                return entity.get(field_name, default)
            return getattr(entity, field_name, default)
        for name in ("get_state", "get_entity"):
            fn = getattr(src, name, None)
            if callable(fn):
                try:
                    return fn(eid, field_name)
                except TypeError:
                    try:
                        return fn(eid)
                    except Exception:
                        break
        entities = getattr(src, "entities", None)
        if callable(entities):
            try:
                entity = entities(eid)
            except Exception:
                entity = None
            if isinstance(entity, Mapping):
                return entity.get(field_name, default)
            if entity is not None:
                return getattr(entity, field_name, default)
        return default

    def entity_ids(self) -> Tuple[Any, ...]:
        src = self.source
        if src is None:
            return ()
        if isinstance(src, Mapping):
            return tuple(src.keys())
        ids = getattr(src, "entity_ids", None)
        if callable(ids):
            try:
                return tuple(ids())
            except Exception:
                return ()
        return ()


def as_state_view(
    view: Any,
    *,
    snapshot: Optional[str] = None,
    version: Optional[int] = None,
) -> StateView:
    """把 WorldState / UEIR / Mapping 规范成 StateView（纯函数，不缓存）。"""
    if isinstance(view, StateView):
        if snapshot is None and version is None:
            return view
        return StateView(
            source=view.source,
            snapshot=view.snapshot if snapshot is None else snapshot,
            version=view.version if version is None else version,
        )
    return StateView(
        source=view,
        snapshot="observed" if snapshot is None else snapshot,
        version=0 if version is None else version,
    )


@dataclass
class ComputeResult:
    """compute() 的统一返回值：张量 + 待提交增量 + 只读元信息。"""

    tensor: Optional[torch.Tensor] = None
    state_delta: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state_delta is None:
            self.state_delta = StateDeltaBatch()

    def state_out(self) -> Any:
        return self.state_delta


class Core(nn.Module):
    """所有计算核心的基类。

    - 不持有状态：state_in() 返回一次性视图，compute() 显式接收它。
    - 不写全局状态：state_out() 只返回增量。
    - 默认恒等起步：base.compute() 原样返回输入、增量为空。
    """

    core_id: str = "C0"
    responsibility: str = "未指定职责的抽象核心"
    default_enabled: bool = False

    def __init__(self, *, enabled: Optional[bool] = None) -> None:
        super().__init__()
        self.enabled = self.default_enabled if enabled is None else bool(enabled)

    def state_in(
        self,
        view: Any,
        *,
        snapshot: Optional[str] = None,
        version: Optional[int] = None,
    ) -> StateView:
        """规范状态视图；不把 view 存到 self（核心不持有状态）。"""
        return as_state_view(view, snapshot=snapshot, version=version)

    def compute(
        self,
        x: torch.Tensor,
        *,
        state_in: Any = None,
        **kwargs: Any,
    ) -> ComputeResult:
        """默认实现：恒等映射 + 空增量。子类覆写但不接任何老前向。"""
        self.state_in(state_in)  # 校验即可，不保存
        return ComputeResult(tensor=x, state_delta=self.state_out())

    def state_out(self, deltas: Any = None) -> StateDeltaBatch:
        """校验并打包增量；提交权归 WorldState，本方法绝不 commit。"""
        if deltas is None:
            return StateDeltaBatch()
        if isinstance(deltas, StateDeltaBatch):
            return deltas
        batch = StateDeltaBatch()
        for delta in iter_deltas(deltas):
            batch.add(delta)
        return batch

    def forward(
        self,
        x: torch.Tensor,
        *,
        state_in: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """便捷前向：只取张量；梯度路径与 compute() 完全一致。"""
        return self.compute(x, state_in=state_in, **kwargs).tensor

    def zero_init(self) -> "Core":
        """把所有参数归零，用于「接入不改老输出」的硬保证。"""
        with torch.no_grad():
            for param in self.parameters():
                param.zero_()
        return self


def commit_state_delta(world_state: Any, deltas: Any) -> Any:
    """唯一的提交入口：由 WorldState 应用增量并推进 version。

    核心自身永不调用它；只有编排层（executor / UEIR compile）可以调用。
    返回提交后的 world_state.version（若对象提供该字段）。
    """
    commit = getattr(world_state, "commit", None)
    if not callable(commit):
        raise TypeError("world_state 必须提供 commit(delta) 方法")
    batch = deltas if isinstance(deltas, StateDeltaBatch) else _pack(deltas)
    commit(batch)
    return getattr(world_state, "version", None)


def _pack(deltas: Any) -> StateDeltaBatch:
    batch = StateDeltaBatch()
    for delta in iter_deltas(deltas):
        batch.add(delta)
    return batch
