"""HX3 · Unified Memory & Backward Scheduler（设计文档 §4.2，J-04 的正确形态）。

四策略按「子图」判定（不是按层号）：

  Preserve       保存完整必要状态，反向直接用（重算昂贵且状态小）。
  Reconstruct    只存输出 + 少量元数据，反向可逆重建输入。
                 硬约束：仅 fp32 + 子图可逆 + 数值稳定；BF16 下**禁用**。
  Rematerialize  存检查点，反向重算必要子图（不可逆但重算便宜；默认策略）。
  Compress       压缩激活，解压后反向（大激活、低精度容忍）。

硬约束（实测支撑，见设计文档 §4.2）：
  * BF16 下 L=50 层可逆重建累积误差 0.31（fp32 仅 6e-6），故 Reconstruct
    在 BF16 训练中必须禁用——这是写死的策略降级，不提供开关。
  * 默认策略应为 Rematerialize，不是全可逆。
  * 防嵌套重算：外层 block 已 checkpoint（Rematerialize/Reconstruct）时，
    内层不再独立 checkpoint，降级为 Preserve。

调度入口：schedule_backward(graph, policy_table) -> BackwardPlan。
纯 torch/stdlib，import 无副作用，默认不接入生产链路。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

__all__ = [
    "Strategy",
    "ALL_STRATEGIES",
    "CHECKPOINT_STRATEGIES",
    "DEFAULT_STRATEGY",
    "SAVE_ACTIONS",
    "BACKWARD_ACTIONS",
    "StrategyDecision",
    "BackwardPlan",
    "schedule_backward",
    "describe_plan",
    "__version__",
]

__version__ = "1.0.0-hx3-backward"


class Strategy:
    """四种显存/反向策略的字符串常量（与 NormMode 风格一致）。"""

    PRESERVE = "Preserve"
    RECONSTRUCT = "Reconstruct"
    REMATERIALIZE = "Rematerialize"
    COMPRESS = "Compress"


ALL_STRATEGIES: Tuple[str, ...] = (
    Strategy.PRESERVE,
    Strategy.RECONSTRUCT,
    Strategy.REMATERIALIZE,
    Strategy.COMPRESS,
)

# 会引入检查点边界（反向需要重算）的策略——防嵌套判定针对它们。
CHECKPOINT_STRATEGIES = frozenset((Strategy.RECONSTRUCT, Strategy.REMATERIALIZE))

# §4.2：默认策略是 Rematerialize，不是全可逆。
DEFAULT_STRATEGY: str = Strategy.REMATERIALIZE

# 各策略「保存什么 / 反向做什么」的语义标注，供执行层消费。
SAVE_ACTIONS: Dict[str, Tuple[str, ...]] = {
    Strategy.PRESERVE: ("necessary_state",),
    Strategy.RECONSTRUCT: ("output", "reconstruction_metadata"),
    Strategy.REMATERIALIZE: ("checkpoint",),
    Strategy.COMPRESS: ("compressed_activation",),
}
BACKWARD_ACTIONS: Dict[str, str] = {
    Strategy.PRESERVE: "use_saved_state",
    Strategy.RECONSTRUCT: "reconstruct_input_then_backward",
    Strategy.REMATERIALIZE: "recompute_subgraph_then_backward",
    Strategy.COMPRESS: "decompress_then_backward",
}


@dataclass(frozen=True)
class StrategyDecision:
    """单个子图的最终策略决定。

    requested 是策略表原始请求；strategy 是经过硬约束/防嵌套裁决后的结果。
    degraded=True 表示发生过降级（BF16 禁用 Reconstruct 或防嵌套）。
    """

    subgraph_id: str
    strategy: str
    requested: str = DEFAULT_STRATEGY
    reason: str = ""
    degraded: bool = False
    save: Tuple[str, ...] = ()
    backward_action: str = ""
    checkpointed: bool = False
    parent: Optional[str] = None


@dataclass
class BackwardPlan:
    """schedule_backward 的返回值：全部子图的决定 + 父先子后的解析顺序。"""

    decisions: Dict[str, StrategyDecision] = field(default_factory=dict)
    order: Tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.decisions)

    def __iter__(self):
        return iter(self.decisions.values())

    def __getitem__(self, subgraph_id: str) -> StrategyDecision:
        return self.decisions[str(subgraph_id)]

    def __contains__(self, subgraph_id: object) -> bool:
        return str(subgraph_id) in self.decisions

    def strategy_for(self, subgraph_id: str) -> str:
        return self.decisions[str(subgraph_id)].strategy

    def is_checkpointed(self, subgraph_id: str) -> bool:
        return self.decisions[str(subgraph_id)].checkpointed

    def as_dict(self) -> Dict[str, str]:
        """返回 {subgraph_id: strategy}，便于日志/断言。"""
        return {sid: d.strategy for sid, d in self.decisions.items()}


# ---------------------------------------------------------------------------
# 图 / 规格归一化
# ---------------------------------------------------------------------------
def _get(spec: Any, names: Tuple[str, ...], default: Any = None) -> Any:
    """同时兼容 dict 规格与带属性的对象规格。"""
    for name in names:
        if isinstance(spec, Mapping) and name in spec:
            return spec[name]
        if hasattr(spec, name):
            return getattr(spec, name)
    return default


def _normalize_graph(graph: Any) -> "OrderedDict[str, Any]":
    """把多种 graph 形态规范成 OrderedDict[subgraph_id, spec]。"""
    subgraphs: Any = None
    if isinstance(graph, Mapping):
        for key in ("subgraphs", "nodes"):
            if key in graph and isinstance(graph[key], (Mapping, list, tuple)):
                subgraphs = graph[key]
                break
        if subgraphs is None:
            subgraphs = graph
    elif hasattr(graph, "subgraphs"):
        subgraphs = graph.subgraphs
    elif hasattr(graph, "nodes"):
        subgraphs = graph.nodes
    elif isinstance(graph, (list, tuple)):
        subgraphs = graph

    if subgraphs is None:
        raise TypeError("graph 必须是 subgraph_id->spec 的映射，或含 subgraphs/nodes 的对象")

    out: "OrderedDict[str, Any]" = OrderedDict()
    if isinstance(subgraphs, Mapping):
        pairs = subgraphs.items()
    else:
        pairs = (
            (
                _get(spec, ("id", "subgraph_id", "name"), "subgraph_%d" % i),
                spec,
            )
            for i, spec in enumerate(subgraphs)
        )
    for sid, spec in pairs:
        sid = str(sid)
        if not isinstance(spec, Mapping) and not hasattr(spec, "__dict__"):
            spec = {}
        out[sid] = spec
    return out


def _parent_of(spec: Any) -> Optional[str]:
    parent = _get(spec, ("parent", "parent_id", "outer", "container"), None)
    return None if parent is None else str(parent)


def _precision_of(spec: Any) -> str:
    """归一化精度标签；未声明时按 fp32（高精度）处理。"""
    raw = _get(spec, ("dtype", "precision", "amp_dtype", "compute_dtype"), None)
    if raw is None:
        return "fp32"
    if isinstance(raw, torch.dtype):
        if raw == torch.bfloat16:
            return "bf16"
        if raw == torch.float16:
            return "fp16"
        if raw == torch.float32:
            return "fp32"
        if raw == torch.float64:
            return "fp64"
        return "unknown"
    text = str(raw).lower().replace("-", "").replace("_", "")
    if "bfloat16" in text or "bf16" in text:
        return "bf16"
    if "float16" in text or "fp16" in text or "half" in text:
        return "fp16"
    if "float64" in text or "fp64" in text or "double" in text:
        return "fp64"
    if "float32" in text or "fp32" in text:
        return "fp32"
    return text


def _is_bf16(spec: Any) -> bool:
    """判定 BF16 训练；显式 is_bf16/bf16 标记优先于 dtype。"""
    flag = _get(spec, ("is_bf16", "bf16"), None)
    if flag is not None:
        return bool(flag)
    return _precision_of(spec) == "bf16"


def _is_fp32(spec: Any) -> bool:
    return _precision_of(spec) in ("fp32", "fp64")


def _is_reversible(spec: Any) -> bool:
    return bool(_get(spec, ("reversible", "is_reversible"), False))


def _is_stable(spec: Any) -> bool:
    return bool(_get(spec, ("numerically_stable", "stable"), True))


def _externally_checkpointed(spec: Any) -> bool:
    return bool(
        _get(spec, ("checkpointed", "external_checkpoint", "is_checkpointed"), False)
    )


def _validate_strategy(value: Any) -> str:
    if value is None:
        return DEFAULT_STRATEGY
    text = str(value)
    for candidate in ALL_STRATEGIES:
        if text.lower() == candidate.lower():
            return candidate
    raise ValueError(f"未知 backward 策略 {value!r}，可选 {ALL_STRATEGIES}")


def _topo_order(subgraphs: Mapping) -> list:
    """父先子后的稳定顺序；有环时安全跳过回边。"""
    order: list = []
    visited = set()

    def visit(sid: str, stack: set) -> None:
        if sid in visited or sid in stack or sid not in subgraphs:
            return
        stack.add(sid)
        parent = _parent_of(subgraphs[sid])
        if parent is not None:
            visit(parent, stack)
        stack.discard(sid)
        visited.add(sid)
        order.append(sid)

    for sid in subgraphs:
        visit(sid, set())
    return order


def _checkpointed_ancestor(
    sid: str,
    subgraphs: Mapping,
    decisions: Mapping,
) -> Optional[str]:
    """向上查找首个已 checkpoint 的祖先（含其自身被外部 checkpoint 的情况）。"""
    current = _parent_of(subgraphs[sid])
    seen = set()
    while current is not None and current in subgraphs and current not in seen:
        seen.add(current)
        decision = decisions.get(current)
        if (decision is not None and decision.checkpointed) or _externally_checkpointed(
            subgraphs[current]
        ):
            return current
        current = _parent_of(subgraphs[current])
    return None


def _resolve_strategy(
    sid: str,
    spec: Any,
    requested: str,
    subgraphs: Mapping,
    decisions: Mapping,
) -> Tuple[str, str, bool]:
    """依次施加 Reconstruct 硬约束与防嵌套降级，返回 (策略, 原因, 是否降级)。"""
    strategy = requested
    reason = "按策略表选择"
    degraded = False

    # 硬约束：Reconstruct 仅允许 fp32 + 可逆 + 数值稳定；BF16 无条件禁用。
    if strategy == Strategy.RECONSTRUCT:
        if _is_bf16(spec):
            strategy, reason, degraded = (
                DEFAULT_STRATEGY,
                "BF16 禁用 Reconstruct，回退 Rematerialize",
                True,
            )
        elif not _is_fp32(spec):
            strategy, reason, degraded = (
                DEFAULT_STRATEGY,
                "非 fp32 禁用 Reconstruct，回退 Rematerialize",
                True,
            )
        elif not _is_reversible(spec):
            strategy, reason, degraded = (
                DEFAULT_STRATEGY,
                "子图不可逆，Reconstruct 回退 Rematerialize",
                True,
            )
        elif not _is_stable(spec):
            strategy, reason, degraded = (
                DEFAULT_STRATEGY,
                "数值不稳定，Reconstruct 回退 Rematerialize",
                True,
            )

    # 防嵌套：祖先已 checkpoint 或本子图已被外部 checkpoint 时不再独立 checkpoint。
    if strategy in CHECKPOINT_STRATEGIES:
        ancestor = _checkpointed_ancestor(sid, subgraphs, decisions)
        if ancestor is not None:
            strategy, reason, degraded = (
                Strategy.PRESERVE,
                "外层 block %s 已 checkpoint，内层降级 Preserve 避免嵌套重算" % ancestor,
                True,
            )
        elif _externally_checkpointed(spec):
            strategy, reason, degraded = (
                Strategy.PRESERVE,
                "外部已 checkpoint，内层降级 Preserve 避免嵌套重算",
                True,
            )

    return strategy, reason, degraded


def schedule_backward(graph: Any, policy_table: Any = None) -> BackwardPlan:
    """为图中每个子图选择显存策略并产出 BackwardPlan。

    Args:
        graph: subgraph_id -> spec 的映射（或含 subgraphs/nodes 的对象 / spec 列表）。
               spec 可声明：parent, dtype/precision, is_bf16, reversible,
               numerically_stable, checkpointed 等属性。
        policy_table: subgraph_id -> 策略字符串；缺省子图用 DEFAULT_STRATEGY。

    Returns:
        BackwardPlan：每个子图的 StrategyDecision（含降级原因），父先子后顺序。
    """
    subgraphs = _normalize_graph(graph)

    policy: Dict[str, str] = {}
    if isinstance(policy_table, Mapping):
        policy = {str(k): str(v) for k, v in policy_table.items()}
    elif policy_table is not None and hasattr(policy_table, "get"):
        for sid in subgraphs:
            policy[sid] = str(policy_table.get(sid, DEFAULT_STRATEGY))

    decisions: "OrderedDict[str, StrategyDecision]" = OrderedDict()
    order = _topo_order(subgraphs)
    for sid in order:
        spec = subgraphs[sid]
        requested = _validate_strategy(policy.get(sid, DEFAULT_STRATEGY))
        strategy, reason, degraded = _resolve_strategy(
            sid, spec, requested, subgraphs, decisions
        )
        decisions[sid] = StrategyDecision(
            subgraph_id=sid,
            strategy=strategy,
            requested=requested,
            reason=reason,
            degraded=degraded,
            save=SAVE_ACTIONS[strategy],
            backward_action=BACKWARD_ACTIONS[strategy],
            checkpointed=strategy in CHECKPOINT_STRATEGIES,
            parent=_parent_of(spec),
        )
    return BackwardPlan(decisions=decisions, order=tuple(order))


def describe_plan(plan: BackwardPlan) -> str:
    """生成人类可读的策略摘要（仅字符串，无副作用）。"""
    lines = ["BackwardPlan (%d subgraphs):" % len(plan)]
    for sid in plan.order:
        decision = plan.decisions[sid]
        lines.append(
            "  %-16s %-14s (requested=%s%s)"
            % (
                sid,
                decision.strategy,
                decision.requested,
                " | %s" % decision.reason if decision.degraded else "",
            )
        )
    return "\n".join(lines)
