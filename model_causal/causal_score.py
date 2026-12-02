"""Causal Influence Score + 四级计算决策（docx §2.3 / §3.1 / §3.3）。

纯 Python 标准库，不 import torch，不进主干前向。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from causal_graph import CausalSceneGraph, CausalEdge


@dataclass
class InfluenceWeights:
    """docx §2.3: I_i = w1*I_direct + w2*I_downstream + w3*I_temporal
                        + w4*I_semantic + w5*I_uncertainty
    """
    w_direct: float = 0.30
    w_downstream: float = 0.25
    w_temporal: float = 0.20
    w_semantic: float = 0.15
    w_uncertainty: float = 0.10


@dataclass
class InfluenceResult:
    node_id: str
    i_direct: float
    i_downstream: float
    i_temporal: float
    i_semantic: float
    i_uncertainty: float
    total: float
    n_downstream_physical: int


def causal_influence_score(csg: CausalSceneGraph, node_id: str,
                           weights: InfluenceWeights = InfluenceWeights(),
                           max_depth: int = 8) -> InfluenceResult:
    """计算单节点因果影响分数。各分量归一到 [0,1]。"""
    node = csg.get(node_id)
    if node is None:
        raise KeyError(f"节点不存在: {node_id}")

    out_edges = csg.successors(node_id)
    # I_direct：直接因果边数（按强度加权），饱和于 4 条
    direct_raw = sum(e.strength * e.confidence for e in out_edges
                     if e.is_direct_causal())
    i_direct = min(1.0, direct_raw / 4.0)

    # I_downstream：物理因果后继闭包规模，饱和于 6 个
    ds_phys = csg.downstream(node_id, max_depth=max_depth, direct_only=True)
    i_downstream = min(1.0, len(ds_phys) / 6.0)

    # I_temporal：受影响帧跨度（归一化到 32 帧）与是否跨事件
    frames = set()
    for e in out_edges:
        a, b = e.affected_frames
        frames.update(range(int(a), int(b) + 1))
    i_temporal = min(1.0, len(frames) / 32.0) if frames else 0.0

    # I_semantic / I_uncertainty：直接取节点字段
    i_semantic = node.semantic_importance
    i_uncertainty = node.uncertainty

    total = (weights.w_direct * i_direct
             + weights.w_downstream * i_downstream
             + weights.w_temporal * i_temporal
             + weights.w_semantic * i_semantic
             + weights.w_uncertainty * i_uncertainty)

    return InfluenceResult(
        node_id=node_id, i_direct=i_direct, i_downstream=i_downstream,
        i_temporal=i_temporal, i_semantic=i_semantic,
        i_uncertainty=i_uncertainty, total=round(total, 6),
        n_downstream_physical=len(ds_phys),
    )


def influence_table(csg: CausalSceneGraph,
                    weights: InfluenceWeights = InfluenceWeights()
                    ) -> Dict[str, InfluenceResult]:
    return {n.node_id: causal_influence_score(csg, n.node_id, weights)
            for n in csg.nodes}


# ---------------------------------------------------------------------------
# docx §3.1：五维调度 S_i = f(σ, R_i, U_i, C_i, T_i, M_i)
# ---------------------------------------------------------------------------
@dataclass
class ScheduleWeights:
    w_sigma: float = 0.15      # 当前噪声等级
    w_residual: float = 0.20   # R_i 局部预测残差
    w_uncertainty: float = 0.20  # U_i
    w_causal: float = 0.25     # C_i 因果影响（来自 I_i）
    w_temporal: float = 0.10   # T_i 时间状态变化
    w_semantic: float = 0.10   # M_i 语义重要性


@dataclass
class TileScheduleDecision:
    """单个 Tile/区域的四级计算决策，附可解释理由（docx 要求"为什么能跳过"）。"""
    node_id: str
    sigma: float
    priority: float
    level: str                 # L0/L1/L2/L3
    action: str                # full/partial/cached/skip
    reason: str
    affected_downstream: List[str]
    force_refresh: bool = False


# docx §3.3 四级策略
LEVEL_ACTION = {
    "L0": "full",
    "L1": "partial",
    "L2": "cached",
    "L3": "skip",
}


def schedule_priority(sigma: float, residual: float, uncertainty: float,
                      causal_influence: float, temporal_change: float,
                      semantic_importance: float,
                      weights: ScheduleWeights = ScheduleWeights()) -> float:
    """S_i，全部输入归一到 [0,1]。"""
    s = (weights.w_sigma * min(1.0, max(0.0, sigma))
         + weights.w_residual * min(1.0, max(0.0, residual))
         + weights.w_uncertainty * min(1.0, max(0.0, uncertainty))
         + weights.w_causal * min(1.0, max(0.0, causal_influence))
         + weights.w_temporal * min(1.0, max(0.0, temporal_change))
         + weights.w_semantic * min(1.0, max(0.0, semantic_importance)))
    return round(s, 6)


@dataclass
class SkipPolicy:
    """docx §3.3：L3 不应成为默认；必须设最大跳过间隔并强制刷新。"""
    l0_threshold: float = 0.72
    l1_threshold: float = 0.50
    l2_threshold: float = 0.28
    max_skip_interval: int = 3          # 连续跳过超过 3 次强制 L0
    high_causal_floor: float = 0.60     # 高因果影响 object 不得降到 L2/L3
    high_uncertainty_floor: float = 0.70  # 高不确定性必须 L0


def decide_level(priority: float, causal: float, uncertainty: float,
                 skip_streak: int, policy: SkipPolicy = SkipPolicy()
                 ) -> Tuple[str, str, bool]:
    """返回 (level, reason, force_refresh)。

    关键正确性约束（docx §3.1/3.3）：
    - 高因果影响对象不能被跳过（"静止的杯子可能是下一事件的因果对象"）
    - 高不确定性必须完整计算
    - 跳过有上限，超限强制刷新（防止小误差积累）
    """
    if uncertainty >= policy.high_uncertainty_floor:
        return "L0", "高不确定性 -> 必须完整计算", False
    if causal >= policy.high_causal_floor:
        return "L0", "高因果影响 -> 不得降级/跳过", False
    if skip_streak >= policy.max_skip_interval:
        return "L0", f"连续跳过 {skip_streak} 次达上限 -> 强制刷新", True
    if priority >= policy.l0_threshold:
        return "L0", "综合优先级高", False
    if priority >= policy.l1_threshold:
        return "L1", "中等优先级 -> 部分计算", False
    if priority >= policy.l2_threshold:
        return "L2", "低优先级且上游稳定 -> 缓存复用", False
    return "L3", "依赖未变、因果影响低 -> 安全跳过", False


def schedule_region(csg: CausalSceneGraph, node_id: str, sigma: float,
                    residual: float, temporal_change: float,
                    skip_streak: int = 0,
                    iw: InfluenceWeights = InfluenceWeights(),
                    sw: ScheduleWeights = ScheduleWeights(),
                    sp: SkipPolicy = SkipPolicy(),
                    ) -> TileScheduleDecision:
    """对一个语义区域做完整五维调度决策（含反事实用到的下游清单）。"""
    node = csg.get(node_id)
    if node is None:
        raise KeyError(f"节点不存在: {node_id}")
    infl = causal_influence_score(csg, node_id, iw)
    prio = schedule_priority(
        sigma=sigma, residual=residual, uncertainty=node.uncertainty,
        causal_influence=infl.total, temporal_change=temporal_change,
        semantic_importance=node.semantic_importance, weights=sw,
    )
    level, reason, force = decide_level(
        prio, causal=infl.total, uncertainty=node.uncertainty,
        skip_streak=skip_streak, policy=sp,
    )
    ds = csg.downstream(node_id, direct_only=True)
    return TileScheduleDecision(
        node_id=node_id, sigma=sigma, priority=prio, level=level,
        action=LEVEL_ACTION[level], reason=reason,
        affected_downstream=[x[0] for x in ds], force_refresh=force,
    )


__all__ = [
    "InfluenceWeights", "InfluenceResult", "causal_influence_score",
    "influence_table", "ScheduleWeights", "TileScheduleDecision",
    "SkipPolicy", "LEVEL_ACTION", "schedule_priority", "decide_level",
    "schedule_region",
]
