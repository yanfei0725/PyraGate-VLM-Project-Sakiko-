"""Phase B：反事实跳过验证 + 离线双路径对比（docx §3.4 / §13）。

纯 Python 标准库，只读离线估算：假设跳过 L2/L3 决策的 tile，检查是否切断到
高语义重要性对象的因果链。计算量用 tile 数 × 每级系数估算（L0=1/L1=0.5/
L2=0.1/L3=0.0），**不是真实 GPU 计时**——docstring 明确诚实标注。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Set

from causal_graph import CausalSceneGraph
from causal_score import causal_influence_score


@dataclass
class CounterfactualResult:
    node_id: str
    action: str
    downstream_broken: List[str] = field(default_factory=list)
    semantic_loss_proxy: float = 0.0
    safe: bool = True
    reason: str = ""


def counterfactual_skip_test(csg: CausalSceneGraph, items: Sequence
                             ) -> List[CounterfactualResult]:
    """对每个降级的 tile，假设跳过，评估因果链破坏与语义损失代理。"""
    results: List[CounterfactualResult] = []
    for it in items:
        dec = getattr(it, "decision", None)
        action = getattr(dec, "action", "full") if dec is not None else "full"
        if action not in ("cached", "skip", "partial"):
            continue
        oids = getattr(it, "object_ids", []) or []
        if not oids:
            continue
        nid = oids[0]
        # downstream 返回 (node_id, depth, relation_type) 三元组，取 [0]
        ds = {x[0] for x in csg.downstream(nid, direct_only=True)}
        broken = sorted(d for d in ds
                        if csg.get(d) is not None
                        and csg.get(d).semantic_importance >= 0.7)
        infl = causal_influence_score(csg, nid)
        proxy = round(infl.total * (len(broken) / max(1, len(ds)))
                      if ds else infl.total * 0.1, 6)
        safe = len(broken) == 0
        results.append(CounterfactualResult(
            node_id=nid, action=action, downstream_broken=broken,
            semantic_loss_proxy=proxy, safe=safe,
            reason=("跳过后切断到高语义对象: " + ",".join(broken)) if not safe
                   else "下游无高语义关键对象，理论上可跳过",
        ))
    return results


@dataclass
class PathComparison:
    """离线四条路径计算量估算（相对 ops），非真实延迟。"""
    full_ops: float
    cached_ops: float
    partial_ops: float
    skip_ops: float
    saved_ops_pct: float
    quality_risk: int
    n_tiles: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "full_ops": self.full_ops, "cached_ops": self.cached_ops,
            "partial_ops": self.partial_ops, "skip_ops": self.skip_ops,
            "saved_ops_pct": self.saved_ops_pct,
            "quality_risk": self.quality_risk, "n_tiles": self.n_tiles,
            "note": "离线 tile 数×系数估算，不是 GPU 实测延迟/吞吐",
        }


_LEVEL_COST = {"full": 1.0, "partial": 0.5, "cached": 0.1, "skip": 0.0}


def compare_execution_paths(csg: CausalSceneGraph, items: Sequence
                            ) -> PathComparison:
    """按当前决策估算四条路径的 ops，并统计反事实不安全跳过数。"""
    full = cached = partial = skip = 0.0
    n = 0
    for it in items:
        if not getattr(it, "object_ids", None):
            continue
        n += 1
        dec = getattr(it, "decision", None)
        action = getattr(dec, "action", "full") if dec is not None else "full"
        full += 1.0
        cached += _LEVEL_COST["cached"]
        partial += _LEVEL_COST["partial"]
        skip += _LEVEL_COST["skip"]
        # 记录实际决策下的 ops 不直接用于四路径，四路径是"全用某策略"的对照
    cf = counterfactual_skip_test(csg, items)
    risk = sum(1 for r in cf if not r.safe)
    base = full if full else 1.0
    return PathComparison(
        full_ops=round(full, 3), cached_ops=round(cached, 3),
        partial_ops=round(partial, 3), skip_ops=round(skip, 3),
        saved_ops_pct=round((base - cached) / base * 100, 1),
        quality_risk=risk, n_tiles=n,
    )


__all__ = ["CounterfactualResult", "counterfactual_skip_test",
           "PathComparison", "compare_execution_paths"]
