"""Causal RasterTile Worklist + Causal Halo（docx §7.1-7.3）。

纯 Python 标准库。复用现有 raster_tile_x.TileBinner/TileWorkItem 的数据契约
（duck-typed import，无 torch 依赖），只增加因果字段与调度决策，不改原文件。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

from causal_graph import CausalSceneGraph
from causal_score import (InfluenceWeights, SkipPolicy, ScheduleWeights,
                          causal_influence_score, schedule_region,
                          TileScheduleDecision)


@dataclass
class CausalTileItem:
    """docx §7.1：Tile 不再只是空间单元。"""
    tile_id: int
    frame_range: Tuple[int, int]
    spatial_bounds: Tuple[int, int, int, int]      # y0,y1,x0,x1（归一化）
    halo_spatial: Tuple[int, int, int, int]
    halo_causal: Tuple[int, int, int, int]         # 因果影响区域（可与空间不相邻）
    object_ids: List[str] = field(default_factory=list)
    event_ids: List[str] = field(default_factory=list)
    causal_dependencies: List[str] = field(default_factory=list)
    semantic_importance: float = 0.0
    causal_importance: float = 0.0
    uncertainty: float = 0.0
    decision: TileScheduleDecision | None = None


def _node_tiles(node: Any, grid: Tuple[int, int, int]) -> List[Tuple[int, int, int, int]]:
    """把归一化 bbox 投影到 (T,H,W) 网格上的离散 tile 索引范围。"""
    T, H, W = (int(x) for x in grid)
    x1, y1, x2, y2 = node.region
    y0i, y1i = int(y1 * H), max(int(y1 * H) + 1, int(y2 * H))
    x0i, x1i = int(x1 * W), max(int(x1 * W) + 1, int(x2 * W))
    t0, t1 = int(node.time_range[0] * T), max(int(node.time_range[0] * T) + 1,
                                              int(node.time_range[1] * T))
    return [(min(T - 1, t0), max(0, min(H - 1, y0i)), max(0, min(W - 1, x0i)),
             min(H - 1, y1i), min(W - 1, x1i))]


def _bbox_union(regions: Sequence[Tuple[float, float, float, float]]
                ) -> Tuple[float, float, float, float]:
    if not regions:
        return (0.0, 0.0, 1.0, 1.0)
    return (min(r[0] for r in regions), min(r[1] for r in regions),
            max(r[2] for r in regions), max(r[3] for r in regions))


def build_causal_worklist(csg: CausalSceneGraph,
                          grid: Tuple[int, int, int] = (4, 7, 12),
                          sigma: float = 1.0,
                          iw: InfluenceWeights = InfluenceWeights(),
                          sw: ScheduleWeights = ScheduleWeights(),
                          sp: SkipPolicy = SkipPolicy(),
                          ) -> List[CausalTileItem]:
    """从 CausalSceneGraph 构造带因果属性的 worklist。

    grid 默认 (4,7,12)：与 S 链 7x12 / R 链 14x24 的粗尺度对齐（这里用粗网格做
    只读诊断，不分配 GPU 张量）。每个有 region 的节点映射为一个 tile 项；
    下游物理因果后继的 region 并入 Causal Halo（docx §7.3）。
    """
    T, H, W = (int(x) for x in grid)
    items: List[CausalTileItem] = []
    tid = 0
    for node in csg.nodes:
        if node.role in ("relation", "event"):
            continue  # 关系/事件没有独立空间区域，作为依赖挂在对象上
        proj = _node_tiles(node, (T, H, W))[0]
        t0, y0, x0, y1, x1 = proj
        ds = csg.downstream(node.node_id, direct_only=True)
        halo_regions = [csg.get(d).region for d, _, _ in ds
                        if csg.get(d) is not None]
        halo_causal = _bbox_union(halo_regions) if halo_regions else node.region
        infl = causal_influence_score(csg, node.node_id, iw)

        # 简化残差/时间变化：用不确定性作代理（只读诊断，无模型残差可用）
        dec = schedule_region(csg, node.node_id, sigma=sigma,
                              residual=node.uncertainty,
                              temporal_change=min(1.0, node.uncertainty * 2),
                              skip_streak=0, iw=iw, sw=sw, sp=sp)

        items.append(CausalTileItem(
            tile_id=tid,
            frame_range=(int(node.time_range[0] * T),
                         max(int(node.time_range[0] * T) + 1,
                             int(node.time_range[1] * T))),
            spatial_bounds=(y0 / H, y1 / H, x0 / W, x1 / W),
            halo_spatial=node.region,
            halo_causal=halo_causal,
            object_ids=[node.node_id] if node.role == "object" else [],
            event_ids=[],
            causal_dependencies=[d for d, _, _ in ds],
            semantic_importance=node.semantic_importance,
            causal_importance=infl.total,
            uncertainty=node.uncertainty,
            decision=dec,
        ))
        tid += 1
    return items


def apply_skip_policy(items: Sequence[CausalTileItem],
                      csg: CausalSceneGraph) -> Dict[str, Any]:
    """反事实验证（docx §3.4）：逐个假设跳过 tile，检查是否切断关键因果链。

    返回每个 tile 的"跳过安全性"评估——这是只读诊断的核心输出之一。
    """
    result: Dict[str, Any] = {"safe_to_skip": [], "unsafe_to_skip": [], "details": []}
    for it in items:
        if not it.object_ids:
            continue
        nid = it.object_ids[0]
        ds_phys = set(csg.downstream(nid, direct_only=True))
        # 若该节点是任何因果边的唯一源，且其下游含高语义重要性对象，则不安全
        unsafe = any((csg.get(d) is not None
                      and csg.get(d).semantic_importance >= 0.7)
                     for d in ds_phys)
        detail = {
            "tile_id": it.tile_id, "node_id": nid,
            "decision": it.decision.action if it.decision else "unknown",
            "downstream": sorted(ds_phys),
            "unsafe": unsafe,
            "reason": ("跳过后会切断到高语义重要性对象的因果链" if unsafe
                       else "下游无高语义关键对象，理论上可跳过"),
        }
        result["details"].append(detail)
        (result["unsafe_to_skip"] if unsafe else result["safe_to_skip"]).append(nid)
    return result


__all__ = ["CausalTileItem", "build_causal_worklist", "apply_skip_policy"]
