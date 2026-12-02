"""Phase B：Causal Halo 完整实现（docx §7.3）。

空间 halo（局部相邻 tile，随感受野扩展）与因果 halo（下游物理因果后继的 region，
可与空间不相邻，必须纳入 recompute 范围）分开建模。纯 Python 标准库，
复用 causal_graph / causal_worklist 的数据结构，不 import torch、不进主干。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from causal_graph import CausalSceneGraph

BBox = Tuple[float, float, float, float]  # x1,y1,x2,y2 归一化


@dataclass
class HaloRegion:
    tile_id: int
    spatial_bbox: BBox
    causal_bbox: BBox
    source_nodes: List[str] = field(default_factory=list)
    causal_sources: List[str] = field(default_factory=list)
    depth: int = 0

    def union_bbox(self) -> BBox:
        a, b = self.spatial_bbox, self.causal_bbox
        return (min(a[0], b[0]), min(a[1], b[1]),
                max(a[2], b[2]), max(a[3], b[3]))


def _union(regions: Sequence[BBox]) -> BBox:
    if not regions:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(r[0] for r in regions), min(r[1] for r in regions),
            max(r[2] for r in regions), max(r[3] for r in regions))


def compute_causal_halo(csg: CausalSceneGraph, item,
                        grid: Tuple[int, int, int] = (4, 7, 12),
                        max_depth: int = 2) -> HaloRegion:
    """从 CausalTileItem 出发，沿直接因果边 BFS 收集下游 region 并入 causal_bbox。

    空间 halo = 自身 region 扩展 1 个 tile（归一化 1/H, 1/W）；
    因果 halo = 下游物理因果后继 region 的并集（可跨空间不相邻区域）。
    """
    T, H, W = (int(x) for x in grid)
    base = getattr(item, "halo_spatial", (0.0, 0.0, 1.0, 1.0))
    dx, dy = 1.0 / max(1, W), 1.0 / max(1, H)
    spatial = (max(0.0, base[0] - dx), max(0.0, base[1] - dy),
               min(1.0, base[2] + dx), min(1.0, base[3] + dy))

    oid = (getattr(item, "object_ids", None) or [None])[0]
    sources: List[str] = []
    causal_regions: List[BBox] = []
    max_d = 0
    if oid and csg.has_node(oid):
        seen: Set[str] = {oid}
        frontier = [oid]
        for depth in range(1, max(1, max_depth) + 1):
            nxt: List[str] = []
            for cur in frontier:
                for e in csg.successors(cur):
                    if not e.is_direct_causal():
                        continue
                    d = e.dst_id
                    if d in seen:
                        continue
                    seen.add(d)
                    nxt.append(d)
                    sources.append(d)
                    max_d = max(max_d, depth)
                    node = csg.get(d)
                    if node is not None:
                        causal_regions.append(node.region)
            if not nxt:
                break
            frontier = nxt
    causal = _union(causal_regions) if causal_regions else base
    return HaloRegion(
        tile_id=getattr(item, "tile_id", -1),
        spatial_bbox=spatial, causal_bbox=causal,
        source_nodes=[oid] if oid else [],
        causal_sources=sources, depth=max_d,
    )


def halo_iou(a: HaloRegion, b: HaloRegion, use_union: bool = True) -> float:
    """两个 halo 的重叠率（IoU）。use_union=True 用 spatial∪causal 总区域。"""
    ra = a.union_bbox() if use_union else a.causal_bbox
    rb = b.union_bbox() if use_union else b.causal_bbox
    ix1, iy1 = max(ra[0], rb[0]), max(ra[1], rb[1])
    ix2, iy2 = min(ra[2], rb[2]), min(ra[3], rb[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ra[2] - ra[0]) * max(0.0, ra[3] - ra[1])
    area_b = max(0.0, rb[2] - rb[0]) * max(0.0, rb[3] - rb[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def halos_overlap_batch(halos: Sequence[HaloRegion], threshold: float = 0.3
                        ) -> Dict[int, List[int]]:
    """返回每个 halo 与哪些其他 halo 重叠超阈值（用于 tile 分组/去重）。"""
    out: Dict[int, List[int]] = {}
    for i, h in enumerate(halos):
        peers = []
        for j, k in enumerate(halos):
            if i == j:
                continue
            if halo_iou(h, k) >= threshold:
                peers.append(k.tile_id)
        out[h.tile_id] = peers
    return out


__all__ = ["BBox", "HaloRegion", "compute_causal_halo", "halo_iou",
           "halos_overlap_batch"]
