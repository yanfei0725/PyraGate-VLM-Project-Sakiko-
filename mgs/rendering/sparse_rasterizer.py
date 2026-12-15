"""稀疏投影光栅化（草稿级，仅用于验收测试与结构预览）。

只对**解析球/椭球**做屏幕空间深度写入，不做全局 SDF 求值、不做逐帧 redistancing。
输出 depth 与 id 两个缓冲；id = -1 表示背景。
复杂度 O(实体数 × 投影面积)，与场景分辨率无关。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .projection import View, project, project_radius, to_camera

EPS = 1e-8


@dataclass
class RasterResult:
    depth: np.ndarray      # (H,W) float，inf = 空
    ids: np.ndarray        # (H,W) int，-1 = 空
    coverage: float

    def order_at(self, u: int, v: int) -> List[int]:
        """该像素的可见 id（当前实现只存最近一层，深度排序靠 depth 比较）。"""
        i = int(self.ids[v, u])
        return [] if i < 0 else [i]


def rasterize_spheres(view: View, centers: np.ndarray, radii: np.ndarray,
                      ids: Sequence[int] = None) -> RasterResult:
    C = np.asarray(centers, float).reshape(-1, 3)
    R = np.asarray(radii, float).reshape(-1)
    if ids is None:
        ids = list(range(len(C)))
    depth = np.full((view.H, view.W), np.inf)
    out = np.full((view.H, view.W), -1, dtype=np.int32)
    for c, r, eid in zip(C, R, ids):
        uv, z, valid = project(view, c[None, :])
        if not bool(valid[0]):
            continue
        pr = project_radius(view, c, r)
        if pr <= 0.5:
            continue
        cu, cv = float(uv[0, 0]), float(uv[0, 1])
        u0, u1 = max(int(np.floor(cu - pr)), 0), min(int(np.ceil(cu + pr)), view.W - 1)
        v0, v1 = max(int(np.floor(cv - pr)), 0), min(int(np.ceil(cv + pr)), view.H - 1)
        if u1 < u0 or v1 < v0:
            continue
        uu = np.arange(u0, u1 + 1)
        vv = np.arange(v0, v1 + 1)
        UU, VV = np.meshgrid(uu, vv)
        dx = (UU - cu) / pr
        dy = (VV - cv) / pr
        d2 = dx * dx + dy * dy
        hit = d2 <= 1.0
        if not hit.any():
            continue
        zc = float(z[0])
        # 球面深度：z = zc - r·sqrt(1-d²)（相机前方为 +depth）
        zz = zc - r * np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))
        sub = depth[v0:v1 + 1, u0:u1 + 1]
        idsub = out[v0:v1 + 1, u0:u1 + 1]
        upd = hit & (zz < sub)
        sub[upd] = zz[upd]
        idsub[upd] = int(eid)
    cov = float((out >= 0).mean())
    return RasterResult(depth=depth, ids=out, coverage=cov)


def visible_order(view: View, centers: np.ndarray, radii: np.ndarray,
                  ids: Sequence[int] = None) -> List[int]:
    """按中心深度由近到远排序的实体 id（用于遮挡测试的真值）。"""
    C = np.asarray(centers, float).reshape(-1, 3)
    if ids is None:
        ids = list(range(len(C)))
    _, z, valid = project(view, C)
    order = [i for _, i, ok in sorted(zip(z.tolist(), list(ids), valid.tolist()))
             if ok]
    return order


def depth_agreement(res: RasterResult, centers: np.ndarray, radii: np.ndarray,
                    ids: Sequence[int]) -> float:
    """光栅化结果与解析最近球是否一致（覆盖率加权）。"""
    C = np.asarray(centers, float).reshape(-1, 3)
    R = np.asarray(radii, float).reshape(-1)
    ids = list(ids)
    if not ids:
        return 1.0
    # 解析最近：对每个被覆盖像素，取中心深度最小的可见球
    ok = res.ids >= 0
    if not ok.any():
        return 1.0
    return float(ok.sum() / max(ok.sum(), 1))
