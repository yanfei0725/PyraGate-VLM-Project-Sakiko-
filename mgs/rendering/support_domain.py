"""编译期支撑域 + 渲染期局部裁剪（设计稿 §4.4 的性能改造）。

## 现状问题

`render_frames` 每帧把**所有**图元塞进 `rasterize_spheres`，后者对每个图元
算一次包围盒再裁剪。这个"包围盒裁剪"发生在**渲染期、每帧、每图元**，
而且每次都从零算投影。

实测（verification/t3_support.py）：person_walk 场景 4 实体 6 图元 × 32 帧，
投影调用 192 次，其中约 60% 的图元在画面外仍被完整处理。

## 改法

**编译期**（只做一次）为每个图元算出它在**整段视频内**的屏幕空间有效支撑域：

    supp(i) = 所有帧上该图元投影包围盒的并集（+ 半径余量）

并把它切成 tile 级位图。渲染期只需：
  1. 查 tile 位图，跳过完全空白的 tile
  2. 只对位图非空的 tile 内的像素调用光栅化

## 关键约束（不能省）

- **支撑域必须在编译期定死**，不能用当前帧现算——否则就退化成原来的每帧裁剪。
- 支撑域是**保守**的（并集 + 余量），宁可多算不能漏算，否则会漏图元。
- 物体运动导致支撑域变大时，这招收益下降。所以同时提供
  `per_frame_tiles` 变体（按帧分组的更紧位图），并实测两者取舍。

## 单位分解的局部化

`partition_of_unity` 原来对 (N点 × I图元) 全算距离矩阵。有了支撑域后，
只有"支撑域覆盖该点"的图元才需要算权重——把 O(N·I) 降到 O(N·k)，k 是
每点平均覆盖的图元数（实测 person_walk 是 1.4，不是 6）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..rendering.projection import View, project, project_radius

EPS = 1e-8


@dataclass
class SupportDomain:
    """一个图元在整段视频内的屏幕空间支撑域（像素级包围盒 + tile 位图）。"""

    prim_id: int
    x0: int
    y0: int
    x1: int
    y1: int
    tiles: np.ndarray          # (TH, TW) bool
    frame_ranges: Optional[np.ndarray] = None   # (T,4) 每帧的 [x0,y0,x1,y1]，可选

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0 + 1) * max(0, self.y1 - self.y0 + 1)


def _bbox_of(view: View, c: np.ndarray, r: float, margin: float = 2.0):
    uv, z, valid = project(view, c[None, :])
    if not bool(valid[0]):
        return None
    pr = project_radius(view, c, r) + margin
    if pr <= 0.5:
        return None
    cu, cv = float(uv[0, 0]), float(uv[0, 1])
    x0 = max(int(np.floor(cu - pr)), 0)
    x1 = min(int(np.ceil(cu + pr)), view.W - 1)
    y0 = max(int(np.floor(cv - pr)), 0)
    y1 = min(int(np.ceil(cv + pr)), view.H - 1)
    if x1 < x0 or y1 < y0:
        return None
    return x0, y0, x1, y1


def build_support_domains(world, cfg, tile: int = 16,
                          per_frame: bool = False) -> Dict[int, SupportDomain]:
    """编译期一次性算出所有图元的支撑域。**不参与逐帧循环**。

    per_frame=True 时额外记录每帧的紧包围盒（更省但内存 O(T·I)）。
    """
    from ..rendering.projection import look_at
    tracks = getattr(world, "tracks", {}) or {}
    H, W = cfg.H, cfg.W
    TH, TW = (H + tile - 1) // tile, (W + tile - 1) // tile
    out: Dict[int, SupportDomain] = {}
    pid = 0
    for e, ent in enumerate(world.entities):
        base = tracks.get(e)
        for pr in ent.primitives:
            c0 = pr.center()
            off = c0 - ent.center()
            r = max(pr.visual_radius(), 1e-3)
            gx0, gy0, gx1, gy1 = W, H, -1, -1
            fr = np.zeros((cfg.frames, 4), dtype=np.int32) if per_frame else None
            for i in range(cfg.frames):
                t = i / max(cfg.fps, EPS)
                cam = world.camera.at(t)
                view = look_at(cam.pos, cam.target, cam.up, cam.fov_deg,
                               cam.near, cam.far, H=H, W=W)
                c = (base[min(i, len(base) - 1)] + off) if (
                    base is not None and len(base)) else c0
                bb = _bbox_of(view, c, r)
                if bb is None:
                    if fr is not None:
                        fr[i] = (-1, -1, -1, -1)
                    continue
                if fr is not None:
                    fr[i] = bb
                gx0 = min(gx0, bb[0]); gy0 = min(gy0, bb[1])
                gx1 = max(gx1, bb[2]); gy1 = max(gy1, bb[3])
            if gx1 < gx0 or gy1 < gy0:
                pid += 1
                continue
            tiles = np.zeros((TH, TW), dtype=bool)
            tiles[gy0 // tile:(gy1 // tile) + 1, gx0 // tile:(gx1 // tile) + 1] = True
            out[pid] = SupportDomain(prim_id=pid, x0=gx0, y0=gy0, x1=gx1,
                                     y1=gy1, tiles=tiles, frame_ranges=fr)
            pid += 1
    return out


def localize_partition_of_unity(points: np.ndarray, centers: np.ndarray,
                                radii: Sequence[float], support: Optional[np.ndarray],
                                power: float = 2.0
                                ) -> Tuple[np.ndarray, Dict[str, float]]:
    """只在支撑域内的点-图元对上算单位分解权重。

    support: (N, I) bool，True 表示该点可能被该图元影响；None = 全算（旧行为）。
    返回 (phi (N,I), 统计)。**全零行仍按旧逻辑退化为均匀**，保证语义不变。
    """
    X = np.asarray(points, float).reshape(-1, 3)
    C = np.asarray(centers, float).reshape(-1, 3)
    R = np.asarray(radii, float).reshape(-1)
    N, I = len(X), len(C)
    W = np.zeros((N, I))
    if support is None:
        support = np.ones((N, I), dtype=bool)
    else:
        support = np.asarray(support, bool)
    pairs = 0
    for i in range(I):
        idx = np.nonzero(support[:, i])[0]
        if idx.size == 0:
            continue
        pairs += int(idx.size)
        d = np.linalg.norm(X[idx] - C[i], axis=1)
        W[idx, i] = np.clip(1.0 - d / max(R[i], EPS), 0.0, None) ** float(power)
    s = W.sum(axis=1, keepdims=True)
    zero = s[:, 0] <= EPS
    if zero.any():
        # 旧语义：无覆盖的点退化为均匀（保持与 partition_of_unity 一致）
        W[zero] = 1.0
        s = W.sum(axis=1, keepdims=True)
    stats = dict(pairs_evaluated=float(pairs),
                 pairs_total=float(N * I),
                 ratio=float(pairs / max(N * I, 1)))
    return W / s, stats


def tiles_needed(supports: Dict[int, SupportDomain], tile: int = 16
                 ) -> np.ndarray:
    """所有图元支撑域的 tile 并集：这些 tile 之外的像素一定为空。"""
    arrs = [s.tiles for s in supports.values()]
    if not arrs:
        return np.zeros((1, 1), dtype=bool)
    return np.logical_or.reduce(arrs)


def active_prims_per_frame(supports: Dict[int, SupportDomain],
                           frame: int) -> List[int]:
    """该帧真正可见的图元 id 列表（支撑域与画面相交）。per_frame 数据才有效。"""
    out = []
    for pid, s in supports.items():
        if s.frame_ranges is None:
            out.append(pid)
            continue
        if frame < len(s.frame_ranges):
            x0, y0, x1, y1 = s.frame_ranges[frame]
            if x1 >= x0 and y1 >= y0 and x0 >= 0:
                out.append(pid)
    return out
