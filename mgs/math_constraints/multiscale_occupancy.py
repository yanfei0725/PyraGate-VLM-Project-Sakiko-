"""多尺度空间覆盖 / 有限尺度有效维数（设计稿 §1.2）。

★ 刻意不用严格 Box Dimension。原因（§1 原文）：只要 δ>0，每条管都有正体积，
有限条管的并集严格 Box Dimension 就是 3，区分不出"一条细管"和"真正三维分散的管族"。
这里用有限尺度覆盖增长率：
    d_eff(r_a, r_b) = (log N(r_a) - log N(r_b)) / log(r_b / r_a)
这是估计量，不是 Hausdorff 维数，也不是严格 Box Dimension。
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8


def _voxel_keys(points: np.ndarray, r: float, origin: np.ndarray) -> set:
    idx = np.floor((points - origin) / r).astype(np.int64)
    return set(map(tuple, idx.tolist()))


def occupancy_counts(segments: Iterable[Tuple[np.ndarray, np.ndarray]],
                     deltas: Sequence[float],
                     origin: Optional[np.ndarray] = None,
                     samples_per_delta: int = 64) -> Dict[float, int]:
    """N(r) = 边长 r 的非空体素数。复用轨迹节点连线，不重新采样轨迹。"""
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segments]
    if not segs:
        return {float(r): 0 for r in deltas}
    allp = np.stack([p for s in segs for p in s], axis=0)
    org = allp.min(axis=0) if origin is None else np.asarray(origin, float)
    out: Dict[float, int] = {}
    for r in deltas:
        r = float(r)
        if r <= 0:
            continue
        pts = []
        for a, b in segs:
            L = float(np.linalg.norm(b - a))
            n = max(int(np.ceil(L / (0.25 * r))), 1)
            n = min(n, samples_per_delta)
            s = np.linspace(0.0, 1.0, n + 1)[:, None]
            pts.append(a[None, :] + s * (b - a)[None, :])
        P = np.concatenate(pts, axis=0)
        out[r] = len(_voxel_keys(P, r, org))
    return out


def effective_dimension(N: Dict[float, int],
                        pairs: Optional[Sequence[Tuple[float, float]]] = None
                        ) -> Dict[str, float]:
    """对相邻尺度算 d_eff，并给出整体斜率（log N vs log 1/r 的最小二乘）。"""
    rs = sorted(N.keys())
    if len(rs) < 2:
        return {"d_eff": 0.0, "d_eff_pairs": {}, "slope": 0.0}
    if pairs is None:
        pairs = list(zip(rs[:-1], rs[1:]))
    per: Dict[str, float] = {}
    for ra, rb in pairs:
        Na, Nb = N.get(ra, 0), N.get(rb, 0)
        if Na <= 0 or Nb <= 0 or rb <= ra:
            per[f"{ra:g}->{rb:g}"] = 0.0
            continue
        per[f"{ra:g}->{rb:g}"] = float(
            (np.log(Na) - np.log(Nb)) / np.log(rb / ra))
    # 整体斜率：log N = -d·log r + c
    x = np.log(np.asarray(rs, dtype=np.float64))
    y = np.log(np.asarray([max(N[r], 1) for r in rs], dtype=np.float64))
    if len(rs) >= 2 and np.ptp(x) > EPS:
        slope = float(-np.polyfit(x, y, 1)[0])
    else:
        slope = 0.0
    mid = per.get(f"{rs[0]:g}->{rs[1]:g}", 0.0)
    return {"d_eff": mid, "d_eff_pairs": per, "slope": slope}


def multiscale_report(segments, delta0: Optional[float] = None,
                      levels: int = 4) -> Dict[str, float]:
    """默认尺度 r_a = 2^a · δ（§1.2 的 r0..r3 = δ,2δ,4δ,8δ）。"""
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segments]
    if not segs:
        return {"d_eff": 0.0, "slope": 0.0}
    allp = np.stack([p for s in segs for p in s], axis=0)
    ext = float(np.linalg.norm(allp.max(axis=0) - allp.min(axis=0)) + EPS)
    if delta0 is None:
        delta0 = max(ext / 48.0, 1e-3)
    deltas = [delta0 * (2 ** a) for a in range(levels)]
    N = occupancy_counts(segs, deltas)
    rep = effective_dimension(N)
    rep["N"] = N
    return rep
