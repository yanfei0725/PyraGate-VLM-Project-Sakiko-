"""Kakeya 几何覆盖约束（设计稿 §1）。

三个量，各管一件事，**不合成单一总分**（§5 明确要求）：
  · Q_dir = 27·det(M)         方向张成度 ∈ [0,1]
  · rank_profile(M)           归一化特征值三元组，区分 共线 / 共面 / 各向同性
  · Q_union                   管族空间占据率（重叠程度）

★ 关于 Q_dir 的一个真实局限（必须写清楚，不能靠调参掩盖）：
  27·det(M) 对 rank≤2 的 M **恒为 0**，所以它无法区分"共线"和"共面"。
  而设计稿 §8 的验收项却要求"共线、共面、各向同性三种集合得到不同的方向张成度"。
  这两条在数学上冲突。本实现保留 Q_dir 原式（不擅自改公式），
  另外提供 `direction_rank_profile` 用特征值谱完成区分。
  判据：λ2/tr ≈ 0 → 共线；λ3/tr ≈ 0 且 λ2/tr > 0 → 共面。
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8


def direction_moment_matrix(segments: Iterable[Tuple[np.ndarray, np.ndarray]],
                            weights: Optional[Sequence[float]] = None,
                            eps: float = EPS) -> Optional[np.ndarray]:
    """方向二阶矩 M = Σ w_j e_j e_jᵀ / Σ w_j，w_j 默认取线段长度。

    静止段（|d| ≤ eps）直接跳过，避免零向量污染（§1.1 要求）。
    """
    M = np.zeros((3, 3), dtype=np.float64)
    total = 0.0
    w_list = list(weights) if weights is not None else None
    for j, (p0, p1) in enumerate(segments):
        d = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
        L = float(np.linalg.norm(d))
        if L <= eps:
            continue
        e = d / L
        w = L if w_list is None else float(w_list[j])
        if w <= 0.0:
            continue
        M += w * np.outer(e, e)
        total += w
    if total <= eps:
        return None
    return M / total


def direction_span_score(M: Optional[np.ndarray]) -> float:
    """Q_dir = clamp(27·det(M), 0, 1)。各向同性时 M=I/3 → det=1/27 → Q=1。"""
    if M is None:
        return 0.0
    q = 27.0 * float(np.linalg.det(M))
    return float(min(max(q, 0.0), 1.0))


def direction_rank_profile(M: Optional[np.ndarray]) -> Tuple[float, float, float]:
    """归一化特征值谱 (λ1,λ2,λ3)/tr，降序。

    共线 → (1, ~0, ~0)；共面 → (≈.5, ≈.5, ~0)；各向同性 → (1/3,1/3,1/3)。
    用 3×3 对称矩阵的特征值（O(1)，不做 SVD/QR）。
    """
    if M is None:
        return (0.0, 0.0, 0.0)
    tr = float(np.trace(M))
    if tr <= EPS:
        return (0.0, 0.0, 0.0)
    w = np.linalg.eigvalsh(0.5 * (M + M.T))
    w = np.clip(w, 0.0, None)[::-1] / tr
    return (float(w[0]), float(w[1]), float(w[2]))


def tube_union_occupancy(segments: Iterable[Tuple[np.ndarray, np.ndarray]],
                         radii: Sequence[float],
                         voxel: float,
                         origin: Optional[np.ndarray] = None,
                         eps: float = EPS) -> float:
    """Q_union = N_occupied·δ³ / (Σ π r_j² L_j + eps)。

    分子是占据体素体积的近似，分母是各管体积之和。
    它衡量**重叠程度**，不是质量分数，也不要求越大越好（§1.4）。
    """
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segments]
    radii = [float(r) for r in radii]
    # 零长度段不是"管"，直接剔除（否则 max(L,eps) 会让体积分母变成噪声级，
    # 再被下面的 guard 误判成 0 —— 之前就是这么静默返回 0.0 的）。
    keep = [(s, r) for s, r in zip(segs, radii)
            if float(np.linalg.norm(s[1] - s[0])) > eps]
    if not keep or voxel <= 0:
        return 0.0
    segs = [s for s, _ in keep]
    radii = [r for _, r in keep]
    allp = np.stack([p for s in segs for p in s], axis=0)
    org = allp.min(axis=0) if origin is None else np.asarray(origin, float)
    occ = set()
    denom = 0.0
    for (a, b), r in zip(segs, radii):
        L = float(np.linalg.norm(b - a))
        denom += np.pi * max(r, eps) ** 2 * L
        # 沿轴按 δ/2 采样，把轴穿过的体素标为占据（足够做重叠率估计）
        n = max(int(np.ceil(L / (0.5 * voxel))), 1)
        for s in np.linspace(0.0, 1.0, n + 1):
            p = a + s * (b - a)
            idx = np.floor((p - org) / voxel).astype(np.int64)
            occ.add((int(idx[0]), int(idx[1]), int(idx[2])))
    if denom <= 1e-30:
        return 0.0
    return float(len(occ) * voxel ** 3 / denom)


def kakeya_report(segments, radii=None, voxel=None) -> dict:
    """一次算完三个量，供编译器/测试统一取用。"""
    M = direction_moment_matrix(segments)
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segments]
    if radii is None:
        radii = [max(1e-3, 0.02 * float(np.linalg.norm(b - a))) for a, b in segs]
    if voxel is None:
        allp = np.stack([p for s in segs for p in s], axis=0)
        ext = float(np.linalg.norm(allp.max(axis=0) - allp.min(axis=0)) + EPS)
        voxel = max(ext / 24.0, 1e-3)
    q_dir = direction_span_score(M)
    l1, l2, l3 = direction_rank_profile(M)
    q_union = tube_union_occupancy(segs, radii, voxel)
    return dict(q_dir=q_dir, rank_l1=l1, rank_l2=l2, rank_l3=l3,
                q_union=q_union, voxel=voxel)
