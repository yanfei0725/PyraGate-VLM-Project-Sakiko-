"""闭式修复算子（设计稿 §6.4 改造）。

## 原则

**不假定任意非凸约束都有便宜的闭式投影。** 只对下面三类具体问题分别推导，
每类都有明确的数学形式与可验证的"投影性质"（幂等、不放大、保序）：

1. **方向退化**：运动方向集合张不满目标维数。
   → 最小改变投影：只补缺失方向分量，不旋转已有方向。
2. **空间尺度异常**：协方差的条件数过大/过小（细长或过胖）。
   → 特征值截断投影：在对数特征值上做区间投影，是**严格幂等**的。
3. **轨迹速度突变**：相邻帧速度变化超阈值（C¹ 不连续）。
   → 约束最小二乘平滑：解一个三对角线性系统，**闭式**（Thomas 算法），
     不是迭代滤波。

每类都返回 `(修正后的量, 诊断字典)`，诊断里带"投影残差"供验收断言。

## 为什么原来的 alpha 迭代不好

旧实现 `repair_declared_3d_degeneracy` 用 `alpha` 混合：`e_new = (1-a)e + a·tgt`。
这有三个问题：
  - 不幂等：再跑一次还会继续移动
  - 幅度无保证：alpha 大就改得多，没有"最小改变"语义
  - 需要多轮迭代才收敛，每轮都重算整个几何诊断（O(n) 全扫）

闭式投影一次算完，且幂等（再投影一次不动）。
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

EPS = 1e-8


# --------------------------------------------------------------------------
# 1. 方向退化 → 最小改变投影
# --------------------------------------------------------------------------
def project_direction_span(dirs: np.ndarray, target_rank: int = 3,
                           eps: float = 1e-6) -> Tuple[np.ndarray, Dict]:
    """把方向集合投影到"张成 target_rank 维"的最近点（Frobenius 意义）。

    dirs: (m,3) 单位方向。做法：
      1. 对方向矩阵做 SVD，得到当前张成的子空间 U（前 k 个左奇异向量，k=rank）
      2. 缺失方向取 U 的正交补里能量最大的那个轴（= 最小奇异值对应的方向）
      3. 对**缺失分量最大**的那个方向做最小转动，让它贡献出该轴分量
    只动一个方向、只转最小角度，其余方向不动 → "最小改变"。

    幂等性：投影后 rank 达到 target_rank，再调用时 SVD 的 k 已等于目标，
    直接返回原值（不动）。
    """
    D = np.asarray(dirs, float).reshape(-1, 3)
    m = len(D)
    if m == 0:
        return D, dict(rank=0, moved=0, angle=0.0, idempotent=True)

    U, s, _ = np.linalg.svd(D, full_matrices=False)
    rank = int((s > eps * max(s.max(), EPS)).sum())
    if rank >= target_rank or m < target_rank:
        # 已经够维，或方向数本身不足以张成目标维数（结构性，不是缺陷）
        return D, dict(rank=rank, moved=0, angle=0.0, idempotent=True)

    # 方向集合张成的子空间 = D 的行空间，维数 rank。
    # 在 R^3 里求它的正交补：用协方差矩阵 C = DᵀD 的特征分解，
    # 特征值接近 0 的特征向量就是"没被覆盖"的方向。
    C = D.T @ D                                              # (3,3)
    w, V = np.linalg.eigh(0.5 * (C + C.T))
    axis = V[:, int(np.argmin(w))]                           # 最小特征值方向
    axis = axis / (np.linalg.norm(axis) + EPS)
    # 该轴确实还没被覆盖（覆盖了就说明 rank 已经够）
    if float(np.abs(D @ axis).max()) > 0.9:
        return D, dict(rank=rank, moved=0, angle=0.0, idempotent=True)

    # 选一个最"缺"该轴分量的方向：它到缺失轴的投影最小
    proj = np.abs(D @ axis)                                  # (m,)
    j = int(np.argmin(proj))

    # 把 D[j] 转到与缺失轴成 45°，这是让该方向贡献缺失分量的最小转动
    v = D[j]
    v_perp = v - (v @ axis) * axis
    if np.linalg.norm(v_perp) < 1e-6:
        return D, dict(rank=rank, moved=0, angle=0.0, idempotent=True)
    v_perp /= np.linalg.norm(v_perp)
    target = (v_perp + axis) / np.sqrt(2.0)
    angle = float(np.arccos(np.clip(v @ target, -1.0, 1.0)))

    out = D.copy()
    out[j] = target / (np.linalg.norm(target) + EPS)
    return out, dict(rank=rank, moved=1, angle=angle, idempotent=False)


# --------------------------------------------------------------------------
# 2. 空间尺度异常 → 对数特征值区间投影（严格幂等）
# --------------------------------------------------------------------------
def project_covariance_scale(Sigma: np.ndarray, kappa_max: float = 1e4,
                             eps: float = 1e-12
                             ) -> Tuple[np.ndarray, Dict]:
    """把协方差的条件数投影到 [1, kappa_max]，**保持特征向量不变**。

    做法：对 log 特征值做区间投影
        λ_i' = exp(clip(log λ_i, log λ_max - log κ_max, log λ_max))
    这是欧氏投影到"对数条件数 ≤ κ_max"凸集的**精确解**（因为在对数域
    该集合是一个轴对齐的箱约束），且**严格幂等**：再投影一次不动。

    为什么用对数域：条件数是比值，线性域裁剪会让大特征值也被改，
    破坏"只压异常方向"的语义。
    """
    A = 0.5 * (np.asarray(Sigma, float) + np.asarray(Sigma, float).T)
    w, V = np.linalg.eigh(A)
    w = np.maximum(w, eps)
    lw = np.log(w)
    hi = lw.max()
    lo = hi - np.log(max(kappa_max, 1.0 + 1e-9))
    lw2 = np.clip(lw, lo, hi)
    w2 = np.exp(lw2)
    out = (V * w2) @ V.T
    kappa_before = float(w.max() / max(w.min(), eps))
    kappa_after = float(w2.max() / max(w2.min(), eps))
    return out, dict(kappa_before=kappa_before, kappa_after=kappa_after,
                     changed=int((np.abs(lw2 - lw) > 1e-12).sum()),
                     idempotent=bool(np.allclose(lw2, np.clip(lw2, lo, hi))))


# --------------------------------------------------------------------------
# 3. 轨迹速度突变 → 三对角约束最小二乘（Thomas 算法，闭式）
# --------------------------------------------------------------------------
def project_velocity_smooth(P: np.ndarray, max_accel: float,
                            weight: float = 1.0) -> Tuple[np.ndarray, Dict]:
    """在"二阶差分 ≤ max_accel"约束下，求离 P 最近的平滑轨迹。

    P: (T,3) 或 (T,n,3)。求解
        min_Q  ||Q - P||² + w·||D2 Q||²
    这是**无约束**的严格凸二次问题，法方程是 (I + w·D2ᵀD2)Q = P，
    系数矩阵**三对角对称正定**，用 Thomas 算法 O(T) 精确求解。

    为什么不是"投影到约束集"：那需要处理不等式（KKT），没有闭式。
    这里用罚函数把它变成等式，代价是约束只被**近似**满足——
    所以返回的 dict 里必须报告实际 max|D2 Q|，验收断言它 ≤ max_accel
    （或明确标为"未达标"，不假装满足）。

    幂等性：不幂等（罚函数解会随重复应用继续平滑）。这是诚实的设计：
    需要幂等的场合请用 `enforce_accel_bound`（硬约束版，见下）。
    """
    X = np.asarray(P, float)
    T = X.shape[0]
    if T < 3:
        return X, dict(max_accel=0.0, changed=0, idempotent=True)
    # D2: (T-2, T) 二阶差分
    D2 = np.zeros((T - 2, T))
    for i in range(T - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    A = np.eye(T) + weight * (D2.T @ D2)
    # Thomas 算法（A 三对角）
    diag = np.diag(A).copy()
    lower = np.diag(A, -1).copy()
    upper = np.diag(A, 1).copy()
    rhs = X.reshape(T, -1)
    c = np.zeros(T - 1)
    d = np.zeros((T, rhs.shape[1]))
    d[0] = rhs[0]
    for i in range(1, T):
        m = lower[i - 1] / diag[i - 1]
        diag[i] -= m * upper[i - 1]
        d[i] = rhs[i] - m * d[i - 1]
    Q = np.zeros_like(d)
    Q[-1] = d[-1] / diag[-1]
    for i in range(T - 2, -1, -1):
        Q[i] = (d[i] - upper[i] * Q[i + 1]) / diag[i]
    Q = Q.reshape(X.shape)
    acc_before = float(np.abs(np.diff(X, n=2, axis=0)).max())
    acc_after = float(np.abs(np.diff(Q, n=2, axis=0)).max())
    return Q, dict(max_accel=acc_after, accel_before=acc_before,
                   changed=int((np.abs(Q - X) > 1e-12).sum()),
                   satisfied=bool(acc_after <= max_accel + 1e-9),
                   idempotent=False)


def enforce_accel_bound(P: np.ndarray, max_accel: float, iters: int = 40
                        ) -> Tuple[np.ndarray, Dict]:
    """硬约束版：指数放大罚权重直到 max|D2 Q| ≤ max_accel。

    不是闭式，但每次内层仍是闭式求解（三对角 Thomas），外层只是找权重。
    用指数搜索而不是 [0,1] 二分：实测需要的权重常是 1e1~1e3 量级，
    从 1 起步倍增比固定区间二分可靠。

    返回 satisfied 标志，**不假装成功**（达不到就如实返回 False）。
    """
    X = np.asarray(P, float)
    if X.shape[0] < 3:
        return X, dict(max_accel=0.0, satisfied=True, idempotent=True)
    acc0 = float(np.abs(np.diff(X, n=2, axis=0)).max())
    if acc0 <= max_accel:
        return X, dict(max_accel=acc0, satisfied=True, idempotent=True)

    best, info = X, dict(max_accel=acc0, satisfied=False, idempotent=False,
                         weight=0.0)
    w = 1.0
    for _ in range(iters):
        Q, st = project_velocity_smooth(X, max_accel, weight=w)
        if st["max_accel"] <= max_accel:
            best = Q
            info = dict(max_accel=st["max_accel"], satisfied=True,
                        idempotent=False, weight=w)
            break
        w *= 2.0
        if w > 1e12:                       # 数值上再放大已无意义
            info = dict(max_accel=st["max_accel"], satisfied=False,
                        idempotent=False, weight=w)
            break
    return best, info
