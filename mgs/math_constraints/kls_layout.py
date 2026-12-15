"""KLS 布局约束（设计稿 §2）：把"构图切割"升级为控制分布的条件数管理。

三个量：
  · Q_spread = det(Σ) / (tr(Σ)/3)³   归一化协方差体积（**不是** KLS 常数，不是质量分数）
  · κ_scene  = λmax / (λmin + ε)     各向异性
  · 主平面 H_c: n·(x-μ) = c           n = 主轴，c = 投影加权中位数

★ 与 Kakeya 的 M 是**两个不同对象**（§2.1 明确）：M 描述运动方向张成，
  Σ 描述空间控制点分布，不能互相替代。

★ Q_spread 同样对 rank≤2 的 Σ 恒为 0，区分不了 1D/2D 布局 —— 所以同时给
  `covariance_rank_profile`（归一化特征值谱）。合法二维场景**不得**被强行拉伸
  （§2.3 的"桌面静物"反例），repair 只看 expected_dimension==3。
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8


def weighted_covariance(points: np.ndarray, weights: Optional[np.ndarray] = None,
                        eps: float = EPS) -> Tuple[np.ndarray, np.ndarray]:
    """Σ = Σ w_i (x_i-μ)(x_i-μ)ᵀ / (Σ w_i + ε)。"""
    X = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if weights is None:
        w = np.ones(len(X), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
    sw = float(w.sum()) + eps
    mu = (w[:, None] * X).sum(axis=0) / sw
    D = X - mu[None, :]
    Sigma = (w[:, None] * D).T @ D / sw
    return Sigma, mu


def regularize(Sigma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.asarray(Sigma, float) + eps * np.eye(3)


def normalized_cov_volume(Sigma: np.ndarray, eps: float = EPS) -> float:
    """Q_spread = det Σ / (tr Σ / 3)³。各向同性 → 1；退化 → 0。"""
    S = np.asarray(Sigma, float)
    tr = float(np.trace(S))
    if tr <= eps:
        return 0.0
    return float(max(np.linalg.det(S), 0.0) / ((tr / 3.0) ** 3 + eps))


def anisotropy(Sigma: np.ndarray, eps: float = EPS) -> float:
    """κ_scene = λmax / (λmin + ε)。"""
    S = np.asarray(Sigma, float)
    S = 0.5 * (S + S.T)
    w = np.clip(np.linalg.eigvalsh(S), 0.0, None)
    return float(w[-1] / (w[0] + eps))


def covariance_rank_profile(Sigma: np.ndarray, eps: float = EPS
                            ) -> Tuple[float, float, float]:
    S = 0.5 * (np.asarray(Sigma, float) + np.asarray(Sigma, float).T)
    tr = float(np.trace(S))
    if tr <= eps:
        return (0.0, 0.0, 0.0)
    w = np.clip(np.linalg.eigvalsh(S), 0.0, None)[::-1] / tr
    return (float(w[0]), float(w[1]), float(w[2]))


def principal_axis(Sigma: np.ndarray) -> np.ndarray:
    S = 0.5 * (np.asarray(Sigma, float) + np.asarray(Sigma, float).T)
    w, V = np.linalg.eigh(S)
    n = V[:, int(np.argmax(w))]
    return n / (np.linalg.norm(n) + EPS)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    v = np.asarray(values, float).reshape(-1)
    w = np.asarray(weights, float).reshape(-1)
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(np.median(v))
    return float(v[int(np.searchsorted(c, 0.5 * c[-1]))])


def kls_plane_cut(points: np.ndarray, weights: Optional[np.ndarray] = None
                  ) -> Dict[str, object]:
    """返回主平面 H_c 的法向、偏移与两侧索引。

    c 取投影值的**加权中位数**，给出几何稳定的初始分区（§2.2）。
    语义主体标签仍来自实体关系与遮挡，不能由这个平面单独决定。
    """
    X = np.asarray(points, float).reshape(-1, 3)
    w = np.ones(len(X)) if weights is None else np.asarray(weights, float).reshape(-1)
    Sigma, mu = weighted_covariance(X, w)
    n = principal_axis(Sigma)
    proj = (X - mu[None, :]) @ n
    c = weighted_median(proj, w)
    left = np.where(proj <= c)[0]
    right = np.where(proj > c)[0]
    return dict(n=n, mu=mu, c=c, proj=proj, left=left, right=right)


def kls_report(points: np.ndarray, weights: Optional[np.ndarray] = None) -> Dict[str, float]:
    X = np.asarray(points, float).reshape(-1, 3)
    w = np.ones(len(X)) if weights is None else np.asarray(weights, float).reshape(-1)
    Sigma, mu = weighted_covariance(X, w)
    l1, l2, l3 = covariance_rank_profile(Sigma)
    return dict(q_spread=normalized_cov_volume(Sigma),
                anisotropy=anisotropy(Sigma),
                cov_l1=l1, cov_l2=l2, cov_l3=l3,
                mu_x=float(mu[0]), mu_y=float(mu[1]), mu_z=float(mu[2]))
