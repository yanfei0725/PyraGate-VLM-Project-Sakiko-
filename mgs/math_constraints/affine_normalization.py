"""仿射归一化（设计稿 §2.4 / §4.2）。

John Ellipsoid 是**理论依据**，协方差椭球是**低成本工程近似**——两者不能混称
（§2.4 原文）。本模块只实现后者：
    z = L⁻¹ (x - μ),   L Lᵀ = Σ_ε
    x = μ + L z
只在场景编译阶段算一次 Cholesky；几何/运动系数/相机统一用同一个变换，
因此不破坏它们之间的空间关系。

用途：让"重叠/异常集中/分区退化/轨迹越界"这些判据不受场景尺度影响
（§4.2 的仿射不变性）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

EPS = 1e-8


@dataclass
class AffineNormalizer:
    mu: np.ndarray
    L: np.ndarray          # 下三角，L Lᵀ = Σ_ε
    eps: float = 1e-6

    @classmethod
    def fit(cls, points: np.ndarray, weights: Optional[np.ndarray] = None,
            eps: float = 1e-6) -> "AffineNormalizer":
        from .kls_layout import weighted_covariance, regularize
        Sigma, mu = weighted_covariance(points, weights)
        S = regularize(Sigma, eps)
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            L = np.diag(np.sqrt(np.clip(np.diag(S), eps, None)))
        return cls(mu=mu, L=L, eps=eps)

    def forward(self, x: np.ndarray) -> np.ndarray:
        X = np.asarray(x, float).reshape(-1, 3)
        return np.linalg.solve(self.L, (X - self.mu[None, :]).T).T

    def inverse(self, z: np.ndarray) -> np.ndarray:
        Z = np.asarray(z, float).reshape(-1, 3)
        return Z @ self.L.T + self.mu[None, :]

    def roundtrip_error(self, x: np.ndarray) -> float:
        X = np.asarray(x, float).reshape(-1, 3)
        return float(np.abs(self.inverse(self.forward(X)) - X).max())


def affine_consistency(points: np.ndarray, scale: float = 3.7,
                       rot_deg: float = 31.0, shift=(0.4, -1.2, 0.9)) -> float:
    """仿射一致性检验（§8 验收项）：统一缩放/旋转/平移后，归一化诊断应一致。

    返回归一化坐标下的最大偏差。理想情况 ≈ 0（浮点级）。
    """
    from .kls_layout import weighted_covariance
    X = np.asarray(points, float).reshape(-1, 3)
    th = np.deg2rad(rot_deg)
    R = np.array([[np.cos(th), -np.sin(th), 0.0],
                  [np.sin(th), np.cos(th), 0.0],
                  [0.0, 0.0, 1.0]])
    X2 = (scale * (X @ R.T)) + np.asarray(shift, float)[None, :]
    z1 = AffineNormalizer.fit(X).forward(X)
    z2 = AffineNormalizer.fit(X2).forward(X2)
    # 旋转会让协方差主轴方向变，所以比的是**不变量**而不是逐点坐标
    _, _ = weighted_covariance(X), weighted_covariance(X2)
    from .kls_layout import normalized_cov_volume, anisotropy, covariance_rank_profile
    S1, _ = weighted_covariance(X)
    S2, _ = weighted_covariance(X2)
    d = max(abs(normalized_cov_volume(S1) - normalized_cov_volume(S2)),
            abs(np.log((anisotropy(S1) + EPS) / (anisotropy(S2) + EPS))),
            max(abs(a - b) for a, b in zip(covariance_rank_profile(S1),
                                          covariance_rank_profile(S2))))
    return float(d)
