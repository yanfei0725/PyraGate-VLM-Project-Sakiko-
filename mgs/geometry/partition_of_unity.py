"""单位分解（Partition of Unity，设计稿 §4.4）。

    f(x) = Σ_i φ_i(x) f_i(x),   φ_i ≥ 0,  Σ_i φ_i(x) = 1

关键优化（§4.4）：每个局部区域只保留少量非零权重，不要让所有 φ_i 在每个
采样点都算。这里用紧支撑权重 + 只对非零项求和。
同样：加权隐式场**不保证**精确 SDF 性质，必须保留"隐式场"身份。
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

EPS = 1e-8


def compact_weights(points: np.ndarray, centers: np.ndarray,
                    radii: Sequence[float], power: float = 2.0) -> np.ndarray:
    """紧支撑权重 w_i(x) = max(0, 1 - d_i/R_i)^power，未归一化，形状 (N, I)。"""
    X = np.asarray(points, float).reshape(-1, 3)
    C = np.asarray(centers, float).reshape(-1, 3)
    R = np.asarray(radii, float).reshape(-1)
    d = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)      # (N,I)
    w = np.clip(1.0 - d / np.maximum(R[None, :], EPS), 0.0, None) ** float(power)
    return w


def normalize_weights(w: np.ndarray) -> np.ndarray:
    """Σφ=1；全零行退化为均匀分布（避免除零，且不改变后续期望）。"""
    W = np.asarray(w, float)
    s = W.sum(axis=1, keepdims=True)
    zero = s[:, 0] <= EPS
    if zero.any():
        W = W.copy()
        W[zero] = 1.0
        s = W.sum(axis=1, keepdims=True)
    return W / s


def partition_of_unity(points, centers, radii, power: float = 2.0) -> np.ndarray:
    return normalize_weights(compact_weights(points, centers, radii, power))


def blend_fields(points, centers, radii, field_fns: Sequence, power: float = 2.0
                 ) -> Tuple[np.ndarray, int]:
    """f(x)=Σ φ_i f_i(x)，只对非零权重求和。返回 (f, 非零项总数)。"""
    X = np.asarray(points, float).reshape(-1, 3)
    phi = partition_of_unity(X, centers, radii, power)
    out = np.zeros(len(X))
    nnz = 0
    for i, fn in enumerate(field_fns):
        col = phi[:, i]
        nz = col > EPS
        nnz += int(nz.sum())
        if nz.any():
            out[nz] += col[nz] * np.asarray(fn(X[nz]), float)
    return out, nnz


def unity_error(points, centers, radii, power: float = 2.0) -> float:
    phi = partition_of_unity(points, centers, radii, power)
    return float(np.abs(phi.sum(axis=1) - 1.0).max())
