"""Alpha 合成（front-to-back）。

与逐帧优化无关：只对已排序的层做一次线性合成，O(层数 × 像素)。
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

EPS = 1e-8


def over_front_to_back(layers: Sequence[Tuple[np.ndarray, np.ndarray]]
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """layers = [(rgb[H,W,3] in [0,1], alpha[H,W] in [0,1]), ...] 由近到远。

    返回 (rgb, alpha)。标准 over：C = Σ a_i Π_{j<i}(1-a_j) c_i。
    """
    if not layers:
        raise ValueError("至少一层")
    rgb0, a0 = layers[0]
    C = np.asarray(rgb0, float) * np.asarray(a0, float)[..., None]
    A = np.asarray(a0, float).copy()
    for rgb, a in layers[1:]:
        a = np.asarray(a, float)
        rgb = np.asarray(rgb, float)
        w = a * (1.0 - A)
        C = C + rgb * w[..., None]
        A = A + w
    A = np.clip(A, 0.0, 1.0)
    C = np.where(A[..., None] > EPS, C / np.maximum(A, EPS)[..., None], 0.0)
    return np.clip(C, 0.0, 1.0), A


def composite_sorted(layers_sorted_by_depth: Sequence[Tuple[float, np.ndarray, np.ndarray]]
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """按 (depth, rgb, alpha) 自动排序后合成。depth 越小越近。"""
    ls = sorted(layers_sorted_by_depth, key=lambda x: x[0])
    return over_front_to_back([(r, a) for _, r, a in ls])
