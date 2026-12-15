"""CSG 组合（设计稿 §3.3）。

    union        = min(f1, f2)
    intersection = max(f1, f2)
    difference   = max(f1, -f2)
    smooth_union = 多项式 smin（连接半径 k 在编译期定死）

★ 硬警告（§3.3 原文）：平滑布尔得到的函数**不一定仍是精确距离函数**，
  不能继续无条件使用标准 SDF 的步进安全界。所以这里的 `smooth_union`
  明确标注为"隐式场"，不是 distance。
"""
from __future__ import annotations

import numpy as np

EPS = 1e-8


def union(*fields) -> np.ndarray:
    out = np.asarray(fields[0], float)
    for f in fields[1:]:
        out = np.minimum(out, np.asarray(f, float))
    return out


def intersection(*fields) -> np.ndarray:
    out = np.asarray(fields[0], float)
    for f in fields[1:]:
        out = np.maximum(out, np.asarray(f, float))
    return out


def difference(a, b) -> np.ndarray:
    return np.maximum(np.asarray(a, float), -np.asarray(b, float))


def smooth_union(a, b, k: float = 0.05) -> np.ndarray:
    """多项式 smin（k>0）。结果是隐式场，不是精确距离。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smooth_intersection(a, b, k: float = 0.05) -> np.ndarray:
    return -smooth_union(-np.asarray(a, float), -np.asarray(b, float), k)


def is_exact_distance(op: str) -> bool:
    """只有基础布尔保持精确距离语义；平滑算子不保持。"""
    return op in {"union", "intersection", "difference"}
