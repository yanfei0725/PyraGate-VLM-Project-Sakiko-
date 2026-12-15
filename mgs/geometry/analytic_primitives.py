"""解析 SDF 原语（设计稿 §3.3）。

只用解析距离，**不做逐帧 redistancing**。
注意：`ellipsoid` 用的是标准的"缩放后再乘最小半径"近似，不是精确欧氏距离；
所以它不能被当作精确 SDF 用于步进安全界（csg.py 里有同样的警告）。
"""
from __future__ import annotations

from typing import Dict

import numpy as np

EPS = 1e-8


def _P(points) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape(-1, 3)


def sphere(points, c=(0.0, 0.0, 0.0), r: float = 0.1) -> np.ndarray:
    X = _P(points)
    return np.linalg.norm(X - np.asarray(c, float)[None, :], axis=1) - float(r)


def ellipsoid(points, c=(0.0, 0.0, 0.0), r=(0.1, 0.1, 0.1)) -> np.ndarray:
    """近似距离（iq 的近似式），不是精确欧氏距离。"""
    X = _P(points)
    rad = np.asarray(r, float).reshape(3)
    q = (X - np.asarray(c, float)[None, :]) / np.maximum(rad, EPS)[None, :]
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / np.maximum(rad, EPS)[None, :], axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, EPS)


def capsule(points, a=(0.0, 0.0, 0.0), b=(0.0, 0.0, 1.0), r: float = 0.05) -> np.ndarray:
    X = _P(points)
    A = np.asarray(a, float)[None, :]
    B = np.asarray(b, float)[None, :]
    AB = B - A
    L2 = float((AB * AB).sum()) + EPS
    t = np.clip(((X - A) * AB).sum(axis=1, keepdims=True) / L2, 0.0, 1.0)
    closest = A + t * AB
    return np.linalg.norm(X - closest, axis=1) - float(r)


def box(points, c=(0.0, 0.0, 0.0), h=(0.1, 0.1, 0.1)) -> np.ndarray:
    X = _P(points)
    q = np.abs(X - np.asarray(c, float)[None, :]) - np.asarray(h, float)[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(q.max(axis=1), 0.0)
    return outside + inside


def sdf(points, prim) -> np.ndarray:
    """按 Primitive.kind 分派。"""
    k = prim.kind
    p: Dict[str, object] = prim.params
    if k == "sphere":
        return sphere(points, p.get("c", (0, 0, 0)), float(p.get("r", 0.1)))
    if k == "ellipsoid":
        return ellipsoid(points, p.get("c", (0, 0, 0)), p.get("r", (0.1, 0.1, 0.1)))
    if k == "capsule":
        return capsule(points, p.get("a", (0, 0, 0)), p.get("b", (0, 0, 1)),
                       float(p.get("r", 0.05)))
    if k == "box":
        return box(points, p.get("c", (0, 0, 0)), p.get("h", (0.1, 0.1, 0.1)))
    raise ValueError(f"未知原语 kind={k}")


def bounds(prim) -> tuple:
    """(lo, hi) 轴对齐包围盒，用于稀疏索引/体素统计。"""
    c = prim.center()
    r = prim.scale()
    return c - r, c + r
