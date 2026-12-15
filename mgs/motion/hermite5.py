"""五次 Hermite 轨迹（设计稿 §3.1 / §3.2）。

两种用法：
  · `smoothstep5(u) = 6u⁵-15u⁴+10u³`：s(0)=0,s(1)=1, 且 s',s'' 在两端为 0。
    只适用于**静止边界**（启动/停止/接触/转向）。
  · `hermite5(...)`：给定位/速/加速度六边界条件的通用五次多项式。
    非零速度边界**必须**用这个，不能拿 smoothstep 顶替（§3.1 明确）。

渲染期只算多项式（Horner），不重解方程。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

EPS = 1e-8

_M = np.array([[1.0, 1.0, 1.0],
               [3.0, 4.0, 5.0],
               [6.0, 12.0, 20.0]], dtype=np.float64)


def smoothstep5(u):
    u = np.asarray(u, dtype=np.float64)
    return 6.0 * u ** 5 - 15.0 * u ** 4 + 10.0 * u ** 3


def smoothstep5_deriv(u):
    u = np.asarray(u, dtype=np.float64)
    return 30.0 * u ** 4 - 60.0 * u ** 3 + 30.0 * u ** 2


@dataclass
class Quintic:
    """p(u) = a0 + a1 u + a2 u² + a3 u³ + a4 u⁴ + a5 u⁵，系数形状 (6,3)。"""
    a: np.ndarray

    def eval(self, u) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        a = self.a
        # Horner: ((((a5 u + a4) u + a3) u + a2) u + a1) u + a0
        out = a[5]
        for k in (4, 3, 2, 1, 0):
            out = out * u[..., None] + a[k]
        return out

    def deriv(self, u, order: int = 1) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        c = self.a.copy()
        for _ in range(order):
            c = np.stack([c[k] * k for k in range(1, len(c))] + [np.zeros(3)], axis=0)
        out = c[-1]
        for k in range(len(c) - 2, -1, -1):
            out = out * u[..., None] + c[k]
        return out

    def boundary_error(self, p0, v0, a0, p1, v1, a1) -> float:
        """位置/速度/加速度六边界条件的最大偏差（验收 §8 C² 测试用）。"""
        e = 0.0
        e = max(e, float(np.abs(self.eval(0.0) - p0).max()))
        e = max(e, float(np.abs(self.eval(1.0) - p1).max()))
        e = max(e, float(np.abs(self.deriv(0.0, 1) - v0).max()))
        e = max(e, float(np.abs(self.deriv(1.0, 1) - v1).max()))
        e = max(e, float(np.abs(self.deriv(0.0, 2) - a0).max()))
        e = max(e, float(np.abs(self.deriv(1.0, 2) - a1).max()))
        return e


def hermite5(p0, v0, a0, p1, v1, a1) -> Quintic:
    """由六边界条件一次性解出系数（每个事件只解一次）。"""
    p0 = np.asarray(p0, float).reshape(3)
    p1 = np.asarray(p1, float).reshape(3)
    v0 = np.asarray(v0, float).reshape(3)
    v1 = np.asarray(v1, float).reshape(3)
    a0 = np.asarray(a0, float).reshape(3)
    a1 = np.asarray(a1, float).reshape(3)
    A = p1 - p0 - v0 - 0.5 * a0
    B = v1 - v0 - a0
    C = a1 - a0
    rhs = np.stack([A, B, C], axis=0)          # (3,3)
    hi = np.linalg.solve(_M, rhs)              # a3,a4,a5
    coef = np.stack([p0, v0, 0.5 * a0, hi[0], hi[1], hi[2]], axis=0)
    return Quintic(a=coef)


def hold(p0) -> Quintic:
    """静止段：位置恒定，速度/加速度为 0。"""
    p0 = np.asarray(p0, float).reshape(3)
    z = np.zeros(3)
    return hermite5(p0, z, z, p0, z, z)


def smoothstep_segment(p0, p1) -> Quintic:
    """两端静止的过渡段，等价于 s(u)=6u⁵-15u⁴+10u³ 的位置插值。"""
    p0 = np.asarray(p0, float).reshape(3)
    p1 = np.asarray(p1, float).reshape(3)
    z = np.zeros(3)
    return hermite5(p0, z, z, p1, z, z)


def frame_samples(q: Quintic, fps: float, t0: float, t1: float,
                  n_frames: int) -> np.ndarray:
    """按帧率在 [t0,t1] 上取 n_frames 个位置（编译期算一次）。"""
    if n_frames <= 0:
        return np.zeros((0, 3))
    u = np.linspace(0.0, 1.0, n_frames)
    return q.eval(u)
