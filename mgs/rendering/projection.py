"""针孔投影（设计稿 §6.1 rendering/projection）。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-8


@dataclass
class View:
    R: np.ndarray      # (3,3) world -> camera 旋转（行 = 相机轴）
    t: np.ndarray      # (3,)   平移
    fov_deg: float
    near: float
    far: float
    H: int
    W: int

    @property
    def focal(self) -> float:
        return 0.5 * self.H / np.tan(0.5 * np.deg2rad(self.fov_deg))


def look_at(pos, target, up=(0.0, 1.0, 0.0), fov_deg=50.0, near=0.05,
            far=50.0, H=128, W=128) -> View:
    """右手系：相机看向 -Z（与 OpenGL 一致），y 向上。"""
    pos = np.asarray(pos, float).reshape(3)
    tgt = np.asarray(target, float).reshape(3)
    up = np.asarray(up, float).reshape(3)
    f = tgt - pos
    f /= (np.linalg.norm(f) + EPS)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, np.array([0.0, 0.0, 1.0]))
    r /= (np.linalg.norm(r) + EPS)
    u = np.cross(r, f)
    # 行向量 = 相机基；世界 -> 相机：Xc = R (X - pos)
    R = np.stack([r, u, -f], axis=0)
    return View(R=R, t=-R @ pos, fov_deg=fov_deg, near=near, far=far, H=H, W=W)


def to_camera(view: View, points: np.ndarray) -> np.ndarray:
    X = np.asarray(points, float).reshape(-1, 3)
    return X @ view.R.T + view.t[None, :]


def project(view: View, points: np.ndarray):
    """返回 (uv[N,2] 像素坐标, depth[N], valid[N] bool)。"""
    Xc = to_camera(view, points)
    z = -Xc[:, 2]                        # 相机看向 -Z，所以深度取 -z
    f = view.focal
    u = view.W * 0.5 + f * Xc[:, 0] / np.maximum(z, EPS)
    v = view.H * 0.5 - f * Xc[:, 1] / np.maximum(z, EPS)
    valid = (z > view.near) & (z < view.far)
    return np.stack([u, v], axis=1), z, valid


def project_radius(view: View, center, radius: float) -> float:
    """球在屏幕上的近似像素半径（用中心深度）。"""
    _, z, valid = project(view, np.asarray(center, float)[None, :])
    if not bool(valid[0]):
        return 0.0
    return float(view.focal * float(radius) / max(float(z[0]), EPS))
