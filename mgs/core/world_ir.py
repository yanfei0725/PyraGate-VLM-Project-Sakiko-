"""世界 IR：对象 / 空间关系 / 运动事件 / 相机。

刻意保持"编译期数据结构"的形态——所有字段在构造时一次性确定，
之后只有 repair 阶段允许改写，渲染期只读。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8

Vec3 = np.ndarray


def _v3(x, default=(0.0, 0.0, 0.0)) -> Vec3:
    if x is None:
        x = default
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size != 3:
        raise ValueError(f"期望 3 维向量，得到 {a.size}")
    return a


@dataclass
class Primitive:
    """解析原语。kind ∈ {sphere, ellipsoid, capsule, box}。"""
    kind: str
    params: Dict[str, object] = field(default_factory=dict)

    def center(self) -> Vec3:
        if self.kind == "capsule":
            # capsule 用 a/b 定义，没有 c 字段；中心取中点，否则会静默落到原点
            a = _v3(self.params.get("a")); b = _v3(self.params.get("b"))
            return 0.5 * (a + b)
        return _v3(self.params.get("c", (0.0, 0.0, 0.0)))

    def scale(self) -> float:
        """粗略包围半径，用于体素/覆盖统计。"""
        if self.kind == "sphere":
            return float(self.params.get("r", 0.1))
        if self.kind == "ellipsoid":
            return float(np.max(np.asarray(self.params.get("r", (0.1, 0.1, 0.1)), float)))
        if self.kind == "capsule":
            a = _v3(self.params.get("a")); b = _v3(self.params.get("b"))
            return float(0.5 * np.linalg.norm(b - a) + float(self.params.get("r", 0.05)))
        if self.kind == "box":
            return float(np.linalg.norm(np.asarray(self.params.get("h", (0.1, 0.1, 0.1)), float)))
        return 0.1

    def visual_radius(self) -> float:
        """草稿渲染用的**局部**半径（不是包围球）。

        草稿光栅器只支持解析球，所以非球原语用局部半径近似：
          box -> 最小半轴（否则房间/桌面会糊满整帧）、capsule -> 管半径、
          ellipsoid -> 三轴均值。
        这只是草稿级近似，明确不是精确几何；结构判断不依赖它。
        """
        if self.kind == "sphere":
            return float(self.params.get("r", 0.1))
        if self.kind == "ellipsoid":
            return float(np.mean(np.asarray(self.params.get("r", (0.1, 0.1, 0.1)), float)))
        if self.kind == "capsule":
            return float(self.params.get("r", 0.05))
        if self.kind == "box":
            return float(np.min(np.asarray(self.params.get("h", (0.1, 0.1, 0.1)), float)))
        return 0.1


@dataclass
class Entity:
    name: str
    primitives: List[Primitive] = field(default_factory=list)
    weight: float = 1.0
    # 期望维数声明（1/2/3）。None = 由场景契约决定。
    expected_dimension: Optional[int] = None
    # subject = 画面主体（参与轮廓/连续性验收）；env = 环境（房间/桌面/地面）
    role: str = "subject"

    def center(self) -> Vec3:
        if not self.primitives:
            return np.zeros(3)
        cs = np.stack([p.center() for p in self.primitives], axis=0)
        return cs.mean(axis=0)


@dataclass
class MotionEvent:
    """一个运动事件段：t ∈ [t0, t1]，带位置/速度/加速度六边界条件。"""
    entity: int
    t0: float
    t1: float
    p0: Vec3
    p1: Vec3
    v0: Optional[Vec3] = None
    v1: Optional[Vec3] = None
    a0: Optional[Vec3] = None
    a1: Optional[Vec3] = None
    kind: str = "move"          # move | contact | turn | hold

    def __post_init__(self):
        self.p0 = _v3(self.p0)
        self.p1 = _v3(self.p1)
        self.v0 = _v3(self.v0)
        self.v1 = _v3(self.v1)
        self.a0 = _v3(self.a0)
        self.a1 = _v3(self.a1)
        if self.t1 <= self.t0:
            raise ValueError(f"事件时间区间非法: [{self.t0}, {self.t1}]")

    @property
    def duration(self) -> float:
        return self.t1 - self.t0

    def segment(self) -> Tuple[Vec3, Vec3]:
        return self.p0, self.p1


@dataclass
class Camera:
    pos: Vec3 = field(default_factory=lambda: np.array([0.0, 0.0, 3.0]))
    target: Vec3 = field(default_factory=lambda: np.zeros(3))
    up: Vec3 = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    fov_deg: float = 50.0
    near: float = 0.05
    far: float = 50.0
    # 环绕参数：None = 静止相机
    orbit_radius: Optional[float] = None
    orbit_center: Optional[Vec3] = None
    orbit_turns: float = 0.0
    orbit_t0: float = 0.0
    orbit_t1: float = 0.0

    def __post_init__(self):
        self.pos = _v3(self.pos)
        self.target = _v3(self.target)
        self.up = _v3(self.up, (0.0, 1.0, 0.0))
        if self.orbit_center is not None:
            self.orbit_center = _v3(self.orbit_center)

    def at(self, t: float) -> "Camera":
        """环绕相机在 t 时刻的瞬时相机（世界空间方向不与物体运动混用）。"""
        if self.orbit_radius is None or self.orbit_turns == 0.0:
            return self
        span = max(self.orbit_t1 - self.orbit_t0, EPS)
        u = min(max((t - self.orbit_t0) / span, 0.0), 1.0)
        ang = 2.0 * np.pi * self.orbit_turns * u
        c = self.orbit_center if self.orbit_center is not None else self.target
        p = c + self.orbit_radius * np.array([np.cos(ang), 0.0, np.sin(ang)])
        return Camera(pos=p, target=c, up=self.up, fov_deg=self.fov_deg,
                      near=self.near, far=self.far)


@dataclass
class WorldIR:
    entities: List[Entity]
    events: List[MotionEvent]
    camera: Camera
    contract: object                      # SceneContract（避免循环 import）
    # 控制点：KLS 的输入。默认由实体中心 + 事件端点构造，不额外采样轨迹。
    control_points: Optional[np.ndarray] = None
    control_weights: Optional[np.ndarray] = None
    # repair 记录（可追溯）
    repairs: List[str] = field(default_factory=list)
    diagnostics: Dict[str, float] = field(default_factory=dict)

    # ---------------- 派生量（全部复用已有节点，不重新采样） ----------------
    def segments(self) -> List[Tuple[Vec3, Vec3]]:
        """运动事件端点构成的线段。静止段（长度≈0）在统计里会被剔除。"""
        return [ev.segment() for ev in self.events]

    def event_lengths(self) -> np.ndarray:
        return np.array([np.linalg.norm(ev.p1 - ev.p0) for ev in self.events],
                        dtype=np.float64)

    def control(self) -> Tuple[np.ndarray, np.ndarray]:
        """场景控制点 = 几何原语中心 + 运动事件端点。

        ★ 必须用**原语中心**而不是实体中心：房间是一个 box，它的中心在 y≈1.4，
          而站在地上的实体中心在 y≈0.9。只取实体中心会把"人+房间"误判成共面。
        """
        if self.control_points is not None:
            X = np.asarray(self.control_points, dtype=np.float64)
            w = (np.ones(len(X)) if self.control_weights is None
                 else np.asarray(self.control_weights, dtype=np.float64))
            return X, w
        pts, ws = [], []
        for ent in self.entities:
            n = max(len(ent.primitives), 1)
            for pr in ent.primitives:
                pts.append(pr.center())
                ws.append(float(ent.weight) / n)
            if not ent.primitives:
                pts.append(ent.center())
                ws.append(float(ent.weight))
        for ev in self.events:
            pts.append(ev.p0)
            ws.append(1.0)
            pts.append(ev.p1)
            ws.append(1.0)
        return np.stack(pts, axis=0), np.asarray(ws, dtype=np.float64)

    def time_span(self) -> Tuple[float, float]:
        if not self.events:
            return 0.0, 1.0
        return (min(ev.t0 for ev in self.events),
                max(ev.t1 for ev in self.events))

    def scene_scale(self) -> float:
        """场景特征尺度：控制点包围盒对角线。仿射归一化/阈值都用它。"""
        X, _ = self.control()
        if len(X) < 2:
            return 1.0
        return float(np.linalg.norm(X.max(axis=0) - X.min(axis=0)) + EPS)


def build_world(entities: Sequence[Entity], events: Sequence[MotionEvent],
                camera: Camera, contract, control_points=None,
                control_weights=None) -> WorldIR:
    return WorldIR(entities=list(entities), events=list(events), camera=camera,
                   contract=contract,
                   control_points=control_points,
                   control_weights=control_weights)
