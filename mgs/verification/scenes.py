"""四组固定验收场景（设计稿 §8）。

每个场景都刻意选成"合法但容易被误判"的形态：
  · 桌面静物：合法二维布局，**不得**被强行拉伸
  · 苹果滚落：真三维运动（滚+落+弹），方向必须张成三维
  · 人物在房间内行走：场景是三维，但运动是**合法二维**（§2.3 反例）
  · 相机环绕人物：相机方向不能混进物体方向集合
"""
from __future__ import annotations

import numpy as np

from ..core.scene_contracts import SceneContract
from ..core.world_ir import Camera, Entity, MotionEvent, Primitive, WorldIR


def _hold(entities, t1=4.0):
    evs = []
    for i, ent in enumerate(entities):
        c = ent.center()
        evs.append(MotionEvent(entity=i, t0=0.0, t1=t1, p0=c, p1=c, kind="hold"))
    return evs


def _chain_events(entity: int, waypoints, t_start: float = 0.0,
                  duration: float = 1.0, kind: str = "move"):
    """把折线路径编译成**速度连续**的事件链。

    ★ 为什么不能全用默认零速度边界：设计稿 §3.1 说零边界只适用于
      启动/停止/接触/转向。滚动、行走这类连续运动如果在每个事件边界都
      把速度置 0，画面会出现"每段停一下"——实测质心 jerk 从 ~23px 涨到该值，
      正是这个原因。这里在内部边界取相邻两段平均速度，只在首尾取 0。
    """
    W = [np.asarray(w, float) for w in waypoints]
    segs = len(W) - 1
    vs = [(W[i + 1] - W[i]) / duration for i in range(segs)]
    evs = []
    for i in range(segs):
        v0 = np.zeros(3) if i == 0 else 0.5 * (vs[i - 1] + vs[i])
        v1 = np.zeros(3) if i == segs - 1 else 0.5 * (vs[i] + vs[i + 1])
        evs.append(MotionEvent(entity=entity, t0=t_start + i * duration,
                               t1=t_start + (i + 1) * duration,
                               p0=W[i], p1=W[i + 1],
                               v0=v0, v1=v1, kind=kind))
    return evs


def scene_table_still() -> WorldIR:
    """桌面静物：桌子/盘子/苹果/杯子，全部静止。expected_dim=2。"""
    ents = [
        Entity("table", [Primitive("box", dict(c=(0.0, 0.00, 0.0), h=(0.55, 0.02, 0.38)))],
               weight=4.0, role="env"),
        Entity("plate", [Primitive("box", dict(c=(0.02, 0.03, 0.00), h=(0.14, 0.012, 0.14)))],
               weight=1.5, role="env"),
        Entity("apple", [Primitive("sphere", dict(c=(-0.16, 0.075, 0.06), r=0.045))],
               weight=1.0),
        Entity("cup", [Primitive("capsule", dict(a=(0.22, 0.03, -0.10),
                                                 b=(0.22, 0.13, -0.10), r=0.035))],
               weight=1.0),
    ]
    cam = Camera(pos=(0.05, 0.55, 1.55), target=(0.0, 0.07, 0.0), fov_deg=40.0)
    return WorldIR(entities=ents, events=_hold(ents), camera=cam,
                   contract=SceneContract("桌面静物", expected_dimension=2,
                                          motion_span_required=False,
                                          allow_planar=True,
                                          note="合法二维布局，不得拉伸"))


def scene_apple_roll() -> WorldIR:
    """苹果滚落：滚(滚向桌沿) → 落(自由落体) → 弹(反弹)。三个方向线性无关。"""
    ents = [
        Entity("table", [Primitive("box", dict(c=(0.0, 0.0, 0.0), h=(0.55, 0.02, 0.38)))],
               weight=3.0, role="env"),
        Entity("apple", [Primitive("sphere", dict(c=(-0.30, 0.075, 0.05), r=0.045))],
               weight=1.0),
        Entity("floor", [Primitive("box", dict(c=(0.0, -0.55, 0.0), h=(0.9, 0.02, 0.9)))],
               weight=3.0, role="env"),
    ]
    evs = _chain_events(1, [(-0.30, 0.075, 0.05), (0.10, 0.075, 0.12),
                            (0.16, -0.42, 0.15), (0.34, -0.30, 0.05)],
                        t_start=0.0, duration=0.7, kind="move")
    cam = Camera(pos=(0.0, 0.35, 1.9), target=(0.05, -0.15, 0.05), fov_deg=45.0)
    return WorldIR(entities=ents, events=evs, camera=cam,
                   contract=SceneContract("苹果滚落", expected_dimension=3,
                                          motion_span_required=True,
                                          note="真三维运动"))


def scene_person_walk() -> WorldIR:
    """人物在房间内行走：房间是三维，运动是合法二维（§2.3 反例）。"""
    ents = [
        Entity("room", [Primitive("box", dict(c=(0.0, 1.4, 0.0), h=(2.2, 1.4, 1.8)))],
               weight=6.0, role="env"),
        Entity("person", [Primitive("capsule", dict(a=(0.0, 0.0, 0.0),
                                                    b=(0.0, 1.1, 0.0), r=0.22))],
               weight=2.0),
        Entity("table", [Primitive("box", dict(c=(1.3, 0.45, 0.9), h=(0.6, 0.05, 0.4)))],
               weight=1.5, role="env"),
        Entity("lamp", [Primitive("sphere", dict(c=(-1.6, 2.0, -1.2), r=0.18))],
               weight=1.0, role="env"),
    ]
    evs = _chain_events(1, [(-1.2, 0.0, 0.6), (-0.2, 0.0, 0.6),
                            (0.6, 0.0, -0.4), (0.6, 0.0, -1.1)],
                        t_start=0.0, duration=1.2, kind="move")
    cam = Camera(pos=(0.0, 1.6, 4.2), target=(0.0, 0.9, 0.0), fov_deg=50.0)
    return WorldIR(entities=ents, events=evs, camera=cam,
                   contract=SceneContract("人物行走", expected_dimension=3,
                                          motion_span_required=False,
                                          note="三维场景 + 合法二维运动"))


def scene_camera_orbit() -> WorldIR:
    """相机环绕人物：物体只做极小位移，相机绕 360°。"""
    base = scene_person_walk()
    base.contract = SceneContract("相机环绕", expected_dimension=3,
                                  motion_span_required=False,
                                  note="相机方向单独记录，不进物体方向集合")
    base.camera = Camera(pos=(2.6, 1.6, 0.0), target=(0.0, 0.9, 0.0), fov_deg=50.0,
                         orbit_radius=2.6, orbit_center=np.array([0.0, 0.9, 0.0]),
                         orbit_turns=1.0, orbit_t0=0.0, orbit_t1=4.0)
    # 物体只做微幅摆动，避免把相机运动当成物体运动
    base.events = _chain_events(1, [(-0.02, 0.0, 0.0), (0.02, 0.0, 0.0)],
                                t_start=0.0, duration=4.0, kind="move")
    return base


SCENES = {
    "table_still": scene_table_still,
    "apple_roll": scene_apple_roll,
    "person_walk": scene_person_walk,
    "camera_orbit": scene_camera_orbit,
}


def synthetic_direction_sets():
    """§8 三维方向测试用的三组方向集合。"""
    n = 24
    # 共线
    collinear = [(np.zeros(3), np.array([1.0, 0.0, 0.0]) * (0.2 + 0.1 * i))
                 for i in range(n)]
    # 共面（xy 平面内均匀）
    coplanar = [(np.zeros(3),
                 np.array([np.cos(a), np.sin(a), 0.0]) * 0.6)
                for a in np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)]
    # 各向同性（球面 Fibonacci 点）
    iso = []
    ga = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = np.sqrt(max(1.0 - z * z, 0.0))
        th = ga * i
        iso.append((np.zeros(3), 0.6 * np.array([r * np.cos(th), r * np.sin(th), z])))
    return dict(collinear=collinear, coplanar=coplanar, isotropic=iso)


def synthetic_tube_families(spacing: float = 0.15):
    """§8 空间占据测试：单管 / 共面管族 / 三维分散管族。

    ★ 两个必须讲清楚的前提（我第一版两个都踩了）：

    1) 管族必须**空间分散**（各有不同偏移），不能全穿过原点。
       16 条过原点的直线并集，方向再均匀，覆盖数 N(r) 仍 ~ 16/r（斜率 1）。

    2) 管族必须**足够密**（间距 ≲ 观测尺度 r），否则无论排布维数多高，
       N(r) 都只由总长度决定（~L/r，斜率 1）。这是覆盖数的尺度性质，不是 bug。
       所以这里按 spacing 铺满：共面族铺满一张薄片，三维族铺满一个立方体，
       并且验收时 delta 要取到 ≥ spacing（见 T2）。

    返回 (families, spacing)。
    """
    S = 2.4                     # 铺满区域边长
    n = max(int(round(S / spacing)), 2)
    rad = spacing / 2.0
    single = [(np.array([0.0, 0.0, 0.0]), np.array([S, 0.0, 0.0]))]
    # 共面：沿 x 的平行管，在 y 方向按 spacing 铺满 -> 薄片 S×S×(2·rad)
    coplanar = []
    for k in range(n):
        y = rad + k * spacing
        coplanar.append((np.array([0.0, y, 0.0]), np.array([S, y, 0.0])))
    # 三维分散：沿 z 的平行管，(x,y) 按 spacing 铺满 -> 立方体 S×S×S
    dispersed = []
    for i in range(n):
        for j in range(n):
            x = rad + i * spacing
            y = rad + j * spacing
            dispersed.append((np.array([x, y, 0.0]), np.array([x, y, S])))
    return dict(single=single, coplanar=coplanar, dispersed=dispersed), spacing
