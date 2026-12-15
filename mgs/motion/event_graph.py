"""运动事件图（设计稿 §3）。

事件节点按时间排序，相邻事件在边界处必须满足 C² 连续：
  pos(t⁻) = pos(t⁺),  vel 相同,  acc 相同
否则渲染期就会出现"物体在事件边界突变 / 轨迹切线不连续"（§3 开头列的四个质量问题）。

本模块只做编译期构造与检查，不做逐帧物理模拟。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .hermite5 import Quintic, hermite5, hold, smoothstep_segment

EPS = 1e-8


@dataclass
class EventNode:
    entity: int
    t0: float
    t1: float
    quintic: Quintic
    kind: str = "move"

    def at(self, t: float) -> np.ndarray:
        u = np.clip((t - self.t0) / max(self.t1 - self.t0, EPS), 0.0, 1.0)
        return self.quintic.eval(float(u))

    def vel(self, t: float) -> np.ndarray:
        u = np.clip((t - self.t0) / max(self.t1 - self.t0, EPS), 0.0, 1.0)
        return self.quintic.deriv(float(u), 1) / max(self.t1 - self.t0, EPS)


@dataclass
class EventGraph:
    nodes: List[EventNode] = field(default_factory=list)

    def add(self, node: EventNode) -> None:
        self.nodes.append(node)
        self.nodes.sort(key=lambda n: (n.entity, n.t0))

    def for_entity(self, e: int) -> List[EventNode]:
        return [n for n in self.nodes if n.entity == e]

    def boundary_report(self, tol: float = 1e-9) -> Dict[str, float]:
        """相邻事件的 pos/vel/acc 跳变量。全部 ≤ tol 才算 C² 连续。"""
        dpos = dvel = dacc = 0.0
        worst = None
        for e in sorted({n.entity for n in self.nodes}):
            seq = self.for_entity(e)
            for a, b in zip(seq[:-1], seq[1:]):
                if b.t0 > a.t1 + 1e-9:
                    # 中间有空档 -> 位置不连续（除非显式插入 hold 段）
                    gap = float(np.linalg.norm(b.at(b.t0) - a.at(a.t1)))
                    if gap > dpos:
                        dpos, worst = gap, (e, a.t1, b.t0)
                    continue
                dp = float(np.linalg.norm(b.at(b.t0) - a.at(a.t1)))
                dv = float(np.linalg.norm(b.vel(b.t0) - a.vel(a.t1)))
                da = float(np.linalg.norm(
                    b.quintic.deriv(0.0, 2) / max(b.t1 - b.t0, EPS) ** 2
                    - a.quintic.deriv(1.0, 2) / max(a.t1 - a.t0, EPS) ** 2))
                dpos, dvel, dacc = max(dpos, dp), max(dvel, dv), max(dacc, da)
        return dict(dpos=dpos, dvel=dvel, dacc=dacc,
                    c2_ok=float(dpos <= tol and dvel <= tol and dacc <= tol))


def build_graph(events: Sequence, n_entities: int) -> EventGraph:
    """把 IR 的 MotionEvent 列表编译成 C² 事件图。

    缺省边界速度/加速度取 0（静止边界），这也是设计稿推荐的默认：
    启动/停止/接触/转向都属于静止边界。
    """
    g = EventGraph()
    for ev in events:
        z = np.zeros(3)
        v0 = z if ev.v0 is None else ev.v0
        v1 = z if ev.v1 is None else ev.v1
        a0 = z if ev.a0 is None else ev.a0
        a1 = z if ev.a1 is None else ev.a1
        q = hermite5(ev.p0, v0, a0, ev.p1, v1, a1)
        g.add(EventNode(entity=int(ev.entity), t0=float(ev.t0), t1=float(ev.t1),
                        quintic=q, kind=ev.kind))
    return g


def fill_gaps(graph: EventGraph, entities: Sequence[int]) -> EventGraph:
    """在事件空档里插入 hold 段，保证位置连续（编译期一次性修补）。"""
    out = EventGraph()
    for e in entities:
        seq = graph.for_entity(e)
        if not seq:
            continue
        prev = seq[0]
        out.add(prev)
        for nxt in seq[1:]:
            if nxt.t0 > prev.t1 + 1e-9:
                p = prev.at(prev.t1)
                out.add(EventNode(entity=e, t0=prev.t1, t1=nxt.t0,
                                  quintic=hold(p), kind="hold"))
            out.add(nxt)
            prev = nxt
    return out


def sample_frames(graph: EventGraph, fps: float, n_frames: int,
                  entities: Sequence[int]) -> Dict[int, np.ndarray]:
    """[n_frames, 3] 逐帧位置。渲染/验收测试用。"""
    times = np.arange(n_frames, dtype=np.float64) / fps
    out: Dict[int, np.ndarray] = {}
    for e in entities:
        seq = graph.for_entity(e)
        P = np.zeros((n_frames, 3))
        for i, t in enumerate(times):
            node = None
            for n in seq:
                if n.t0 - 1e-9 <= t <= n.t1 + 1e-9:
                    node = n
                    break
            if node is None:
                node = seq[-1] if t > seq[-1].t1 else seq[0]
            P[i] = node.at(float(t))
        out[int(e)] = P
    return out
