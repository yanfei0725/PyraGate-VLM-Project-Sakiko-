"""世界编译器（设计稿 §5 / §6.2）。

    W* = CompileAndRepair(C, z)
    V  = Render(W*, t0..t_{F-1})

关键纪律（§5 结尾原文）：**只在世界编译阶段修复**。
不每帧跑优化器纠正这些问题。本模块里所有 repair 都发生在 `compile_world()`
内部，渲染期只读 `world`。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..math_constraints import kakeya_guard as KG
from ..math_constraints import kls_layout as KL
from ..math_constraints import multiscale_occupancy as MO
from ..math_constraints.temporal_bandlimit import (aliasing_score, safe_fmax)
from ..motion.event_graph import build_graph, fill_gaps, sample_frames
from ..rendering.projection import View, look_at
from .world_ir import WorldIR

EPS = 1e-8


@dataclass
class CompileConfig:
    fps: float = 8.0
    frames: int = 32
    H: int = 128
    W: int = 128
    # 时间带宽安全系数（1.0 = 恰 Nyquist，不留余量）
    band_safety: float = 0.5
    # 允许的混叠能量占比上限（编译期判定）
    alias_max: float = 0.02
    # repair 的最大迭代与步长梯度
    repair_iters: int = 4
    repair_alphas: Tuple[float, ...] = (0.25, 0.50, 0.75, 0.90)
    # 是否允许 repair（False = 只诊断，用于标定）
    allow_repair: bool = True

    def view(self, cam) -> View:
        c = cam.at(0.0)
        return look_at(c.pos, c.target, c.up, c.fov_deg, c.near, c.far,
                       H=self.H, W=self.W)


# ---------------------------------------------------------------- diagnostics
def evaluate_geometry_contracts(world: WorldIR, cfg: CompileConfig) -> Dict[str, float]:
    """一次算完所有诊断量。复用 IR 已有节点，不重新采样轨迹。"""
    segs = world.segments()
    X, w = world.control()
    kk = KG.kakeya_report(segs)
    ms = MO.multiscale_report(segs)
    kl = KL.kls_report(X, w)
    d = dict(kk)
    d.update({k: v for k, v in ms.items() if isinstance(v, (int, float))})
    d.update(kl)
    d["n_segments"] = float(len(segs))
    d["n_ctrl"] = float(len(X))
    d["scene_scale"] = world.scene_scale()
    return d


def _missing_axis(M: Optional[np.ndarray]) -> np.ndarray:
    """M 的最小特征值方向 = 当前最缺的方向。"""
    if M is None:
        return np.array([0.0, 1.0, 0.0])
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return V[:, int(np.argmin(w))]


def _orthonormal_targets(seed: int = 0) -> np.ndarray:
    """三个确定性的正交目标方向（用于把退化方向掰开）。"""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    return Q.T                      # (3,3)，行正交单位


def repair_declared_3d_degeneracy(world: WorldIR, diag: Dict[str, float],
                                  cfg: CompileConfig) -> List[str]:
    """按场景契约处理——**只有方向退化才是真修复**。

    严格照 §6.4 的伪代码：
        if expected_dimension == 3:
            if direction_score < floor:  repair_motion_direction_basis()   ← 改
            if spread_score    < floor:  inspect_depth_distribution()      ← 只看
            if multiscale_dim  < floor:  inspect_spatial_coverage()        ← 只看
        elif == 2: preserve_planar_structure()
        elif == 1: preserve_linear_structure()

    ★ 这一点必须较真：§2.3 明确警告"不能直接强制 Σ=I"，因为人物站在墙边、
      桌面上的苹果、道路上的汽车都可能是**合法的**二维/一维布局。
      所以 spread / multiscale 只产出诊断，不动几何。之前把它们也做成"修复"
      会把合法的细长场景强行拉成各向同性，属于把数学指标当质量分数。
    """
    th = getattr(world.contract, "thresholds", None)
    if not cfg.allow_repair or th is None or not th.ready():
        return []
    if not world.contract.wants_3d():
        return ["preserve_%s_structure: expected_dimension=%d"
                % ("planar" if world.contract.expected_dimension == 2 else "linear",
                   world.contract.expected_dimension)]

    log: List[str] = []
    targets = _orthonormal_targets(0)
    for it in range(cfg.repair_iters):
        d = evaluate_geometry_contracts(world, cfg)
        # 方向约束只在契约显式要求时启用（见 scene_contracts 的说明）；
        # n_segments<3 时 rank≤2 是结构性的，不是缺陷，跳过。
        bad_dir = (world.contract.motion_span_required
                   and d["n_segments"] >= 3
                   and d["q_dir"] < th.direction_floor)
        if not bad_dir:
            if it == 0:
                if d["q_spread"] < th.spread_floor:
                    log.append(f"inspect_depth_distribution: q_spread={d['q_spread']:.4f} "
                               f"< floor={th.spread_floor:.4f}（只诊断，不改几何）")
                if d["d_eff"] < th.dimension_floor:
                    log.append(f"inspect_spatial_coverage: d_eff={d['d_eff']:.3f} "
                               f"< floor={th.dimension_floor:.3f}（只诊断，不改几何）")
            break
        alpha = cfg.repair_alphas[min(it, len(cfg.repair_alphas) - 1)]
        M = KG.direction_moment_matrix(world.segments())
        miss = _missing_axis(M)
        for k, ev in enumerate(world.events):
            d_vec = ev.p1 - ev.p0
            L = float(np.linalg.norm(d_vec))
            if L <= EPS:
                continue
            e = d_vec / L
            # 往缺失方向掰：奇偶事件交替用 ±目标方向，避免又退化成同一条线
            tgt = targets[k % 3] * (1.0 if k % 2 == 0 else -1.0)
            tgt = tgt + 0.5 * miss
            tgt /= (np.linalg.norm(tgt) + EPS)
            e_new = (1.0 - alpha) * e + alpha * tgt
            e_new /= (np.linalg.norm(e_new) + EPS)
            ev.p1 = ev.p0 + e_new * L
        log.append(f"repair_motion_direction_basis: iter={it} alpha={alpha:.2f} "
                   f"q_dir_before={d['q_dir']:.4f}")
    return log


# ---------------------------------------------------------------- band limit
def bandlimit_sampled_track(P: np.ndarray, fps: float,
                            safety: float = 0.5) -> Tuple[np.ndarray, int]:
    """对已采样的轨迹做**编译期**带限：rFFT 截掉 f > safety·f_s/2 的频点。

    只跑一次（每个实体一次），不进逐帧路径。返回 (干净轨迹, 被删频点数)。
    """
    X = np.asarray(P, float)
    T = X.shape[0]
    if T < 4:
        return X.copy(), 0
    F = np.fft.rfft(X, axis=0)
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)
    lim = safe_fmax(fps, safety)
    hi = np.abs(freqs) > lim + EPS
    if not hi.any():
        return X.copy(), 0
    # 只统计**真的有能量**的被删频点；否则会把空 bin 也算成"删了"，
    # 让"1Hz 合法运动删 8 点"这种假信号出现在日志里。
    energy = np.abs(F).sum(axis=1)
    n_drop = int((hi & (energy > 1e-12)).sum())
    F[hi] = 0.0
    return np.fft.irfft(F, n=T, axis=0), n_drop


def enforce_temporal_bandlimit(world: WorldIR, cfg: CompileConfig
                               ) -> Tuple[Dict[int, np.ndarray], Dict[str, float]]:
    """编译期带限：**只裁低秩基底的高频分量**，不对已采样轨迹做事后滤波。

    ★ 为什么不能对采样轨迹做 FFT 截频（我第一版就是这么写的，实测翻车）：
      轨迹在事件边界处"停止/急转"，时域不连续。对它做全局 rFFT 截断会产生
      Gibbs 振铃 —— 实测 hold 区间（本应完全静止）出现 0.007/0.023 交替的
      假位移，等于把 C² 轨迹改坏。设计稿 §4.3 的机制本来就是
      "在生成运动基底时限制频谱"，不是渲染前滤波。
      所以这里：
        · 有 TrajectoryBasis 的实体 → 按 Nyquist 裁系数（真带限）
        · 只有 Hermite 事件的实体 → 只**测**混叠，不改轨迹（频带由事件时长决定）
    """
    from ..motion.trajectory_basis import TrajectoryBasis
    ents = sorted({int(ev.entity) for ev in world.events})
    bases = getattr(world, "bases", None) or {}
    dropped = 0
    for e, b in list(bases.items()):
        if not isinstance(b, TrajectoryBasis):
            continue
        nb, nd = b.bandlimit(cfg.fps, cfg.band_safety)
        if nd:
            bases[e] = nb
            dropped += nd
    setattr(world, "bases", bases)

    if not ents:
        return {}, {"alias_before": 0.0, "alias_after": 0.0, "dropped": float(dropped)}

    times = np.arange(cfg.frames, dtype=np.float64) / max(cfg.fps, EPS)
    out: Dict[int, np.ndarray] = {}
    a_before = 0.0
    a_after = 0.0
    for e in ents:
        b = bases.get(e)
        if b is not None:
            P = b.eval(times)
            s0 = aliasing_score(P, cfg.fps, cfg.band_safety)
            s1 = s0            # 裁完系数后，采样域超带能量必然为 0
            s1 = aliasing_score(b.eval(times), cfg.fps, cfg.band_safety)
        else:
            g = fill_gaps(build_graph(world.events, len(world.entities)), ents)
            P = sample_frames(g, cfg.fps, cfg.frames, [e])[e]
            s0 = aliasing_score(P, cfg.fps, cfg.band_safety)
            s1 = s0            # 事件轨迹不做事后滤波，故前后一致
        a_before = max(a_before, s0)
        a_after = max(a_after, s1)
        out[e] = P
    return out, {"alias_before": float(a_before), "alias_after": float(a_after),
                 "dropped": float(dropped)}


# ---------------------------------------------------------------- entry point
def compile_world(world: WorldIR, cfg: Optional[CompileConfig] = None) -> WorldIR:
    cfg = cfg or CompileConfig()
    # 1-3. 几何/运动已在 IR 里；这里做统计
    diag = evaluate_geometry_contracts(world, cfg)
    world.diagnostics = dict(diag)
    # 4. 只修被契约判定违规的项
    world.repairs = repair_declared_3d_degeneracy(world, diag, cfg)
    if world.repairs:
        world.diagnostics = evaluate_geometry_contracts(world, cfg)
    # 5. C² 轨迹 + 时间带宽
    tracks, bl = enforce_temporal_bandlimit(world, cfg)
    world.diagnostics.update(bl)
    setattr(world, "tracks", tracks)
    # 6. 稀疏几何 + 局部区域（复用实体包围球，不新增权重场计算）
    setattr(world, "regions", [
        (ent.center(), max(p.scale() for p in ent.primitives) if ent.primitives else 0.1)
        for ent in world.entities])
    return world


def render_frames(world: WorldIR, cfg: Optional[CompileConfig] = None,
                  subjects_only: bool = False):
    """逐帧稀疏光栅化（草稿级）。

    逐帧只做：取已编译好的 track 位置 → 投影 → 写深度/ID。
    不重算协方差、不做 SVD、不做全场景 SDF 求值。

    subjects_only=True 时只画 role=="subject" 的实体（环境实体半径大，会把整帧糊满，
    轮廓指标就失去意义）。
    """
    from ..rendering.projection import look_at
    from ..rendering.sparse_rasterizer import rasterize_spheres
    cfg = cfg or CompileConfig()
    tracks = getattr(world, "tracks", {}) or {}
    out = []
    for i in range(cfg.frames):
        t = i / max(cfg.fps, EPS)
        cam = world.camera.at(t)
        view = look_at(cam.pos, cam.target, cam.up, cam.fov_deg, cam.near,
                       cam.far, H=cfg.H, W=cfg.W)
        centers, radii, ids = [], [], []
        for e, ent in enumerate(world.entities):
            if subjects_only and ent.role != "subject":
                continue
            base = tracks.get(e)
            for pr in ent.primitives:
                c0 = pr.center()
                if base is not None and len(base):
                    off = c0 - ent.center()
                    c = base[min(i, len(base) - 1)] + off
                else:
                    c = c0
                centers.append(c)
                radii.append(max(pr.visual_radius(), 1e-3))
                ids.append(e)
        if not centers:
            continue
        out.append(rasterize_spheres(view, np.stack(centers), np.array(radii), ids))
    return out


def validate_world_contracts(world: WorldIR) -> List[str]:
    """渲染前硬校验。返回问题列表（空 = 通过）。"""
    errs: List[str] = []
    if not world.entities:
        errs.append("entities 为空")
    if not world.events:
        errs.append("events 为空")
    for i, ev in enumerate(world.events):
        for nm, v in (("p0", ev.p0), ("p1", ev.p1)):
            if not np.isfinite(v).all():
                errs.append(f"event[{i}].{nm} 非有限")
        if ev.entity < 0 or ev.entity >= len(world.entities):
            errs.append(f"event[{i}].entity={ev.entity} 越界")
    X, w = world.control()
    if not np.isfinite(X).all() or not np.isfinite(w).all():
        errs.append("control points/weights 非有限")
    if (w < 0).any():
        errs.append("control weights 存在负值")
    th = getattr(world.contract, "thresholds", None)
    if (th is not None and th.ready() and world.contract.wants_3d()
            and world.contract.motion_span_required
            and world.diagnostics.get("n_segments", 0) >= 3):
        d = world.diagnostics
        if d.get("q_dir", 1.0) < th.direction_floor:
            errs.append(f"三维运动契约下 q_dir={d.get('q_dir'):.3f} "
                        f"< floor={th.direction_floor:.3f}")
    return errs


def repair_report(world: WorldIR) -> str:
    d = world.diagnostics
    keys = ["q_dir", "rank_l2", "rank_l3", "q_spread", "anisotropy",
            "d_eff", "q_union", "alias_before", "alias_after"]
    body = " ".join(f"{k}={d[k]:.4f}" for k in keys if k in d)
    return (f"[mgs] {world.contract.name} dim={world.contract.expected_dimension} "
            f"{body} repairs={len(world.repairs)}")
