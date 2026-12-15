"""MGS-G4 验收测试（设计稿 §8 的九项 + 一项附加）。

跑法：
  python -m mgs.verification.run_all --calibrate   # 先标定阈值（写 json）
  python -m mgs.verification.run_all               # 再跑验收

设计纪律：
  · 阈值不写死，全部来自 `--calibrate` 在固定场景上的实测
  · 每项都打印**实测数值**，不打印"通过"就完事
  · 设计稿自相矛盾处（Q_dir 分不开共线/共面）显式标出，不靠调参掩盖
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

from ..core.scene_contracts import (SceneContract, Thresholds, calibrate,
                                    load_thresholds, save_thresholds)
from ..core.world_compiler import (CompileConfig, compile_world,
                                   evaluate_geometry_contracts, render_frames,
                                   repair_declared_3d_degeneracy,
                                   validate_world_contracts)
from ..core.world_ir import MotionEvent
from ..geometry.partition_of_unity import unity_error
from ..math_constraints import kakeya_guard as KG
from ..math_constraints import kls_layout as KL
from ..math_constraints import multiscale_occupancy as MO
from ..math_constraints.affine_normalization import (AffineNormalizer,
                                                     affine_consistency)
from ..math_constraints.temporal_bandlimit import (aliasing_score,
                                                   bandlimit_coefficients,
                                                   safe_fmax)
from ..motion.event_graph import build_graph, fill_gaps
from ..motion.hermite5 import hermite5, smoothstep5
from ..rendering.projection import look_at
from ..rendering.sparse_rasterizer import rasterize_spheres, visible_order
from .scenes import (SCENES, scene_apple_roll, synthetic_direction_sets,
                     synthetic_tube_families)

RESULTS: List[Tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {detail}", flush=True)


# ------------------------------------------------------------------ 标定
def do_calibrate() -> Thresholds:
    cfg = CompileConfig(allow_repair=False)
    meas: Dict[str, Dict[str, float]] = {}
    for key, fn in SCENES.items():
        w = fn()
        d = evaluate_geometry_contracts(w, cfg)
        d["expected_dim"] = float(w.contract.expected_dimension)
        d["motion_span"] = float(w.contract.motion_span_required)
        meas[key] = d
        print(f"[calib] {key:14s} dim={int(d['expected_dim'])} "
              f"q_dir={d['q_dir']:.4f} q_spread={d['q_spread']:.4f} "
              f"d_eff={d['d_eff']:.3f} q_union={d['q_union']:.4f} "
              f"aniso={d['anisotropy']:.3f}", flush=True)
    # direction_floor 只用"要求运动张成三维"的合法场景标定
    span = [m for m in meas.values() if m["motion_span"] > 0.5]
    if not span:
        raise RuntimeError("没有 motion_span_required 的场景，无法标定 direction_floor")
    d3 = [m for m in meas.values() if m["expected_dim"] == 3]
    th = Thresholds(
        direction_floor=float(min(m["q_dir"] for m in span) * 0.75),
        spread_floor=float(min(m["q_spread"] for m in d3) * 0.75),
        dimension_floor=float(min(m["d_eff"] for m in d3) * 0.75),
        union_max=float(max(m["q_union"] for m in d3) * 1.30),
        anisotropy_max=float(max(m["anisotropy"] for m in d3) * 1.50),
        calibrated=True,
        source="calibrate(4 fixed scenes, 0.75/1.30 margins)",
    )
    save_thresholds(th)
    print(f"[calib] thresholds -> {th.as_dict()}", flush=True)
    return th


# ------------------------------------------------------------------ 1 方向
def t1_direction_span() -> None:
    sets = synthetic_direction_sets()
    rows = {}
    for k, segs in sets.items():
        M = KG.direction_moment_matrix(segs)
        rows[k] = dict(q=KG.direction_span_score(M),
                       prof=KG.direction_rank_profile(M))
    iso = rows["isotropic"]
    col = rows["collinear"]
    cop = rows["coplanar"]
    ok = (iso["q"] > 0.5 and col["q"] < 1e-6 and cop["q"] < 1e-6
          and col["prof"][1] < 1e-6 and cop["prof"][1] > 0.2
          and iso["prof"][2] > 0.2)
    check("T1 三维方向张成度", ok,
          f"Q_dir: 共线={col['q']:.2e} 共面={cop['q']:.2e} 各向同性={iso['q']:.4f} | "
          f"rank(λ2/tr): 共线={col['prof'][1]:.2e} 共面={cop['prof'][1]:.4f} "
          f"各向同性={iso['prof'][1]:.4f} | "
          f"★ Q_dir 对 rank≤2 恒为 0，分不开共线/共面（设计稿 §1.3 与 §8 冲突），"
          f"故用 rank_profile 区分")


# ------------------------------------------------------------------ 2 占据
def t2_occupancy() -> None:
    fam, spacing = synthetic_tube_families()
    # 观测尺度必须 ≥ 管间距，否则覆盖数只反映总长度（见 scenes.py 的说明）
    deltas = [spacing, spacing * 2.0, spacing * 4.0]
    out = {}
    for k, segs in fam.items():
        N = MO.occupancy_counts(segs, deltas)
        rep = MO.effective_dimension(N)
        out[k] = (rep["slope"], N)
    s, c, d = out["single"][0], out["coplanar"][0], out["dispersed"][0]
    ok = (abs(s - 1.0) < 0.35 and abs(c - 2.0) < 0.40 and abs(d - 3.0) < 0.45
          and s < c < d)
    detail = (f"d_eff(slope, δ={spacing},{spacing*2:g},{spacing*4:g}): "
              f"单管={s:.3f} 共面族={c:.3f} 三维分散={d:.3f}（名义 1/2/3） | "
              f"N(r): 单管={list(out['single'][1].values())} "
              f"共面={list(out['coplanar'][1].values())} "
              f"三维={list(out['dispersed'][1].values())} | "
              f"★ 前提：管族需空间分散且间距≲r，稀疏管族恒测得 ~1")
    check("T2 多尺度空间占据", ok, detail)


# ------------------------------------------------------------------ 3 KLS
def t3_kls_layout() -> None:
    # 高各向异性布局必须被识别
    t = np.linspace(0.0, 1.0, 40)
    line = np.stack([t, 0.02 * t, 0.01 * t], axis=1)
    kl_line = KL.kls_report(line)
    # 合法平面场景不得被拉伸
    w = SCENES["table_still"]()
    before = np.stack([p.center() for e in w.entities for p in e.primitives])
    cfg = CompileConfig()
    w2 = compile_world(w, cfg)
    after = np.stack([p.center() for e in w2.entities for p in e.primitives])
    moved = float(np.abs(after - before).max())
    preserved = any("preserve_planar" in r for r in w2.repairs)
    ok = (kl_line["anisotropy"] > 50.0 and kl_line["q_spread"] < 1e-3
          and moved < 1e-12 and preserved)
    check("T3 KLS 布局 / 不误拉伸", ok,
          f"线状布局 κ={kl_line['anisotropy']:.1f} Q_spread={kl_line['q_spread']:.2e} | "
          f"桌面静物被移动={moved:.1e} preserve={preserved} repairs={w2.repairs}")


# ------------------------------------------------------------------ 4 仿射
def t4_affine() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(64, 3)) * np.array([1.0, 0.4, 0.15])
    d = affine_consistency(X)
    n = AffineNormalizer.fit(X)
    rt = n.roundtrip_error(X)
    ok = d < 1e-6 and rt < 1e-9
    check("T4 仿射一致性", ok,
          f"缩放3.7+旋转31°+平移后诊断偏差={d:.2e}（阈值1e-6）；"
          f"归一化往返误差={rt:.2e}（阈值1e-9）")


# ------------------------------------------------------------------ 5 C²
def t5_c2() -> None:
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(20):
        p0, p1 = rng.normal(size=(2, 3))
        v0, v1 = rng.normal(size=(2, 3))
        a0, a1 = rng.normal(size=(2, 3))
        q = hermite5(p0, v0, a0, p1, v1, a1)
        worst = max(worst, q.boundary_error(p0, v0, a0, p1, v1, a1))
    # smoothstep 的两端导数为 0
    ds = float(np.abs(np.array([smoothstep5(0.0), smoothstep5(1.0)]) - np.array([0.0, 1.0])).max())
    ok = worst < 1e-10 and ds < 1e-15
    check("T5 C² 轨迹边界条件", ok,
          f"20 组随机六边界条件 max 偏差={worst:.2e}（阈值1e-10）；"
          f"smoothstep5(0/1) 误差={ds:.1e}")


# ------------------------------------------------------------------ 6 采样
def t6_sampling() -> None:
    fps, T = 8.0, 32
    t = np.arange(T) / fps
    from ..core.world_compiler import bandlimit_sampled_track
    from ..math_constraints.temporal_bandlimit import basis_band_energy

    # (a) 连续域判据能抓到超 Nyquist 的 6Hz
    e6 = basis_band_energy([6.0], np.array([[1.0, 0.0, 0.0]]), fps, 0.5)
    # (b) 但采样序列**测不到** 6Hz（混叠回 2Hz，落在安全带内）——显式记录局限
    P6 = np.stack([np.sin(2 * np.pi * 6.0 * t), np.zeros(T), np.zeros(T)], axis=1)
    a6 = aliasing_score(P6, fps, 0.5)
    # (c) 3Hz 落在 (f_safe, Nyquist] → 采样可测，带限后归零
    P3 = np.stack([np.sin(2 * np.pi * 3.0 * t), np.zeros(T), np.zeros(T)], axis=1)
    a3 = aliasing_score(P3, fps, 0.5)
    Q3, nd = bandlimit_sampled_track(P3, fps, 0.5)
    a3b = aliasing_score(Q3, fps, 0.5)
    # (d) 1Hz 合法运动不应被削
    P1 = np.stack([np.sin(2 * np.pi * 1.0 * t), np.zeros(T), np.zeros(T)], axis=1)
    Q1, nd1 = bandlimit_sampled_track(P1, fps, 0.5)
    keep = float(np.abs(Q1 - P1).max())

    ok = (e6 > 0.99 and a6 < 1e-6 and a3 > 0.9 and a3b < 1e-6
          and nd > 0 and nd1 == 0 and keep < 1e-12)
    check("T6 Nyquist 采样", ok,
          f"连续域判据抓到 6Hz 超带能量={e6:.4f}；采样序列对 6Hz 读数={a6:.2e}"
          f"（混叠回 2Hz，落在带内 → 采样后测不到，必须靠系数阶段拦）；"
          f"3Hz 混叠能量 {a3:.3f} → 带限后 {a3b:.2e}（删 {nd} 频点）；"
          f"1Hz 未改动（Δ={keep:.1e}，删 {nd1} 点）")


# ------------------------------------------------------------------ 7 遮挡
def t7_occlusion() -> None:
    view = look_at((0, 0, 4), (0, 0, 0), H=128, W=128, fov_deg=45)
    C = np.array([[0.0, 0.0, 1.2], [0.55, 0.0, 0.2], [-0.55, 0.0, -0.8]])
    R = np.array([0.25, 0.25, 0.25])
    ids = [0, 1, 2]
    order = visible_order(view, C, R, ids)
    res = rasterize_spheres(view, C, R, ids)
    # 每个球投影中心处的 ID 应为该球（未被更近的球遮住时）
    uv, z, _ = __import__("mgs.rendering.projection", fromlist=["project"]).project(view, C)
    hits = []
    for k, (u, v) in enumerate(uv):
        hits.append(int(res.ids[int(round(v)), int(round(u))]))
    ok = order == [0, 1, 2] and hits == [0, 1, 2] and res.coverage > 0.01
    check("T7 深度/遮挡顺序", ok,
          f"解析近→远顺序={order}；光栅化中心像素 ID={hits}；覆盖率={res.coverage:.3f}")


# ------------------------------------------------------------------ 8 性能
def t8_performance() -> None:
    w = SCENES["person_walk"]()
    cfg = CompileConfig()
    t0 = time.perf_counter()
    w = compile_world(w, cfg)
    t_compile = time.perf_counter() - t0

    calls = {"eigh": 0, "svd": 0, "det": 0, "eigvalsh": 0}
    orig = {k: getattr(np.linalg, k) for k in calls}

    def wrap(k):
        f = orig[k]

        def g(*a, **kw):
            calls[k] += 1
            return f(*a, **kw)
        return g
    for k in calls:
        setattr(np.linalg, k, wrap(k))
    try:
        t1 = time.perf_counter()
        frames = render_frames(w, cfg)
        t_render = time.perf_counter() - t1
    finally:
        for k, f in orig.items():
            setattr(np.linalg, k, f)
    per_frame = t_render / max(cfg.frames, 1)
    ok = (sum(calls.values()) == 0 and per_frame < 0.05 and len(frames) == cfg.frames)
    check("T8 不新增逐帧全局计算", ok,
          f"渲染 {cfg.frames} 帧期间 linalg 调用（eigh/svd/det/eigvalsh）="
          f"{sum(calls.values())}（必须 0）；逐帧 {per_frame*1000:.2f}ms（<50ms）；"
          f"编译一次 {t_compile*1000:.1f}ms")


# ------------------------------------------------------------------ 9 视觉
def t9_visual() -> None:
    """视觉结构回归（草稿级）。

    ★ 范围说明（必须写清楚）：设计稿 §8 的"同预算下与 G3 对比"需要 G3 的输出，
      本仓库当前没有，所以**这一项不是 G3 对比**，只是草稿渲染器的回归闸门：
      覆盖率区间 / 帧间面积稳定性 / 质心加加速度（jerk）/ 深度-面积一致性。
      拿它当"视觉质量已验证"是错的。
    """
    cfg = CompileConfig()
    rows, areas = [], {}
    cont_ok = True
    for key, fn in SCENES.items():
        w = compile_world(fn(), cfg)
        frames = render_frames(w, cfg, subjects_only=True)
        cov = np.array([f.coverage for f in frames])
        areas[key] = np.array([float((f.ids >= 0).sum()) for f in frames])
        # 连续性判据 1：事件边界 C²（位置/速度/加速度跳变）
        ents = sorted({int(ev.entity) for ev in w.events})
        g = fill_gaps(build_graph(w.events, len(w.entities)), ents)
        rep = g.boundary_report(tol=1e-9)
        # 连续性判据 2：不出现"瞬移"——逐帧位移不得超过 0.35 倍场景尺度
        scale = max(w.scene_scale(), 1e-9)
        dmax = max((float(np.linalg.norm(np.diff(P, axis=0), axis=1).max())
                    if len(P) > 1 else 0.0) for P in w.tracks.values()) \
            if w.tracks else 0.0
        no_teleport = dmax <= 0.35 * scale
        cont_ok = cont_ok and bool(rep["c2_ok"] > 0.5) and no_teleport
        rows.append((key, float(cov.mean()),
                     float(cov.std() / max(cov.mean(), 1e-9)), dmax / scale,
                     rep["dpos"], rep["dvel"]))
        print(f"       {key:14s} 主体覆盖率={cov.mean():.4f} "
              f"面积波动={cov.std()/max(cov.mean(),1e-9):.3f} "
              f"逐帧位移/尺度={dmax/scale:.3f} "
              f"边界Δpos={rep['dpos']:.1e} Δvel={rep['dvel']:.1e} "
              f"面积 {areas[key][0]:.0f}->{areas[key][-1]:.0f}px")

    # 退化基线（仅供参考，不作为判据）：三段运动压成共线、不修复
    deg = scene_apple_roll()
    for ev in deg.events:
        ev.p1 = ev.p0 + (ev.p1 - ev.p0) * np.array([1.0, 0.0, 0.0])
    dw = compile_world(deg, CompileConfig(allow_repair=False))
    darea = np.array([float((f.ids >= 0).sum())
                      for f in render_frames(dw, cfg, subjects_only=True)])

    a = areas["apple_roll"]
    shrink = a[0] > a[-1] * 1.03
    ok = (all(0.001 < c < 0.60 for _, c, _, _, _, _ in rows)
          and all(s < 0.60 for _, _, s, _, _, _ in rows)
          and cont_ok and shrink)
    check("T9 视觉结构回归（草稿级）", ok,
          f"四场景主体覆盖率∈(0.001,0.60)、面积波动<0.60、事件边界 C² 且无瞬移；"
          f"苹果滚落面积 {a[0]:.0f}→{a[-1]:.0f}px 收缩>3%：{shrink}；"
          f"共线退化基线（仅参考）{darea[0]:.0f}→{darea[-1]:.0f}px。"
          f"★ 非 G3 对比，只是渲染器回归闸门")


# ------------------------------------------------------------------ 附加：repair
def t10_repair() -> None:
    w = scene_apple_roll()
    # 人为把三段运动压成共线 → q_dir 必须为 0
    for ev in w.events:
        ev.p1 = ev.p0 + (ev.p1 - ev.p0) * np.array([1.0, 0.0, 0.0])
    d0 = evaluate_geometry_contracts(w, CompileConfig())
    cfg = CompileConfig()
    w = compile_world(w, cfg)
    d1 = w.diagnostics
    th = w.contract.thresholds
    ok = (d0["q_dir"] < 1e-6 and d1["q_dir"] > th.direction_floor
          and any("repair_motion_direction_basis" in r for r in w.repairs))
    check("T10 三维方向修复生效（附加）", ok,
          f"q_dir {d0['q_dir']:.2e} → {d1['q_dir']:.4f}"
          f"（floor={th.direction_floor:.4f}）；repairs={w.repairs}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--only", default="", help="只跑某几项，如 1,5,6")
    args = ap.parse_args()

    if args.calibrate:
        do_calibrate()
        return 0

    th = load_thresholds()
    if not th.ready():
        print("[mgs] 阈值未标定，先跑 --calibrate", flush=True)
        do_calibrate()
        th = load_thresholds()
    print(f"[mgs] thresholds={th.as_dict()}\n", flush=True)

    tests = [("1", t1_direction_span), ("2", t2_occupancy), ("3", t3_kls_layout),
             ("4", t4_affine), ("5", t5_c2), ("6", t6_sampling),
             ("7", t7_occlusion), ("8", t8_performance), ("9", t9_visual),
             ("10", t10_repair)]
    want = {s.strip() for s in args.only.split(",") if s.strip()}
    for k, fn in tests:
        if want and k not in want:
            continue
        try:
            fn()
        except Exception as e:
            import traceback
            traceback.print_exc()
            check(f"T{k} 异常", False, f"{type(e).__name__}: {e}")

    npass = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f"\n=== {npass}/{total} PASS ===", flush=True)
    for name, ok, _ in RESULTS:
        if not ok:
            print(f"  FAIL: {name}", flush=True)
    return 0 if npass == total else 1


if __name__ == "__main__":
    sys.exit(main())
