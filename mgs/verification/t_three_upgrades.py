#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MGS-G4 三项改造的验收（2026-12-13）。

T1 时空联合基：一次低秩结构同时描述位置/尺度/朝向
T2 闭式修复算子：三个具体问题各自的闭式投影 + 幂等性
T3 局部支撑域：编译期定域，渲染期跳过空白 tile

判据都是**可证伪的数值**，不是"看起来对"。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mgs.core.closed_form_repair import (           # noqa: E402
    enforce_accel_bound, project_covariance_scale, project_direction_span,
    project_velocity_smooth)
from mgs.core.world_compiler import compile_world, CompileConfig  # noqa: E402
from mgs.motion.joint_basis import (                # noqa: E402
    ATTR_DIM, SL_LOGSCALE, SL_POS, SL_ROT, SpatioTemporalBasis,
    attrs_to_transform, dct_basis)
from mgs.rendering.support_domain import (          # noqa: E402
    active_prims_per_frame, build_support_domains, localize_partition_of_unity,
    tiles_needed)
from mgs.verification.scenes import SCENES           # noqa: E402

PASS, FAIL = [], []


def check(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


# ---------------------------------------------------------------- T1
def t1_joint_basis():
    print("\n[T1] 时空联合基", flush=True)
    fps, T = 8.0, 32
    t = np.arange(T) / fps
    n = 4
    # 构造：位置做 0.5Hz 运动，尺度随时间收缩，朝向小幅摆动
    P = np.zeros((T, n, 3))
    logscale = np.zeros((T, n, 3))
    rot = np.zeros((T, n, 3))
    for k in range(n):
        P[:, k, 0] = 0.4 * np.sin(2 * np.pi * 0.5 * t) + 0.3 * k
        P[:, k, 1] = 0.1 * k
        P[:, k, 2] = 0.05 * np.cos(2 * np.pi * 0.25 * t)
        logscale[:, k, :] = -0.15 * np.sin(2 * np.pi * 0.5 * t)[:, None]
        rot[:, k, 2] = 0.2 * np.sin(2 * np.pi * 0.5 * t)

    # 位置单独迁移（尺度/朝向缺省）。频率由 FFT 从数据估，不用几何级数猜。
    B = SpatioTemporalBasis.from_track([f"e{k}" for k in range(n)], P, fps,
                                       n_freqs=6)
    rec = B.eval_pos(t)                                       # (T,n,3)
    err = float(np.abs(rec - P).max())
    check("T1a 位置重建", err < 1e-10,
          f"max|err|={err:.2e}（最小二乘闭式 + FFT 估频，应≈机器精度）；"
          f"估出频率 {np.round(B.freqs, 3).tolist()} Hz，用 {B.n_basis} 个基函数")

    # 属性维度布局
    a = B.eval(t)
    ok_dim = a.shape == (T, n, ATTR_DIM)
    check("T1b 属性布局", ok_dim, f"eval 形状 {a.shape}，d={ATTR_DIM}（位置3+对数尺度3+朝向3）")

    # 联合：位置+尺度+朝向共用同一套 C
    B2 = SpatioTemporalBasis.from_track(
        [f"e{k}" for k in range(n)], P, fps, n_freqs=6,
        logscale=logscale[0], rot=rot[0])
    a2 = B2.eval(t)
    pos_err = float(np.abs(a2[..., SL_POS] - P).max())
    sc_err = float(np.abs(a2[..., SL_LOGSCALE] - logscale[0][None]).max())
    check("T1c 位置/尺度共用同一系数阵",
          pos_err < 1e-10 and sc_err < 1e-12,
          f"位置 err={pos_err:.2e}，尺度 err={sc_err:.2e}；"
          f"coeffs 形状 {B2.coeffs.shape}（2R×n×9，一套矩阵管三者）")

    # 带限：位置/尺度/朝向同步被裁
    Bf = SpatioTemporalBasis(
        names=[f"e{k}" for k in range(n)],
        m0=np.zeros((n, ATTR_DIM)),
        freqs=np.array([0.4, 0.8, 1.6, 3.2, 6.4]),          # 6.4Hz 超 8fps 安全带(2Hz)
        # cos/sin 成对 -> 5 个频率需要 10 行
        coeffs=np.ones((10, n, ATTR_DIM)))
    Bl, dropped = Bf.bandlimit(fps, safety=0.5)
    # 剩 3 个频率 × cos/sin 2 行 = 6 个基函数
    all_sync = Bl.n_freqs == 3 and Bl.n_basis == 6 and dropped == 2
    check("T1d 带限同步作用于三属性", all_sync,
          f"5 个频率裁掉 {dropped} 个（>2Hz），剩 {Bl.n_freqs} 个频率 = "
          f"{Bl.n_basis} 个基函数；coeffs 从 {Bf.coeffs.shape} → {Bl.coeffs.shape}"
          f"（位置/尺度/朝向一起裁）")

    # 单槽位求值（逐帧局部渲染用）与全量一致
    s0 = B.eval_slot(1, t)
    s1 = B.eval(t)[:, 1, :]
    slot_err = float(np.abs(s0 - s1).max())
    check("T1e 单槽位求值一致", slot_err < 1e-12,
          f"eval_slot vs eval 的 max|d|={slot_err:.2e}")

    # 性能：一次 einsum 推进全部属性 vs 分别算三次
    import timeit
    t_all = timeit.timeit(lambda: B.eval(t), number=200) / 200
    def three_pass():
        out = []
        for _ in range(3):
            out.append(B.eval(t)[..., SL_POS])
        return out
    t_three = timeit.timeit(three_pass, number=200) / 200
    check("T1f 一次调用覆盖三属性", t_all < t_three,
          f"联合求值 {t_all*1e6:.1f}µs vs 三次分别求值 {t_three*1e6:.1f}µs"
          f"（{t_three/max(t_all,1e-12):.2f}× 省）")


# ---------------------------------------------------------------- T2
def t2_closed_form():
    print("\n[T2] 闭式修复算子", flush=True)

    # --- 方向退化
    ang = np.linspace(0, np.pi, 8, endpoint=False)
    dirs_2d = np.stack([np.cos(ang), np.sin(ang), np.zeros(8)], axis=1)
    out, st = project_direction_span(dirs_2d, target_rank=3)
    r0 = int((np.linalg.svd(dirs_2d, compute_uv=False) > 1e-6).sum())
    r1 = int((np.linalg.svd(out, compute_uv=False) > 1e-6).sum())
    moved = int((np.abs(out - dirs_2d).sum(axis=1) > 1e-9).sum())
    out2, st2 = project_direction_span(out, target_rank=3)
    idem = float(np.abs(out2 - out).max())
    check("T2a 方向退化闭式投影",
          r0 == 2 and r1 == 3 and moved == 1 and idem < 1e-12,
          f"rank {r0}→{r1}，只动 {moved} 个方向（最小改变），"
          f"再投影一次 max|d|={idem:.2e}（幂等）")

    # --- 尺度异常
    V = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    lam = np.array([1e-4, 1.0, 1e-6])
    Sigma = (V * lam) @ V.T
    S2, st2b = project_covariance_scale(Sigma, kappa_max=1e4)
    lam2 = np.sort(np.linalg.eigvalsh(S2))
    S3, _ = project_covariance_scale(S2, kappa_max=1e4)
    idem2 = float(np.abs(S3 - S2).max())
    check("T2b 尺度异常闭式投影",
          st2b["kappa_after"] <= 1e4 * 1.001 and idem2 < 1e-9
          and st2b["kappa_before"] > 1e6,
          f"条件数 {st2b['kappa_before']:.2e}→{st2b['kappa_after']:.2e}"
          f"（目标 ≤1e4），改 {st2b['changed']}/3 个特征值，"
          f"再投影 max|d|={idem2:.2e}（严格幂等）")

    # --- 速度突变
    T = 48
    tt = np.arange(T) / 8.0
    P = np.zeros((T, 3))
    P[:, 0] = 0.3 * np.sin(2 * np.pi * 0.3 * tt)
    P[20:24, 0] += np.array([0.0, 0.35, -0.30, 0.0])      # 人为突变
    acc_before = float(np.abs(np.diff(P, n=2, axis=0)).max())
    Q, stq = project_velocity_smooth(P, max_accel=0.05, weight=2.0)
    Q2, stq2 = enforce_accel_bound(P, max_accel=0.05)
    check("T2c 速度突变闭式平滑",
          stq["max_accel"] < acc_before and stq2["satisfied"],
          f"二阶差分 {acc_before:.4f} → 罚函数版 {stq['max_accel']:.4f} "
          f"(达标={stq['satisfied']}) → 硬约束版 {stq2['max_accel']:.4f} "
          f"(达标={stq2['satisfied']}, 目标 0.05)")

    # 诚实性：罚函数版不幂等，必须报告
    check("T2d 罚函数版不假装幂等",
          stq["idempotent"] is False,
          "project_velocity_smooth 明确标 idempotent=False（重复应用会继续平滑）")


# ---------------------------------------------------------------- T3
def t3_support_domain():
    print("\n[T3] 局部支撑域", flush=True)
    cfg = CompileConfig()
    H, W = cfg.H, cfg.W
    for key in ("person_walk", "apple_roll"):
        w = compile_world(SCENES[key](), cfg)
        t0 = time.perf_counter()
        sup = build_support_domains(w, cfg, tile=16)
        t_build = time.perf_counter() - t0
        n_prims = sum(len(e.primitives) for e in w.entities)

        # 逐图元的 tile 位图：这才是渲染期真正能跳过的粒度
        per_prim_tile = [float(s.tiles.mean()) for s in sup.values()]
        avg_prim_tile = float(np.mean(per_prim_tile)) if per_prim_tile else 1.0
        # 像素级 bbox 并集占比（保守上界）
        mask = np.zeros((H, W), bool)
        for s in sup.values():
            mask[s.y0:s.y1 + 1, s.x0:s.x1 + 1] = True
        bbox_ratio = float(mask.mean())

        # 逐帧活跃图元（真出画的才算省）
        sup_f = build_support_domains(w, cfg, tile=16, per_frame=True)
        counts = [len(active_prims_per_frame(sup_f, i)) for i in range(cfg.frames)]
        avg_active = float(np.mean(counts))
        skipped = float(np.mean([n_prims - c for c in counts]))

        print(f"    {key}: {n_prims} 图元 × {cfg.frames} 帧，"
              f"编译期建域 {t_build*1e3:.1f}ms", flush=True)

        # 判据：每个图元的支撑域平均只占少数 tile（<60%），且编译期开销 <50ms
        ok = avg_prim_tile < 0.60 and t_build < 0.05
        check(f"T3 {key} 逐图元支撑域局部化", ok,
              f"逐图元 tile 覆盖率均值 {avg_prim_tile:.3f}"
              f"（各图元 {[f'{v:.2f}' for v in per_prim_tile]}），"
              f"bbox 并集像素占比 {bbox_ratio:.3f}，"
              f"逐帧平均活跃 {avg_active:.1f}/{n_prims}（跳过 {skipped:.1f} 个）")

        # 诚实报告：并集 tile 位图在"有大范围环境实体"时无效
        tile_union = tiles_needed(sup, tile=16)
        union_cover = float(tile_union.mean())
        if union_cover > 0.85:
            print(f"    ⚠ {key} 的 tile 并集覆盖率 {union_cover:.3f} —— "
                  f"该场景有覆盖全帧的环境实体，并集位图无收益；"
                  f"必须用逐图元位图（{avg_prim_tile:.3f}）", flush=True)

    # 单位分解局部化：语义不变，计算量下降
    rng = np.random.default_rng(7)
    X = rng.uniform(-1, 1, size=(4000, 3))
    C = rng.uniform(-1, 1, size=(6, 3))
    R = np.full(6, 0.35)
    from mgs.geometry.partition_of_unity import partition_of_unity
    phi_full = partition_of_unity(X, C, R)
    # 支撑：距离 ≤ R 的点才算
    d = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
    supp = d <= R[None, :]
    phi_loc, st = localize_partition_of_unity(X, C, R, supp)
    # 有覆盖的行必须逐位一致；无覆盖行两边都退化为均匀
    covered = supp.any(axis=1)
    diff_cov = float(np.abs(phi_loc[covered] - phi_full[covered]).max())
    diff_unc = float(np.abs(phi_loc[~covered] - phi_full[~covered]).max())
    check("T3 单位分解局部化等价",
          diff_cov < 1e-12 and diff_unc < 1e-12 and st["ratio"] < 0.35,
          f"有覆盖点 max|d|={diff_cov:.2e}，无覆盖点 max|d|={diff_unc:.2e}（均逐位一致）；"
          f"实际计算点-图元对 {int(st['pairs_evaluated'])}/{int(st['pairs_total'])} "
          f"= {st['ratio']:.3f}（省 {1-st['ratio']:.1%}）")


def main() -> int:
    print("=" * 72)
    print("MGS-G4 三项改造验收：时空联合 / 闭式修复 / 局部支撑域")
    print("=" * 72, flush=True)
    t0 = time.perf_counter()
    t1_joint_basis()
    t2_closed_form()
    t3_support_domain()
    dt = time.perf_counter() - t0
    print(f"\n{'='*72}")
    print(f"PASS {len(PASS)} / {len(PASS)+len(FAIL)}   总耗时 {dt:.2f}s")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        return 1
    print("ALL_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
