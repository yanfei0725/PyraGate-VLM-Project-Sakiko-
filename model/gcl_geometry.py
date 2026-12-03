#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HSTA-R GCL — Geometric Consistency Layer（独立只读诊断分支，2026-11-30）。

依据 GPT 指导：把格林/高斯散度/斯托克斯三定理的**边界抵消结构**借到 RasterTile-X
与 Structure Strand 做几何一致性诊断。**不是物理守恒约束，不进训练 loss，不改基线。**

重要声明（GPT 原话纪律）：
- 对普通特征张量不能宣称满足物理通量守恒；这里借鉴的是"相邻 Tile 公共边界
  外法向相反 → 场一致时通量抵消"的数学结构。
- 视频真实运动不要求散度为零（形变/靠近/遮挡都产生非零散度），**禁止**简单加
  L_div=||∇·v||² 去压制真实运动。本模块只输出诊断量。
- 时间轴量纲与空间不同，不做时空等权积分；只做每帧的 2D 空间诊断。

G0 张量定义：v: [B,T,H,W,2] (vx,vy)，定义在 latent 网格；tile 由 TileBinner 给。
G1 离散一阶中心差分散度/旋度。
G2 公共边界通量抵消：Σ_tile ∮_{∂D_i} F·n_i ds ≈ 外边界通量（高斯定理离散版）；
   内部边界贡献应抵消。
G3 旋度-环量：Σ_region curl ≈ 边界环量（斯托克斯离散版）。
G4 不同 tile 划分下 GB_score / CURL_score 应稳定（重点：不依赖任意分块位置）。
G5 区分力：平滑场 vs 注入接缝伪影的场，指标应有显著差。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch

try:
    from raster_tile_x import TileBinner
except ImportError:  # pragma: no cover
    from .raster_tile_x import TileBinner


# ---------------------------------------------------------------------------
# G1 · 离散散度 / 旋度（中心差分，边界用一侧差分）
# ---------------------------------------------------------------------------
def discrete_div_curl(v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """v: [B,T,H,W,2] (vx,vy) -> div, curl 各 [B,T,H,W]。"""
    vx, vy = v[..., 0], v[..., 1]
    # np.gradient 风格中心差分：内部 (f[x+1]-f[x-1])/2；边界单边
    def d(axis, t):
        nd = t.dim()   # vx/vy 是 4D [B,T,H,W]，切片须按实际维度生成
        t_pad_l = t.narrow(axis, 0, 1)
        t_pad_r = t.narrow(axis, t.shape[axis] - 1, 1)
        # 内部中心差分 (f[x+1]-f[x-1])/2；边界用单边差分
        dd = (torch.roll(t, -1, dims=axis) - torch.roll(t, 1, dims=axis)) * 0.5
        sl0 = [slice(None)] * nd; sl0[axis] = 0
        sl1 = [slice(None)] * nd; sl1[axis] = -1
        dd = dd.clone()
        dd[tuple(sl0)] = (t.narrow(axis, 1, 1) - t_pad_l).squeeze(axis)
        dd[tuple(sl1)] = (t_pad_r - t.narrow(axis, t.shape[axis] - 2, 1)).squeeze(axis)
        return dd

    dvx_dx = d(2, vx)   # H 轴作为 x
    dvy_dy = d(3, vy)   # W 轴作为 y
    dvy_dx = d(2, vy)
    dvx_dy = d(3, vx)
    div = dvx_dx + dvy_dy
    curl = dvy_dx - dvx_dy
    return div, curl


# ---------------------------------------------------------------------------
# G2 · 高斯定理离散版：Σ_tile 边界通量 vs 全局散度积分
# ---------------------------------------------------------------------------
def tile_boundary_flux(v: torch.Tensor, binner: TileBinner,
                       grid: Tuple[int, int, int]) -> Dict[str, float]:
    """对每个 tile 计算边界通量，并度量公共边界两侧法向通量的抵消程度。

    坐标约定（容易搞错，2026-11-30 修正）：
    - v 为 [B,T,H,W,2]，dim(-2)=H 记作 x 轴、配 vx；dim(-1)=W 记作 y 轴、配 vy。
    - TileWorkItem.spatial_bounds=(y0,y1,x0,x1) 里 y 对应 H、x 对应 W，
      与 vx/vy 的命名相反，因此这里一律按"轴0=H 用 vx、轴1=W 用 vy"处理。

    返回：
    - total_flux：Σ_tile Σ_cell forward_divergence（分块高斯左端）
    - external_flux：全局外边界净通量 (vx[H-1]-vx[0]) + (vy[W-1]-vy[0])
    - gauss_identity_residual：total - external，离散恒等式残差（应≈0）
    - internal_cancel_residual：每条公共边界两侧**各自独立估计**的外法向通量
      代数和的绝对值之和。场连续时两侧估计相消；接缝伪影时该值显著上升，
      因此比 gauss_identity_residual 有区分力（后者对任意场恒为 0）。
    - boundary_flux_abs：所有 tile 四条边 |通量| 之和，用作归一化分母。
    """
    B, T, H, W, _ = v.shape
    items = binner.bin(grid)
    div = forward_divergence(v)   # 与全局散度同格式（守恒型）
    vx, vy = v[..., 0], v[..., 1]
    total = 0.0
    boundary_abs = 0.0
    edge_records = []
    for it in items:
        y0, y1, x0, x1 = it.spatial_bounds   # y0:y1 -> dim2(H), x0:x1 -> dim3(W)
        t0, t1 = it.frame_range
        if y1 <= y0 or x1 <= x0:
            continue
        fl = float(div[:, t0:t1, y0:y1, x0:x1].sum())
        total += fl
        for t in range(t0, t1):
            # 轴0(H)：法向 -x 在 y0, +x 在 y1-1；通量分量 vx
            e_left  = -vx[:, t, y0,     x0:x1]
            e_right =  vx[:, t, y1 - 1, x0:x1]
            # 轴1(W)：法向 -y 在 x0, +y 在 x1-1；通量分量 vy
            e_top    = -vy[:, t, y0:y1, x0    ]
            e_bottom =  vy[:, t, y0:y1, x1 - 1]
            boundary_abs += (float(e_left.abs().sum()) + float(e_right.abs().sum())
                             + float(e_top.abs().sum()) + float(e_bottom.abs().sum()))
            edge_records.append((t, y0, y1, x0, x1,
                                 e_left, e_right, e_top, e_bottom))
    # 外边界净通量：望远镜求和格式，与 forward_divergence 完全同一离散格式
    external = 0.0
    for t in range(T):
        external += float(vx[:, t, H - 1, :].sum()) - float(vx[:, t, 0, :].sum())
        external += float(vy[:, t, :, W - 1].sum()) - float(vy[:, t, :, 0].sum())
    # 公共边界配对：A 的 +法向边 与 B 的 -法向边，坐标线相同且覆盖区间相同
    key_h, key_w = {}, {}
    for (t, y0, y1, x0, x1, e_left, e_right, e_top, e_bottom) in edge_records:
        key_h.setdefault((t, y1, x0, x1), []).append(e_right)  # A 的 H 轴正向边
        key_h.setdefault((t, y0, x0, x1), []).append(e_left)   # B 的 H 轴负向边
        key_w.setdefault((t, x1, y0, y1), []).append(e_bottom) # A 的 W 轴正向边
        key_w.setdefault((t, x0, y0, y1), []).append(e_top)    # B 的 W 轴负向边
    residual = 0.0
    for dic in (key_h, key_w):
        for vals in dic.values():
            if len(vals) == 2:   # 恰被两个 tile 共享的内边界
                residual += float((vals[0] + vals[1]).abs().sum())
    return {
        "total_flux": total,
        "external_flux": external,
        "gauss_identity_residual": total - external,
        "internal_cancel_residual": residual,
        "boundary_flux_abs": boundary_abs,
        "n_tiles": len(items),
    }


def forward_divergence(v: torch.Tensor) -> torch.Tensor:
    """守恒型（有限体积）前向差分散度：div[i,j]=vx[i+1,j]-vx[i,j]+vy[i,j+1]-vy[i,j]。

    与 tile_boundary_flux 的边界通量用同一套离散格式，保证离散高斯定理
    Σ_tile ∮F·n = Σ_cells div 严格成立（望远镜相消）。诊断用，非物理守恒约束。
    """
    vx, vy = v[..., 0], v[..., 1]
    div = torch.zeros_like(vx)
    # 内部前向差分；边缘格保持 0。望远镜相消后 Σdiv = (右-左)+(下-上) = 外边界净通量，
    # 不再额外加边界闭合项（否则边界被重复计算）。
    div[..., :-1, :] += vx[..., 1:, :] - vx[..., :-1, :]
    div[..., :, :-1] += vy[..., :, 1:] - vy[..., :, :-1]
    return div


def divergence_integral(v: torch.Tensor) -> float:
    """全局散度面积分 = 守恒型 div 求和（高斯定理左端，与通量同格式）。"""
    return float(forward_divergence(v).sum())


# ---------------------------------------------------------------------------
# G3 · 斯托克斯离散版：区域旋度和 vs 边界环量
# ---------------------------------------------------------------------------
def tile_curl_circulation(v: torch.Tensor, binner: TileBinner,
                          grid: Tuple[int, int, int]) -> Dict[str, float]:
    """每 tile：Σcurl（面）vs 环量（边），用严格对偶的离散外微分格式。

    坐标约定同 tile_boundary_flux：轴0=H 配 vx，轴1=W 配 vy。
    格林定理 ∮(vx dH + vy dW) = ∫(∂vy/∂H - ∂vx/∂W)dA。沿逆时针路径：
    - H 轴最大边(y1-1, 沿 W 轴 +dW) 贡献 +vy，最小边(y0, -dW) 贡献 -vy；
    - W 轴最小边(x0, 沿 H 轴 +dH) 贡献 +vx，最大边(x1-1, -dH) 贡献 -vx。
    对偶地，角点 curl[i,j] = (vy[i+1,j]-vy[i,j]) - (vx[i,j+1]-vx[i,j])，
    角点区域 [y0:y1-1, x0:x1-1] 求和与上述环量望远镜严格相等。
    """
    B, T, H, W, _ = v.shape
    items = binner.bin(grid)
    vx, vy = v[..., 0], v[..., 1]
    # 角点 curl：[B,T,H-1,W-1]，与环量严格对偶
    curl_corner = (vy[..., 1:, :-1] - vy[..., :-1, :-1]) \
                - (vx[..., :-1, 1:] - vx[..., :-1, :-1])
    curl_sum = 0.0
    circ_sum = 0.0
    for it in items:
        y0, y1, x0, x1 = it.spatial_bounds
        t0, t1 = it.frame_range
        if y1 <= y0 or x1 <= x0:
            continue
        for t in range(t0, t1):
            curl_sum += float(curl_corner[:, t, y0:y1 - 1, x0:x1 - 1].sum())
            # 角点对偶路径：端点与 curl_corner 的角点区域 [y0:y1-1, x0:x1-1] 对齐，
            # 即 j 取 x0..x1-2、i 取 y0..y1-2，才与 curl 面积分望远镜严格相等。
            circ_sum += float(vy[:, t, y1 - 1, x0:x1 - 1].sum())   # H 轴最大边，+dW
            circ_sum -= float(vx[:, t, y0:y1 - 1, x1 - 1].sum())   # W 轴最大边，-dH
            circ_sum -= float(vy[:, t, y0, x0:x1 - 1].sum())       # H 轴最小边，-dW
            circ_sum += float(vx[:, t, y0:y1 - 1, x0].sum())       # W 轴最小边，+dH
    return {
        "curl_area_sum": curl_sum,
        "boundary_circulation": circ_sum,
        "stokes_gap": abs(curl_sum - circ_sum),
        "n_tiles": len(items),
    }


# ---------------------------------------------------------------------------
# G4/G5 · 边界一致性评分 + 分块稳定性 + 伪影区分力
# ---------------------------------------------------------------------------
def boundary_consistency_score(v: torch.Tensor, grid: Tuple[int, int, int],
                               tile_hw=(4, 4)) -> Dict[str, float]:
    """综合评分：内部边界抵消残差（相对整体通量）+ 旋度/环量 gap。"""
    binner = TileBinner(tile_hw=tile_hw, tile_t=1, halo=1)
    flux = tile_boundary_flux(v, binner, grid)
    stokes = tile_curl_circulation(v, binner, grid)
    # 归一化用"所有 tile 边界绝对通量之和"，而非净通量：
    # 净通量可能接近 0（如闭合场），会让 ratio 无意义地爆炸；
    # 边界绝对量才是与公共边界残差同量纲的稳健尺度。
    denom = max(flux["boundary_flux_abs"], 1e-6)
    return {
        "gauss_cancel_ratio": abs(flux["internal_cancel_residual"]) / denom,
        "gauss_identity_residual": flux["gauss_identity_residual"],
        "stokes_gap_ratio": stokes["stokes_gap"] / (abs(stokes["curl_area_sum"]) + 1e-6),
        "div_integral": divergence_integral(v),
        "total_flux": flux["total_flux"],
        "external_flux": flux["external_flux"],
    }
