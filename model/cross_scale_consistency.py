#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""G7 · DTCWPT / 金字塔跨尺度一致性诊断（只读，2026-11-30）。

按 GPT 指导检查两件事，但**不做训练约束**：
1. 分区能量可加性：Tile/Halo 分区后，局部 DTCWPT 能量汇总是否与整体一致；
   Halo 重叠若按 tile 直接相加会重复计数，本模块同时给出 naive 与覆盖校正残差。
2. 跨尺度边界一致性：各级 DTCWPT 高频能量图的 Tile 边界跳变是否稳定；
   若某级边界跳变异常上升，说明分块/金字塔在该尺度丢了结构连续性。

不宣称物理守恒；这里借用的是「分区求和 = 整体」的积分可加性与边界一致性结构。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

try:
    from wavelet_loss import dtc_energy, dtcwpt_pyramid_coeffs
except ImportError:  # pragma: no cover
    from .wavelet_loss import dtc_energy, dtcwpt_pyramid_coeffs

try:
    from raster_tile_x import TileBinner
except ImportError:  # pragma: no cover
    from .raster_tile_x import TileBinner


def _as_2d_field(x: torch.Tensor) -> torch.Tensor:
    """[B,C,T,H,W] / [B,C,H,W] / [B,H,W] -> [N,H,W]。"""
    if not torch.is_tensor(x):
        raise TypeError(f"field must be tensor, got {type(x).__name__}")
    if x.dim() == 5:
        return x.detach().float().reshape(-1, x.shape[-2], x.shape[-1])
    if x.dim() == 4:
        return x.detach().float().reshape(-1, x.shape[-2], x.shape[-1])
    if x.dim() == 3:
        return x.detach().float()
    if x.dim() == 2:
        return x.detach().float().unsqueeze(0)
    raise ValueError(f"unsupported field shape {tuple(x.shape)}")


@torch.no_grad()
def dtcwpt_energy_maps(x: torch.Tensor, levels: int = 3,
                       shift: int = 1) -> Dict[int, Dict[str, torch.Tensor]]:
    """返回 {level: {path: energy_map[N,h,w]}}，能量为复系数 A²+B²。"""
    field = _as_2d_field(x)
    pyr = dtcwpt_pyramid_coeffs(field, levels=int(levels), shift=int(shift))
    return {
        int(lvl): {path: dtc_energy(pair).detach()
                   for path, pair in bands.items()}
        for lvl, bands in pyr.items()
    }


def _high_band_map(maps: Dict[str, torch.Tensor]) -> torch.Tensor:
    """把某级所有非全低通子带能量相加，得到该级局部细节能量图。"""
    out = None
    for path, energy in maps.items():
        if all(ch == "L" for ch in path):
            continue
        out = energy if out is None else out + energy
    if out is None:
        first = next(iter(maps.values()))
        return torch.zeros_like(first)
    return out


@torch.no_grad()
def tile_energy_additivity(x: torch.Tensor, tile_hw: Tuple[int, int] = (4, 4),
                           levels: int = 3, shift: int = 1,
                           halo: int = 1) -> Dict[str, float]:
    """分区能量可加性：naive 与 halo 覆盖校正后的残差。

    naive：Σ_tile mean(E_tile) · area_tile/area_global（Halo 重叠会重复计数）。
    corrected：每个 tile 的能量先除以其 halo 覆盖次数再求和，理论应更接近整体。
    注意 DTCWPT 滤波有边界 padding，残差不会严格为 0；这里看的是相对量级。
    """
    field = _as_2d_field(x)
    H, W = field.shape[-2], field.shape[-1]
    grid = (1, H, W)
    binner = TileBinner(tile_hw=tile_hw, tile_t=1, halo=halo)
    items = [it for it in binner.bin(grid) if it.spatial_bounds[1] > it.spatial_bounds[0]
             and it.spatial_bounds[3] > it.spatial_bounds[2]]
    if not items:
        raise ValueError("no valid tiles for energy additivity")

    coverage = torch.zeros((H, W), dtype=torch.float32, device=field.device)
    for it in items:
        y0, y1, x0, x1 = it.halo_bounds
        coverage[y0:y1, x0:x1] += 1.0
    coverage = coverage.clamp_min(1.0)

    global_maps = dtcwpt_energy_maps(field, levels=levels, shift=shift)
    res_naive, res_corr = [], []
    detail = {}
    for lvl in range(1, int(levels) + 1):
        gm = global_maps[lvl]
        h, w = next(iter(gm.values())).shape[-2:]
        naive, corrected = 0.0, 0.0
        for it in items:
            y0, y1, x0, x1 = it.halo_bounds
            crop = field[..., y0:y1, x0:x1]
            local = dtcwpt_energy_maps(crop, levels=levels, shift=shift)[lvl]
            lh, lw = next(iter(local.values())).shape[-2:]
            if (lh, lw) != (h, w):
                local = {p: F.adaptive_avg_pool2d(e[None], (h, w))[0]
                         for p, e in local.items()}
            c_cov = F.adaptive_avg_pool2d(
                coverage[y0:y1, x0:x1].view(1, 1, y1 - y0, x1 - x0),
                (h, w)).clamp_min(1.0)[0, 0]
            for path, ge in gm.items():
                g_mean = float(ge.mean())
                le = local[path]
                naive += float(le.mean()) * (lh * lw) / max(1, h * w)
                corrected += float((le / c_cov).mean()) * (lh * lw) / max(1, h * w)
        g_total = float(sum(float(e.mean()) for e in gm.values()))
        n_total = max(len(gm), 1)
        # 逐带残差求和太吵，这里用各带平均能量的总体口径，另给细节带单独一项。
        res_naive.append(abs(naive / n_total - g_total / n_total)
                         / max(g_total / n_total, 1e-8))
        res_corr.append(abs(corrected / n_total - g_total / n_total)
                        / max(g_total / n_total, 1e-8))
        detail[f"level{lvl}_naive_res"] = res_naive[-1]
        detail[f"level{lvl}_corrected_res"] = res_corr[-1]

    # 细节带单独口径：只看高频能量，避免 LL 主导掩盖接缝问题。
    for lvl in range(1, int(levels) + 1):
        g_detail = float(_high_band_map(global_maps[lvl]).mean())
        detail[f"level{lvl}_global_detail_energy"] = g_detail
    detail["mean_naive_res"] = sum(res_naive) / len(res_naive)
    detail["mean_corrected_res"] = sum(res_corr) / len(res_corr)
    detail["halo_double_count_gain"] = (detail["mean_naive_res"]
                                        / max(detail["mean_corrected_res"], 1e-8))
    detail["n_tiles"] = float(len(items))
    return detail


@torch.no_grad()
def scalar_boundary_jump(energy: torch.Tensor,
                         tile_hw: Tuple[int, int] = (4, 4)) -> Dict[str, float]:
    """标量能量图的 Tile 边界跳变 / 内部跳变比。"""
    e = energy.detach().float()
    if e.dim() == 2:
        e = e.unsqueeze(0)
    if e.dim() != 3:
        raise ValueError(f"energy map must be [N,h,w] or [h,w], got {tuple(e.shape)}")
    N, h, w = e.shape
    em = e.mean(dim=0)
    binner = TileBinner(tile_hw=tile_hw, tile_t=1, halo=0)
    items = [it for it in binner.bin((1, h, w))
             if it.spatial_bounds[1] > it.spatial_bounds[0]
             and it.spatial_bounds[3] > it.spatial_bounds[2]]
    bnd, inner = [], []
    for it in items:
        y0, y1, x0, x1 = it.spatial_bounds
        if y1 - y0 >= 2 and x1 - x0 >= 2:
            bnd.append((em[y0:y1 - 1, x1 - 1] - em[y0:y1 - 1, x0]).abs().mean())
            bnd.append((em[y1 - 1, x0:x1] - em[y0, x0:x1]).abs().mean())
            inner.append((em[y0:y1 - 1, x0:x1 - 1] - em[y0:y1 - 1, x0 + 1:x1]).abs().mean())
            inner.append((em[y0:y1 - 1, x0:x1 - 1] - em[y0 + 1:y1, x0:x1 - 1]).abs().mean())
    if not bnd or not inner:
        return {"boundary_jump": 0.0, "internal_jump": 0.0,
                "boundary_jump_ratio": 0.0, "valid": False}
    b = torch.stack(bnd).mean()
    i = torch.stack(inner).mean()
    return {
        "boundary_jump": float(b),
        "internal_jump": float(i),
        "boundary_jump_ratio": float(b / i.clamp_min(1e-8)),
        "valid": float(i) > 1e-10,
    }


@torch.no_grad()
def cross_scale_boundary_consistency(x: torch.Tensor,
                                     levels: int = 3,
                                     tile_hw: Tuple[int, int] = (4, 4),
                                     shift: int = 1) -> Dict[str, float]:
    """各级 DTCWPT 细节能量图的边界跳变稳定性。"""
    maps = dtcwpt_energy_maps(x, levels=levels, shift=shift)
    out: Dict[str, float] = {}
    valid_ratios: List[Tuple[int, float]] = []
    for lvl in range(1, int(levels) + 1):
        energy = _high_band_map(maps[lvl])
        scale = max(1, 2 ** (lvl - 1))
        th = max(1, int(tile_hw[0]) // scale)
        tw = max(1, int(tile_hw[1]) // scale)
        score = scalar_boundary_jump(energy, (th, tw))
        out[f"level{lvl}_boundary_jump"] = score["boundary_jump"]
        out[f"level{lvl}_boundary_jump_ratio"] = score["boundary_jump_ratio"]
        out[f"level{lvl}_valid"] = 1.0 if score["valid"] else 0.0
        if score["valid"]:
            valid_ratios.append((lvl, score["boundary_jump_ratio"]))
    drifts = []
    for (prev_lvl, a), (lvl, b) in zip(valid_ratios, valid_ratios[1:]):
        if lvl != prev_lvl + 1:
            continue
        drift = abs(a - b) / max(a, b, 1e-8)
        drifts.append(drift)
        out[f"level{prev_lvl}_to_level{lvl}_drift"] = drift
    out["n_valid_levels"] = float(len(valid_ratios))
    out["max_cross_scale_drift"] = max(drifts) if drifts else 0.0
    out["mean_cross_scale_drift"] = sum(drifts) / len(drifts) if drifts else 0.0
    return out
