#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""G6 · Temporal Vector Field Analyzer（只读诊断，2026-11-30）。

这是 GPT GCL 指导里 TVFA 的落地版，**不进训练 loss、不改主干、不改 ckpt**。
输入可以是显式预测运动场，也可以由相邻帧 latent 生成正则化光流代理场；
后者只是诊断代理，不是物理光流真值。

约定与 gcl_geometry 一致：运动场 v 为 [B,T,H,W,2]，(...,0)=vx（H 轴），(...,1)=vy（W 轴）。
结构状态与 AST slot 区域都只做统计诊断，不回传任何梯度。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

try:
    from gcl_geometry import boundary_consistency_score, discrete_div_curl
except ImportError:  # pragma: no cover
    from .gcl_geometry import boundary_consistency_score, discrete_div_curl


def _central_grad(t: torch.Tensor, axis: int) -> torch.Tensor:
    """中心差分；边界用一侧差分。axis 是张量实际维度号。"""
    dd = (torch.roll(t, -1, dims=axis) - torch.roll(t, 1, dims=axis)) * 0.5
    sl0 = [slice(None)] * t.dim()
    sl_last = [slice(None)] * t.dim()
    sl0[axis] = 0
    sl_last[axis] = -1
    dd = dd.clone()
    dd[tuple(sl0)] = (t.narrow(axis, 1, 1) - t.narrow(axis, 0, 1)).squeeze(axis)
    dd[tuple(sl_last)] = (t.narrow(axis, -1, 1) - t.narrow(axis, -2, 1)).squeeze(axis)
    return dd


def _as_motion_field(x: torch.Tensor) -> torch.Tensor:
    """把常见布局统一成 [B,T,H,W,2]；无法识别则报错。"""
    if not torch.is_tensor(x):
        raise TypeError(f"motion must be tensor, got {type(x).__name__}")
    if x.dim() == 5 and x.shape[-1] == 2:
        return x
    if x.dim() == 4 and x.shape[-1] == 2:
        return x.unsqueeze(1)
    if x.dim() == 5 and x.shape[1] == 2:
        return x.permute(0, 2, 3, 4, 1)
    if x.dim() == 4 and x.shape[1] == 2:
        return x.permute(0, 2, 3, 1).unsqueeze(1)
    raise ValueError(f"unsupported motion shape {tuple(x.shape)}; "
                     "need [B,T,H,W,2]/[B,H,W,2]/[B,2,T,H,W]/[B,2,H,W]")


@torch.no_grad()
def motion_proxy_from_latents(prev: torch.Tensor, nxt: torch.Tensor,
                              lam: float = 1.0, clip: float = 2.0) -> torch.Tensor:
    """由相邻 latent 估计正则化光流代理场 [B,1,H,W,2]。

    采用亮度恒定约束的局部结构张量最小二乘：
        [Ix²+λ, IxIy; IxIy, Iy²+λ] · v = -[IxIt, IyIt]
    λ 防止纹理缺失处矩阵奇异。**这是诊断代理场，不声称等于真实光流。**
    """
    def _frame(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            if x.shape[2] < 2:
                raise ValueError("latent proxy needs T>=2, or pass 4D frames")
            return x[:, :, 0].float().mean(dim=1), x[:, :, -1].float().mean(dim=1)
        if x.dim() == 4:
            return x.float().mean(dim=1), None
        raise ValueError(f"unsupported latent shape {tuple(x.shape)}")

    i0, i1 = _frame(prev)
    i1_b, _ = _frame(nxt)
    if i1 is not None:
        # prev/nxt 都是 5D 时，nxt 用其首帧作为 prev 的后一帧
        i1 = i1_b
    else:
        i1 = i1_b
    mid = 0.5 * (i0 + i1)
    ix = _central_grad(mid, -2)
    iy = _central_grad(mid, -1)
    it = i1 - i0
    a = ix * ix + float(lam)
    b = ix * iy
    c = iy * iy + float(lam)
    det = (a * c - b * b).clamp_min(1e-6)
    r1, r2 = ix * it, iy * it
    vx = -((c * r1 - b * r2) / det)
    vy = -((-b * r1 + a * r2) / det)
    if clip > 0:
        vx, vy = vx.clamp(-clip, clip), vy.clamp(-clip, clip)
    return torch.stack((vx, vy), dim=-1).unsqueeze(1)


def _state_summary(state) -> Optional[Dict[str, float]]:
    if state is None:
        return None
    if isinstance(state, dict):
        for k in ("motion", "motion_field", "v"):
            if k in state and torch.is_tensor(state[k]):
                return {"norm_mean": float(state[k].float().abs().mean())}
        tensors = [v for v in state.values() if torch.is_tensor(v)]
        if not tensors:
            return None
        state = tensors[0]
    if not torch.is_tensor(state):
        return None
    return {
        "norm_mean": float(state.float().abs().mean()),
        "norm_std": float(state.float().std(unbiased=False)),
    }


def _slot_regions(ast_scene) -> Optional[torch.Tensor]:
    if ast_scene is None:
        return None
    if isinstance(ast_scene, dict):
        region = ast_scene.get("slot_region", ast_scene.get("region"))
    else:
        region = getattr(ast_scene, "slot_region", None)
    return region if torch.is_tensor(region) else None


@torch.no_grad()
def _ast_region_continuity(v: torch.Tensor, div: torch.Tensor,
                           curl: torch.Tensor, region: torch.Tensor) -> Dict[str, float]:
    """AST slot 区域的运动/几何统计。

    region 为归一化 [S,4] (x0,y0,x1,y1)，与 ast_scene_inject 的 slot_region 同口径。
    只做区域摘要与相邻区域均值向量差异，不把它包装成真实物理约束。
    """
    B, T, H, W, _ = v.shape
    r = region.float().clamp(0.0, 1.0)
    if r.dim() != 2 or r.shape[-1] != 4 or r.shape[0] == 0:
        raise ValueError(f"slot_region must be [S,4], got {tuple(r.shape)}")
    v_last = v[:, -1].detach()
    d_last = div[:, -1].detach()
    c_last = curl[:, -1].detach()
    means, divs, curls = [], [], []
    boxes = []
    for row in r:
        x0, y0, x1, y1 = row.tolist()
        xa, xb = sorted((int(round(x0 * (W - 1))), int(round(x1 * (W - 1)))))
        ya, yb = sorted((int(round(y0 * (H - 1))), int(round(y1 * (H - 1)))))
        xa, xb = max(0, xa), min(W - 1, xb)
        ya, yb = max(0, ya), min(H - 1, yb)
        if xb <= xa or yb <= ya:
            continue
        means.append(v_last[:, ya:yb + 1, xa:xb + 1].mean(dim=(1, 2)))
        divs.append(d_last[:, ya:yb + 1, xa:xb + 1].mean(dim=(1, 2)))
        curls.append(c_last[:, ya:yb + 1, xa:xb + 1].mean(dim=(1, 2)))
        boxes.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5,
                      max(x1 - x0, 0.02) * 0.5, max(y1 - y0, 0.02) * 0.5))
    if not means:
        return {"ast_region_mismatch": 0.0, "ast_region_continuity": 1.0,
                "ast_n_regions": 0}
    mv = torch.stack(means, dim=1)          # [B,S,2]
    md = torch.stack(divs, dim=1)           # [B,S]
    mc = torch.stack(curls, dim=1)          # [B,S]
    mismatch = 0.0
    n_pairs = 0
    for i in range(len(boxes)):
        cx_i, cy_i, hx_i, hy_i = boxes[i]
        for j in range(i + 1, len(boxes)):
            cx_j, cy_j, hx_j, hy_j = boxes[j]
            if abs(cx_i - cx_j) <= (hx_i + hx_j + 0.08) and \
               abs(cy_i - cy_j) <= (hy_i + hy_j + 0.08):
                mismatch += float((mv[:, i] - mv[:, j]).pow(2).sum(-1).sqrt().mean())
                n_pairs += 1
    mismatch = mismatch / max(1, n_pairs)
    return {
        "ast_region_mismatch": mismatch,
        "ast_region_continuity": 1.0 / (1.0 + mismatch),
        "ast_region_div_abs_mean": float(md.abs().mean()),
        "ast_region_curl_abs_mean": float(mc.abs().mean()),
        "ast_n_regions": len(boxes),
        "ast_n_pairs": n_pairs,
    }


class TemporalVectorFieldAnalyzer:
    """只读 TVFA：输出散度/旋度图、边界一致性、时序变化与 AST 区域统计。"""

    def __init__(self, tile_hw: Tuple[int, int] = (4, 4),
                 proxy_lam: float = 1.0, proxy_clip: float = 2.0):
        self.tile_hw = (int(tile_hw[0]), int(tile_hw[1]))
        self.proxy_lam = float(proxy_lam)
        self.proxy_clip = float(proxy_clip)

    @torch.no_grad()
    def analyze(self, motion=None, latent_prev=None, latent_next=None,
                struct_state=None, ast_scene=None) -> Dict[str, object]:
        source = "explicit"
        if motion is None:
            state_motion = None
            if isinstance(struct_state, dict):
                state_motion = struct_state.get("motion", struct_state.get("motion_field"))
            if torch.is_tensor(state_motion):
                motion = state_motion
                source = "struct_state"
            elif torch.is_tensor(latent_prev) and torch.is_tensor(latent_next):
                motion = motion_proxy_from_latents(
                    latent_prev, latent_next, lam=self.proxy_lam, clip=self.proxy_clip)
                source = "latent_proxy"
            else:
                raise ValueError("TVFA needs motion, or struct_state motion, or adjacent latents")
        v = _as_motion_field(motion).detach().float()
        B, T, H, W, _ = v.shape
        if T < 1 or H < 3 or W < 3:
            raise ValueError(f"TVFA field too small: {tuple(v.shape)}")
        if not torch.isfinite(v).all():
            raise ValueError("TVFA motion has non-finite values")
        div, curl = discrete_div_curl(v)
        bnd = boundary_consistency_score(v, (T, H, W), tile_hw=self.tile_hw)

        if T >= 2:
            delta = (v[:, 1:] - v[:, :-1]).pow(2).sum(-1).sqrt()
            t_change, t_max = float(delta.mean()), float(delta.max())
        else:
            t_change, t_max = 0.0, 0.0

        out: Dict[str, object] = {
            "motion_source": source,
            "motion_shape": (B, T, H, W),
            "motion": v,
            "div_map": div,
            "curl_map": curl,
            "div_mean_abs": float(div.abs().mean()),
            "curl_mean_abs": float(curl.abs().mean()),
            "temporal_change": t_change,
            "temporal_change_max": t_max,
            "gauss_cancel_ratio": bnd["gauss_cancel_ratio"],
            "gauss_identity_residual": bnd["gauss_identity_residual"],
            "stokes_gap_ratio": bnd["stokes_gap_ratio"],
            "div_integral": bnd["div_integral"],
            "external_flux": bnd["external_flux"],
        }
        st = _state_summary(struct_state)
        if st is not None:
            out["struct_state_norm_mean"] = st["norm_mean"]
            if "norm_std" in st:
                out["struct_state_norm_std"] = st["norm_std"]
        region = _slot_regions(ast_scene)
        if region is not None:
            out.update(_ast_region_continuity(v, div, curl, region))
        nonfinite = [k for k, val in out.items()
                     if isinstance(val, float) and not (val == val or abs(val) < 1e300)]
        if nonfinite:
            raise ValueError(f"TVFA produced non-finite scalars: {nonfinite}")
        return out
