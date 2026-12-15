"""iREPA：学生侧 Conv2d 投影 + 教师特征空间 z-score。

官方 iREPA（arXiv 2512.10794）的三行核心：
  proj = nn.Conv2d(D_in, D_out, 3, padding=1)
  x = x - alpha * x.mean(dim=1, keepdim=True)
  x = x / (x.std(dim=1, keepdim=True) + 1e-6)
注意：conv 投影在学生侧；空间归一化在教师侧。
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def conv_project(feat: torch.Tensor, proj: torch.nn.Module, grid) -> tuple:
    """[B,N,C] -> [B,N,D]，grid=(T,H,W)。返回 (projected, (T,H,W))。"""
    B, N, C = feat.shape
    T, H, W = (int(grid[0]), int(grid[1]), int(grid[2]))
    if N != T * H * W:
        raise ValueError(f"[irepa] N={N} 与 grid={grid} 不符")
    x = feat.reshape(B, T, H, W, C).permute(0, 1, 4, 2, 3).reshape(B * T, C, H, W)
    y = proj(x)
    B2, D, H2, W2 = y.shape
    y = y.reshape(B, T, D, H2, W2).permute(0, 1, 3, 4, 2).reshape(B, T * H2 * W2, D)
    return y, (T, H2, W2)


def spatial_zscore(feat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """[B,N,D] -> fp32 z-score，沿 token 维逐样本归一化。"""
    f = feat.float()
    return (f - f.mean(dim=1, keepdim=True)) / (f.std(dim=1, keepdim=True) + eps)


def subsample_grid(feat: torch.Tensor, grid, cap: int = 336) -> tuple:
    """按原始 (T,H,W) 网格做确定性子采样，不再压成单帧 (1,16,16)。

    输入 feat=[B,N,C]，N=T*H*W。返回 (sub[...,C], (T2,H2,W2))。
    使用 linspace 取锚点而不是 adaptive_avg_pool：均值池化会把 patch 间
    对比度抹平，而 iREPA 的结论恰恰是空间对比度决定生成质量。
    无参数、无 GPU->CPU 同步、无随机性。
    """
    B, N, C = feat.shape
    T, H, W = (int(grid[0]), int(grid[1]), int(grid[2]))
    if N != T * H * W:
        raise ValueError(f"[irepa] N={N} 与 grid={grid} 不符")
    cap = max(1, int(cap))
    if N <= cap:
        return feat, (T, H, W)
    # 优先保住时间维：先按 cap/T 分配空间锚点，只有空间削到 1 仍超限时才削 T。
    T2 = T
    H2 = max(1, min(H, int(round((float(cap) * H / max(1, T * W)) ** 0.5))))
    W2 = max(1, min(W, int(round((float(cap) * W / max(1, T * H)) ** 0.5))))
    while T2 * H2 * W2 > cap and H2 > 1:
        H2 -= 1
    while T2 * H2 * W2 > cap and W2 > 1:
        W2 -= 1
    while T2 * H2 * W2 > cap and T2 > 1:
        T2 -= 1
    dev = feat.device
    it = torch.linspace(0, T - 1, T2, device=dev).round().long()
    ih = torch.linspace(0, H - 1, H2, device=dev).round().long()
    iw = torch.linspace(0, W - 1, W2, device=dev).round().long()
    x = feat.reshape(B, T, H, W, C)
    sub = x[:, it, :, :, :][:, :, ih, :, :][:, :, :, iw, :]
    return sub.reshape(B, T2 * H2 * W2, C), (T2, H2, W2)


def align_tokens(stu: torch.Tensor, tea: torch.Tensor, x0, patch_size,
                 grid=None) -> tuple:
    """把学生/教师 token 对齐到同一长度；沿用原 REPA 的插值契约。

    2026-12-15 修复（默认开，PYRAGATE_NG_ISARA_GRID_ALIGN=0 回滚）：
    旧版只用 x0.shape[2:] 推断网格。子采样（grid_cap=336）后学生 token 数
    从 1344 变成 336，与推断值不符，静默走 mean(dim=1) 广播 fallback——
    学生特征被压成沿 token 维的常数，spatial_zscore 后精确为 0，
    TRD loss 退化成只依赖教师侧的常数，梯度恒为 0。
    现在优先信任调用方传入的实际网格（subsample_grid 的返回值）。
    """
    B, N, D = stu.shape
    if tea.shape[0] == 1 and B > 1:
        tea = tea.expand(B, -1, -1)
    if tea.shape[0] != B:
        tea = tea[0:1].expand(B, -1, -1)
    Pt = int(tea.shape[1])
    if N == Pt:
        return stu, tea
    pt, ph, pw = patch_size
    T0, H0, W0 = (int(x0.shape[2]), int(x0.shape[3]), int(x0.shape[4]))
    Hg, Wg = H0 // int(ph), W0 // int(pw)
    use_grid = False
    if grid is not None and os.environ.get(
            "PYRAGATE_NG_ISARA_GRID_ALIGN", "1").strip().lower() not in {
                "0", "false", "no", "off"}:
        T, H, W = (int(grid[0]), int(grid[1]), int(grid[2]))
        use_grid = (N == T * H * W)
    if not use_grid and N == T0 * Hg * Wg:
        T, H, W = T0, Hg, Wg
        use_grid = True
    if use_grid:
        g = stu.reshape(B, T, H, W, D).permute(0, 1, 4, 2, 3).reshape(
            B * T, D, H, W)
        gs = int(round(Pt ** 0.5))
        g = F.interpolate(g, size=(gs, gs), mode="bilinear", align_corners=False)
        stu2 = (g.reshape(B, T, D, gs, gs)
                .permute(0, 1, 3, 4, 2).reshape(B, T * gs * gs, D))
        if tea.shape[1] != stu2.shape[1]:
            tea2 = F.interpolate(tea.permute(0, 2, 1), size=stu2.shape[1],
                                 mode="linear", align_corners=False)
            tea = tea2.permute(0, 2, 1)
        return stu2, tea
    return stu.mean(dim=1, keepdim=True).expand(-1, Pt, -1), tea
