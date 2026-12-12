"""并行仿射状态扫描：SASO / BMASD 的共同执行基础设施。

文档依据（第13轮 §1、第14轮 §1.1、第15轮 §7）：
- 仿射状态转移 h_t = a_t * h_{t-1} + b_t 满足结合律，可做并行 Prefix Scan。
- 组合 (a2,b2)∘(a1,b1) = (a2*a1, a2*b1+b2)。
- 必须批量化，避免每状态维单独启动 kernel；避免保存稠密状态变换矩阵。

数值稳定性（2026-12-11 实测教训）：
- 闭式 h_t = P_t·cumsum(b/P)（P=cumprod(a)）在 F=27 时 P 下溢、b/P 溢出成 inf→NaN。
- 改用 Hillis-Steele 树形 associative scan：每步只做局部 affine combine，
  a 连乘下溢到 0 是安全的（表示遗忘），b 始终有界，不会产生 inf/NaN。
- 树形 scan 只需 log2(T) 步，launch 数远少于逐帧循环。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def parallel_affine_scan(
    a: torch.Tensor, b: torch.Tensor, chunk: int = 0, dim: int = 1
) -> torch.Tensor:
    """h_t = a_t * h_{t-1} + b_t，h_{-1}=0，沿 dim 扫描。

    Hillis-Steele inclusive scan：step=1,2,4,... 每步 combine 相邻 step 距离。
    参数 chunk 仅为接口兼容保留，不再使用分段闭式（下溢风险）。
    """
    a = a.movedim(dim, -1)
    b = b.movedim(dim, -1)
    T = a.shape[-1]
    if T == 1:
        return b.movedim(-1, dim)
    step = 1
    while step < T:
        # 左移 step，补恒等元：a 补 1，b 补 0
        a_prev = F.pad(a[..., :-step], (step, 0), value=1.0)
        b_prev = F.pad(b[..., :-step], (step, 0), value=0.0)
        # (a_t,b_t) ∘ (a_{t-step}, b_{t-step})
        b = a * b_prev + b
        a = a * a_prev
        step *= 2
    return b.movedim(-1, dim)


def parallel_affine_scan_bidir(
    a: torch.Tensor, b: torch.Tensor, chunk: int = 0, dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """双向 scan：正向 + 反向（反向即沿时间倒序做同样 scan）。"""
    fwd = parallel_affine_scan(a, b, dim=dim)
    ar = torch.flip(a, dims=[dim])
    br = torch.flip(b, dims=[dim])
    rev = torch.flip(parallel_affine_scan(ar, br, dim=dim), dims=[dim])
    return fwd, rev


def compose_affine(
    a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """块摘要组合：T2∘T1 = (a2*a1, a2*b1+b2)。严格结合。"""
    return a2 * a1, a2 * b1 + b2
