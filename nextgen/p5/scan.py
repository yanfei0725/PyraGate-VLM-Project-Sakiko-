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

import os

import torch
import torch.nn.functional as F


def _nomove_on() -> bool:
    """movedim-free 路径默认关（实测无收益，见下）。

    2026-12-12 实测：movedim-free scan 逐元素严格等价（diff=0.0），但端到端
    2.721s vs movedim 版 2.705s——**无速度收益，甚至微慢**。原因：movedim 是
    view 操作不复制数据（profiler 里 as_strided/t/transpose 的 2.5s 是 profiler
    放大假象），而 narrow+cat 沿 dim 补恒等元反而真的分配内存。故默认回到 movedim。
    PYRAGATE_NG_SCAN_NOMOVE=1 可开新路径做对照。
    """
    v = os.environ.get("PYRAGATE_NG_SCAN_NOMOVE", "0")
    return str(v).strip().lower() not in {"0", "false", "no", "off"}


def _fused_on() -> bool:
    """addcmul 融合 + 末轮 a 更新消除，默认开。回滚 PYRAGATE_NG_SCAN_FUSED=0。"""
    v = os.environ.get("PYRAGATE_NG_SCAN_FUSED", "1")
    return str(v).strip().lower() not in {"0", "false", "no", "off"}


def parallel_affine_scan(
    a: torch.Tensor, b: torch.Tensor, chunk: int = 0, dim: int = 1
) -> torch.Tensor:
    """h_t = a_t * h_{t-1} + b_t，h_{-1}=0，沿 dim 扫描。

    Hillis-Steele inclusive scan：step=1,2,4,... 每步 combine 相邻 step 距离。
    参数 chunk 仅为接口兼容保留，不再使用分段闭式（下溢风险）。

    2026-12-13 融合改造（PYRAGATE_NG_SCAN_FUSED=0 回滚）：
      1. `a * b_prev + b` 是典型的 FMA 形状，改成 `torch.addcmul(b, a, b_prev)`，
         从 mul+add 两个 kernel 合成一个，少一次全尺寸写回；
      2. **末轮的 `a = a * a_prev` 是死代码**——循环退出后 `a` 不再被使用。
         T=4 时省掉一次全尺寸 mul（[B,F,N,D] 级）。
    """
    if _nomove_on():
        return _scan_dim_native(a, b, dim)
    a = a.movedim(dim, -1)
    b = b.movedim(dim, -1)
    T = a.shape[-1]
    if T == 1:
        return b.movedim(-1, dim)
    if not _fused_on():
        step = 1
        while step < T:
            a_prev = F.pad(a[..., :-step], (step, 0), value=1.0)
            b_prev = F.pad(b[..., :-step], (step, 0), value=0.0)
            b = a * b_prev + b
            a = a * a_prev
            step *= 2
        return b.movedim(-1, dim)
    step = 1
    while step < T:
        last = step * 2 >= T          # 本轮之后不再需要 a
        b_prev = F.pad(b[..., :-step], (step, 0), value=0.0)
        b = torch.addcmul(b, a, b_prev)
        if not last:
            a_prev = F.pad(a[..., :-step], (step, 0), value=1.0)
            a = a * a_prev
        step *= 2
    return b.movedim(-1, dim)


def _scan_dim_native(a: torch.Tensor, b: torch.Tensor, dim: int) -> torch.Tensor:
    """movedim-free 的 Hillis-Steele scan，直接在 dim 上窄化/拼接补恒等元。"""
    T = a.shape[dim]
    if T == 1:
        return b
    step = 1
    while step < T:
        a_head = a.narrow(dim, 0, T - step)
        b_head = b.narrow(dim, 0, T - step)
        sa = list(a.shape); sa[dim] = step
        sb = list(b.shape); sb[dim] = step
        a_prev = torch.cat([a.new_ones(sa), a_head], dim=dim)
        b_prev = torch.cat([b.new_zeros(sb), b_head], dim=dim)
        b = a * b_prev + b
        a = a * a_prev
        step *= 2
    return b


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
    if _fused_on():
        return a2 * a1, torch.addcmul(b2, a2, b1)
    return a2 * a1, a2 * b1 + b2
