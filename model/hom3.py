"""HOM-3 算子现代化组件（2026-12-02）。

三个引擎的分工（Architecture / Detail / Efficiency）：

  Engine A — HGM（Hierarchical Gated Mixer）  -> 本文件的 HGMFFN
  Engine B — HAF（Hybrid Adaptive Frequency） -> fsdtcwpt.py + hafb.py（已落地）
  Engine C — AFE（Adaptive Flow Execution）   -> 本轮只出设计，不动代码

本文件提供两个**可选替换**算子 + 一个校准工具：

  DyT（Dynamic Tanh）
      DyT(x) = gamma * tanh(alpha * x) + beta
      替代 LayerNorm：不算均值/方差，易融合。
      但 tanh 在 σ 跨度大的扩散模型上会饱和，**不能直接复制 LN 参数**，
      必须做输入尺度校准（见 calibrate_from_layernorm）。

  HGMFFN（Hierarchical Gated Mixer FFN）
      低秩通道投影 + 高阶递归门控空间混合 + GRN + 零初始化输出。
      residual=True（默认）：返回**增量**，零初始化 -> 调用方 x + hgm(x) 恒等。
      residual=False：返回完整 FFN 输出，可用于替换旧 FFN（需权重映射）。

  权重映射
      hgm_from_hgconvglu()：把已训 HGConvGLU 的四投影尽量搬进 HGMFFN，
      只搬形状/语义能对齐的部分，其余保持零初始化（不随机覆盖已训能力）。

设计红线：
  * 这两个算子**默认不挂载**。理由不是"不敢用"，而是它们改的是
    已训权重所在的形状或数值口径（DyT 换归一化、HGM 换 FFN），
    必须配一次短程热启动适配 + 验收，不能靠零初始化假装无痛。
  * 零初始化只对"新增残差分支"成立；对"替换"不成立，必须校准。
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# 通用 GRN（支持 [B,N,C] 与 [B,T,H,W,C] 之外的任意前导维）
# ----------------------------------------------------------------------
class GRNND(nn.Module):
    """Global Response Normalization（最后一维为通道）。

    与 hafb.GRN 同数学，但对 [B,N,C] 这种 3D 输入直接可用。
    gamma/beta 零初始化 -> 起步恒等。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 3:
            raise ValueError("GRNND 需要至少 [N, L, C]")
        gx = torch.norm(x, p=2, dim=-2, keepdim=True)          # [..., 1, C]
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return x + self.gamma * (x * nx) + self.beta


# ----------------------------------------------------------------------
# DyT
# ----------------------------------------------------------------------
class DyT(nn.Module):
    """Dynamic Tanh 归一化替代（CVPR 2025）。

    注意：**与 LayerNorm 不数值等价**。替换后必须做尺度校准，
    并用一段短程训练恢复；直接换会让已训模型输出分布偏移。
    """

    def __init__(self, dim: int, alpha_init: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.gamma = nn.Parameter(torch.ones(int(dim)))
        self.beta = nn.Parameter(torch.zeros(int(dim)))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 主 dtype 下计算；alpha 是标量参数，按标量提升规则不污染 dtype
        a = self.alpha.to(dtype=x.dtype)
        return self.gamma.to(x.dtype) * torch.tanh(a * x) + self.beta.to(x.dtype)


@torch.no_grad()
def calibrate_from_layernorm(dyt: DyT, ln: nn.LayerNorm,
                             sample: Optional[torch.Tensor] = None) -> DyT:
    """用 LayerNorm 权重与（可选）真实激活做 DyT 初值校准。

    做法：
      gamma <- ln.weight, beta <- ln.bias（形状一致时）
      alpha <- 1 / std(sample)，使 tanh 在典型激活幅度处落在近线性区；
               没有 sample 时退化为 1 / (|ln.weight| 的均值 * 2)。
    这不是等价变换，只是把"出发分布"拉近，仍需短程适配。
    """
    if dyt.gamma.numel() == ln.weight.numel():
        dyt.gamma.copy_(ln.weight.detach().to(dyt.gamma.dtype))
    if ln.bias is not None and dyt.beta.numel() == ln.bias.numel():
        dyt.beta.copy_(ln.bias.detach().to(dyt.beta.dtype))
    if sample is not None:
        s = float(sample.detach().float().std().clamp_min(1e-3))
    else:
        s = float(ln.weight.detach().float().abs().mean().clamp_min(1e-3) * 2.0)
    dyt.alpha.fill_(1.0 / s)
    return dyt


# ----------------------------------------------------------------------
# HGM-FFN
# ----------------------------------------------------------------------
def _recursive_gate2(a: torch.Tensor, b: torch.Tensor,
                     c: torch.Tensor):
    """两级递归门控（严格等价）。DyT/gnConv 高阶数学仅在 opt-in 路径启用。"""
    b = b * torch.sigmoid(a)
    c = c * torch.sigmoid(b)
    return b, c


class HGMFFN(nn.Module):
    """Hierarchical Gated Mixer FFN。

    Args:
        dim: 输入/输出通道。
        rank_ratio: 低秩瓶颈 rank/dim，默认 0.125（比原 FFN 的 8/3 扩张小得多）。
        spatial: 是否启用 3x3 DWConv 空间混合（需要 grid）。
        residual: True -> 返回增量（零初始化，恒等热启动）；
                  False -> 返回完整 FFN 输出（替换用，需权重映射）。
    """

    needs_grid = True

    def __init__(self, dim: int, rank_ratio: float = 0.125,
                 spatial: bool = True, residual: bool = True,
                 eps: float = 1e-6):
        super().__init__()
        dim = int(dim)
        self.dim = dim
        self.rank = max(16, int(round(dim * float(rank_ratio))))
        self.spatial = bool(spatial)
        self.residual = bool(residual)
        r = self.rank

        self.norm = nn.RMSNorm(dim, eps=float(eps))
        self.down = nn.Linear(dim, r, bias=False)
        if self.spatial:
            self.dw = nn.Conv2d(r, r, kernel_size=3, padding=1,
                                groups=r, bias=True)
            nn.init.zeros_(self.dw.weight)   # 起步无空间混合
        else:
            self.dw = None
        # 两级递归门控：rank -> (a, b) 与 c 共三份
        self.proj3 = nn.Linear(r, 3 * r, bias=False)
        self.grn = GRNND(r, eps=eps)
        self.out = nn.Linear(r, dim, bias=False)
        nn.init.zeros_(self.out.weight)      # 关键：零初始化输出

    def extra_repr(self) -> str:
        return (f"dim={self.dim} rank={self.rank} spatial={self.spatial} "
                f"residual={self.residual}")

    def forward(self, x: torch.Tensor, grid: Optional[Tuple[int, int, int]] = None):
        """x: [B,N,C]（grid 必需）或 [B,T,H,W,C]。residual=True 时返回增量。"""
        if x.dim() == 5:
            B, T, H, W, C = x.shape
            n = T * H * W
            xin = x.reshape(B, n, C)
            g = (T, H, W)
        elif x.dim() == 3:
            B, n, C = x.shape
            if grid is None:
                raise ValueError("HGMFFN 输入 [B,N,C] 需提供 grid=(T,H,W)")
            g = (int(grid[0]), int(grid[1]), int(grid[2]))
            if g[0] * g[1] * g[2] != n:
                raise ValueError(f"grid={grid} -> {g[0]*g[1]*g[2]} != N={n}")
            xin = x
        else:
            raise ValueError("HGMFFN 输入须为 [B,N,C] 或 [B,T,H,W,C]")

        h = self.down(self.norm(xin))                 # [B,N,r]
        if self.dw is not None:
            T, H, W = g
            hr = h.view(B, T, H, W, self.rank).permute(0, 1, 4, 2, 3)
            hr = hr.reshape(B * T, self.rank, H, W)
            hr = hr + self.dw(hr)                      # 残差式空间混合（dw 零初始化）
            h = hr.reshape(B, T, self.rank, H, W).permute(0, 1, 3, 4, 2)
            h = h.reshape(B, n, self.rank)
        a, b, c = self.proj3(h).chunk(3, dim=-1)
        b, c = _recursive_gate2(a, b, c)
        h = self.grn(a + b + c)
        out = self.out(h)                              # 零初始化 -> 0

        if x.dim() == 5:
            out = out.reshape(B, T, H, W, C)
        return out if not self.residual else out


@torch.no_grad()
def hgm_from_hgconvglu(hgm: HGMFFN, src: nn.Module) -> HGMFFN:
    """把已训 HGConvGLU 的四投影尽量搬进 HGMFFN。

    只做形状/语义可对齐的部分：
      src.w_d [cb, dim]  -> hgm.down  [r, dim]   取前 r 行（cb>=r 时）
      src.w_o [dim, cb]  -> hgm.out   [dim, r]   取前 r 列
      src.gate_spatial   -> hgm.dw               形状一致才搬
    proj3 / grn 保持自身初值（proj3 随机小值、grn 零）。
    residual=True 时 out 必须保持零初始化才能恒等，故此时**不搬 w_o**。
    """
    if hasattr(src, "w_d") and src.w_d.weight.shape[1] == hgm.dim:
        rows = min(hgm.rank, src.w_d.weight.shape[0])
        hgm.down.weight[:rows].copy_(src.w_d.weight[:rows])
    if (not hgm.residual) and hasattr(src, "w_o") \
            and src.w_o.weight.shape[0] == hgm.dim:
        cols = min(hgm.rank, src.w_o.weight.shape[1])
        hgm.out.weight[:, :cols].copy_(src.w_o.weight[:, :cols])
    if (hgm.dw is not None and getattr(src, "gate_spatial", None) is not None
            and src.gate_spatial.weight.shape == hgm.dw.weight.shape):
        hgm.dw.weight.copy_(src.gate_spatial.weight)
    return hgm


def build_dyt(dim: int, alpha_init: float = 0.5) -> DyT:
    return DyT(dim, alpha_init=alpha_init)


def build_hgm_ffn(dim: int, rank_ratio: float = 0.125,
                  spatial: bool = True, residual: bool = True) -> HGMFFN:
    return HGMFFN(dim, rank_ratio=rank_ratio, spatial=spatial, residual=residual)


def hgm_param_count(dim: int, rank_ratio: float = 0.125,
                    spatial: bool = True) -> int:
    r = max(16, int(round(dim * float(rank_ratio))))
    n = dim                                   # RMSNorm
    n += dim * r                              # down
    if spatial:
        n += r * 9 + r                        # dw
    n += r * 3 * r                            # proj3
    n += 2 * r                                # grn
    n += r * dim                              # out
    return n


# ----------------------------------------------------------------------
# OP_076 opt-in 对照：DyISRU / 可学习斜率（不替换全模型归一化）
# ----------------------------------------------------------------------
class DyISRU(nn.Module):
    """Dynamic ISRU（Inverse Square Root Unit）+ 可学习斜率对照（opt-in）。

    与 DyT 的 ``gamma*tanh(alpha*x)+beta`` 对照：
        mode="isru" : gamma · slope·x / sqrt(1 + (slope*x)^2 + eps) + beta
        mode="tanh" : gamma · tanh(slope*x) + beta   （即 DyT 形式）

    slope / gamma / beta 全部可学习。**不替换**任何已有 LayerNorm 或 DyT 路径；
    本类不实例化即回滚，默认归一化行为完全不变。

    ``compare(x)`` 用同一组参数同时返回 isru / tanh 两路输出，便于斜率对照实验。
    """

    def __init__(self, dim: int, slope_init: float = 0.5,
                 eps: float = 1e-6, mode: str = "isru"):
        super().__init__()
        self.dim = int(dim)
        self.slope = nn.Parameter(torch.tensor(float(slope_init)))
        self.gamma = nn.Parameter(torch.ones(self.dim))
        self.beta = nn.Parameter(torch.zeros(self.dim))
        self.eps = float(eps)
        self.mode = str(mode)
        if self.mode not in ("isru", "tanh"):
            raise ValueError(f"mode must be isru|tanh, got {self.mode!r}")

    def extra_repr(self) -> str:
        return f"dim={self.dim} mode={self.mode} eps={self.eps}"

    @staticmethod
    def _isru(z: torch.Tensor, eps: float) -> torch.Tensor:
        zf = z.float()
        core = zf / torch.sqrt(1.0 + zf * zf + eps)
        return core.to(z.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.slope.to(dtype=x.dtype)
        z = a * x
        core = self._isru(z, self.eps) if self.mode == "isru" else torch.tanh(z)
        return self.gamma.to(dtype=x.dtype) * core + self.beta.to(dtype=x.dtype)

    def compare(self, x: torch.Tensor) -> dict:
        """同一组 slope/gamma/beta 下 isru 与 tanh 的对照输出。"""
        a = self.slope.to(dtype=x.dtype)
        z = a * x
        g, b = self.gamma.to(dtype=x.dtype), self.beta.to(dtype=x.dtype)
        return {
            "isru": g * self._isru(z, self.eps) + b,
            "tanh": g * torch.tanh(z) + b,
        }
