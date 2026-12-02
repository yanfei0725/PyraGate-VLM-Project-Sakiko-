"""Phase C：CC-HG-ConvGLU（Causal-Conditioned HG-ConvGLU，docx §5 / §8.5 / §14-4）。

定位
----
把因果条件（CausalSceneGraph 编译出的条件向量）注入现有 HG-ConvGLU 的 FFN 调制，
用于"语义关系缺失时加强 Structure Strand"（docx §8.5）。本模块是**独立分支**：
- 复制 HGConvGLU 的 hourglass 结构思路（D->Cb->2Cw->Cw->Cb->D + ConvGLU 门控），
  不 import / 不修改 model/hg_convglu.py（冻结边界）。
- 新增 CausalConditioningBranch：把因果 condition（dim_cond）经小 MLP 产生
  per-token 的缩放/偏置（AdaLN 风格），门控零初始化 -> **起步严格恒等**，
  保证接入初期不改变主干数值语义。
- 默认不进主干；由调用方显式构造。forward 支持条件为 None（退化为普通 HGConvGLU）。

设计纪律：不预先假定因果调制一定有益；初始零门控 + 可消融开关 -> 数值等价起步。
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConditioningBranch(nn.Module):
    """因果条件 -> per-token (scale, bias) 调制。零初始化输出，起步恒等。"""

    def __init__(self, dim: int, dim_cond: int, hidden: Optional[int] = None):
        super().__init__()
        h = hidden or max(16, dim // 4)
        self.net = nn.Sequential(
            nn.Linear(dim_cond, h),
            nn.SiLU(),
            nn.Linear(h, 2 * dim),
        )
        # 零初始化：scale=1（恒等乘）、bias=0，需要把最后一层拆开设值
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[:dim].fill_(1.0)

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(cond)                       # [B, 2D] 或 [B,N,2D]
        scale, bias = out.chunk(2, dim=-1)
        return scale, bias


class CCHGConvGLU(nn.Module):
    """因果条件调制的 Hourglass + ConvGLU FFN。

    Args:
        dim: token 通道 D
        cb_ratio / cw_ratio: hourglass 瓶颈/扩展宽度比（对齐 HGConvGLU 默认 1.0/2.0）
        dim_cond: 因果条件向量维度
        spatial: 是否启用空间 DWConv 门控（需要 grid 参数）
        with_causal_cond: False 时完全退化为普通 HGConvGLU（用于消融 V0）
    """

    needs_grid = True

    def __init__(self, dim: int, dim_cond: int = 256,
                 cb_ratio: float = 1.0, cw_ratio: float = 2.0,
                 spatial: bool = True, with_causal_cond: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.spatial = bool(spatial)
        self.with_causal_cond = bool(with_causal_cond)
        cb = max(1, round(dim * cb_ratio))
        cw = max(1, round(dim * cw_ratio))
        self.cb, self.cw = cb, cw

        self.w_d = nn.Linear(dim, cb, bias=False)
        self.w_e = nn.Linear(cb, 2 * cw, bias=False)
        self.w_c = nn.Linear(cw, cb, bias=False)
        self.w_o = nn.Linear(cb, dim, bias=False)

        if spatial:
            self.gate_spatial = nn.Conv2d(cw, cw, 3, padding=1, groups=cw, bias=False)
            nn.init.zeros_(self.gate_spatial.weight)   # 恒等起步
        else:
            self.gate_spatial = None

        self.cond_branch = (CausalConditioningBranch(dim, dim_cond)
                            if with_causal_cond else None)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None,
                grid: Optional[tuple[int, int, int]] = None) -> torch.Tensor:
        """x: [B,N,D]；cond: [B,dim_cond] 或 [B,N,dim_cond]；grid: (T,H,W)。"""
        b, n, d = x.shape
        if self.cond_branch is not None and cond is not None:
            scale, bias = self.cond_branch(cond)
            if scale.dim() == 2:
                scale = scale.unsqueeze(1)
                bias = bias.unsqueeze(1)
            x = x * scale + bias

        h = self.w_d(x)                             # [B,N,Cb]
        g, v = self.w_e(h).chunk(2, dim=-1)         # [B,N,Cw] ×2
        if self.gate_spatial is not None and grid is not None:
            # depthwise Conv2d 要求 [batch, C, H, W] 且 groups==C；
            # 把 (B, T) 合并进 batch 维，空间用 (H, W)。
            t, hh, ww = grid
            g4 = g.view(b, t, hh, ww, self.cw).permute(0, 1, 4, 2, 3)
            g2 = self.gate_spatial(g4.reshape(b * t, self.cw, hh, ww))
            g2 = g2.view(b, t, self.cw, hh, ww).permute(0, 1, 3, 4, 2)
            g = g + g2.reshape(b, n, self.cw)
        out = self.w_c(F.silu(g) * v)               # [B,N,Cb]
        return self.w_o(out)                        # [B,N,D]

    def condition_impact(self, x: torch.Tensor, cond: torch.Tensor,
                         grid: Optional[tuple[int, int, int]] = None) -> float:
        """只读诊断：条件注入带来的输出相对变化（起步应≈0）。"""
        with torch.no_grad():
            y0 = self.forward(x, cond=None, grid=grid)
            y1 = self.forward(x, cond=cond, grid=grid)
            return float(((y1 - y0).abs().mean() / (y0.abs().mean() + 1e-6)).item())


# ---------------------------------------------------------------------------
# 主干兼容适配器：HGConvGLU 的**子类**，保持 sakiko.py 全部构造签名与
# isinstance(m, _HGConvGLU) 检查不变；只在 forward 里加零门控条件调制。
# 这是 install_train_hot(enable_causal_ffn=True) 真正替换主干 FFN 的类。
# ---------------------------------------------------------------------------
try:
    from hg_convglu import HGConvGLU as _BaseHGConvGLU  # type: ignore
except Exception:  # pragma: no cover - 独立导入场景
    try:
        from model.hg_convglu import HGConvGLU as _BaseHGConvGLU  # type: ignore
    except Exception:
        _BaseHGConvGLU = None

if _BaseHGConvGLU is not None:
    class HGConvGLUWithCausalCond(_BaseHGConvGLU):
        """与主干 100% 构造兼容的因果条件 FFN；cond=None 时数值恒等于基类。"""

        def __init__(self, dim: int, hidden_dim=None, dim_cond: int = 256,
                     with_causal_cond: bool = True, **kwargs):
            super().__init__(dim, hidden_dim=hidden_dim, **kwargs)
            self.with_causal_cond = bool(with_causal_cond)
            self._cond_dim_hint = int(dim_cond)
            # 主干 t_cond 的真实维度由运行时决定（不同模型 cfg 不同），
            # 首次 forward 时按实际 c.shape[-1] 惰性构造，避免硬编码维度不匹配。
            self.causal_cond = None

        def forward(self, x: torch.Tensor, t_cond=None, grid=None,
                    cond=None, **kwargs):
            # 主干传 t_cond；调用方可显式传 cond 覆盖。两者都没有 → 严格恒等。
            c = cond if cond is not None else t_cond
            if self.with_causal_cond and c is not None and torch.is_tensor(c):
                if self.causal_cond is None:
                    self.causal_cond = CausalConditioningBranch(self.dim, c.shape[-1])
                scale, bias = self.causal_cond(c.to(device=x.device, dtype=x.dtype))
                if scale.dim() == 2:
                    scale = scale.unsqueeze(1)
                    bias = bias.unsqueeze(1)
                x = x * scale.to(x.dtype) + bias.to(x.dtype)
            return super().forward(x, t_cond=t_cond, grid=grid, **kwargs)

        def condition_impact(self, x, cond=None, grid=None) -> float:
            c = cond
            if c is None or self.causal_cond is None:
                return 0.0
            with torch.no_grad():
                y0 = super().forward(x, t_cond=None, grid=grid)
                y1 = self.forward(x, t_cond=None, grid=grid, cond=c)
                return float(((y1 - y0).abs().mean() / (y0.abs().mean() + 1e-6)).item())
else:  # pragma: no cover
    HGConvGLUWithCausalCond = None  # type: ignore

__all__ = ["CCHGConvGLU", "CausalConditioningBranch", "HGConvGLUWithCausalCond"]
