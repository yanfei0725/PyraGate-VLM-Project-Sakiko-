"""HG-ConvGLU: Hourglass Convolutional Gated Linear Unit.

HELIOS-X 的新 FFN 候选，融合两种互补机制：
  - Hourglass：D -> Cb -> Cw -> Cb -> D 的窄-宽-窄通道结构（控制计算深度与激活规模）；
  - ConvGLU：把局部 3x3 空间 DWConv（可选时间 DWConv）只放在 Gate 分支，
    让门控决策获得邻域感知，而 Value 分支保持纯内容。

设计约束（来自 HELIOS-X 蓝图与 GPT 方案）：
  1. 接口与现有 SwiGLU 完全一致：forward(x, t_cond=None[, grid=None]) -> [B,N,C]。
     UViTBlock 已有 grid 参数，仅需按 needs_grid 额外传 grid，其余调用点不动。
  2. 等参数预算：默认 Cb=1.0D、Cw=2.0D 时，四个投影矩阵总参数 = 8d^2，
     与原生 SwiGLU（3*d*hidden, hidden=8d/3 → 8d^2）严格持平。
     空间/时间 DWConv 仅 Cw*9 / Cw*3 参数，可忽略。
  3. 默认关闭、零侵入：不修改 UViTBlock / SwiGLU 任何既有路径。是否启用由
     UViT3DConfig.ffn_type 决定（后续接线），本模块自身不自动挂载。
  4. 保留 Dual-Act 分段激活语义（可选），与主干 FFN 的 stage2 VLM 阈值接口兼容。

三个版本：
  HGConvGLU-S  : spatial 3x3 DWConv on gate（第一版候选）
  HGConvGLU-ST : 在 S 基础上加时间 1D DWConv（kernel=3 帧）
  HGConvGLU-A  : 按层位自适应 Cw 宽度 + 可学习时间分支 gate（层位感知）

注意：本模块是与 SwiGLU 不同的新结构，不是逐点等价替换。启用时需要 re-adapt
（E0-E3 对照实验本来就是重新训练对照），不能假设从旧 ckpt 无缝热启动数值不变。
"""

import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class HGConvGLU(nn.Module):
    """Hourglass + ConvGLU 统一 FFN。

    Args:
        dim: 主干通道 D。
        hidden_dim: 忽略（保留参数名以对齐 SwiGLU 构造签名）；实际宽度由 cb/cw ratio 决定。
        cb_ratio: 瓶颈宽度 Cb / D，默认 1.0。
        cw_ratio: 宽层宽度 Cw / D，默认 2.0（与等预算 8d^2 对应）。
        spatial: 是否启用 3x3 空间 DWConv（gate 分支）。
        temporal: 是否启用 3 帧时间 DWConv（gate 分支）。
        adaptive: 按 layer_idx/total_layers 缩放 Cw，并给时间分支加可学习 gate。
        layer_idx / total_layers: A 版层位信息；None 时 A 退化为 ST。
        dual_act: 是否启用 Dual-Act 分段激活（对齐 SwiGLU）。
        init_threshold: Dual-Act 初始阈值。
        bias: 投影是否带 bias（默认 False 对齐 SwiGLU）。
    """

    needs_grid = True  # 空间/时间 DWConv 需要 (T,H,W) 把 token 还原成网格

    def __init__(self, dim: int, hidden_dim: Optional[int] = None,
                 cb_ratio: float = 1.0, cw_ratio: float = 2.0,
                 spatial: bool = True, temporal: bool = False,
                 adaptive: bool = False,
                 layer_idx: Optional[int] = None, total_layers: Optional[int] = None,
                 dual_act: bool = False, init_threshold: float = 1.0,
                 bias: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.cb_ratio = float(cb_ratio)
        self.cw_ratio = float(cw_ratio)
        self.spatial = bool(spatial)
        self.temporal = bool(temporal)
        self.adaptive = bool(adaptive)
        self.dual_act = bool(dual_act)
        self.needs_grid = self.spatial or self.temporal
        # 预计算：grid -> reshape/permute 计划缓存，避免逐 token step 重建形状元组。
        self._grid_plan_cache = {}

        cb = max(1, round(self.dim * self.cb_ratio))
        if self.adaptive and layer_idx is not None and total_layers:
            # A 版：浅层宽（偏细节渲染）、深层窄（偏语义结构），线性 2.0D -> 1.0D。
            frac = float(layer_idx) / max(1, int(total_layers) - 1)
            cw = max(1, round(self.dim * (self.cw_ratio - frac * 0.5 * self.cw_ratio)))
        else:
            cw = max(1, round(self.dim * self.cw_ratio))
        self.cb = cb
        self.cw = cw

        # Hourglass 四投影：D->Cb->2Cw(gate,value)->Cw->Cb->D
        self.w_d = nn.Linear(self.dim, cb, bias=bias)      # Projection Down
        self.w_e = nn.Linear(cb, 2 * cw, bias=bias)        # Expansion -> [G, V]
        self.w_c = nn.Linear(cw, cb, bias=bias)            # Projection Down (return)
        self.w_o = nn.Linear(cb, self.dim, bias=bias)      # Projection Up

        # ConvGLU：卷积只在 Gate 分支，残差式注入（G + DWConv(G)）。
        if self.spatial:
            self.gate_spatial = nn.Conv2d(cw, cw, kernel_size=3, padding=1,
                                          groups=cw, bias=False)
            nn.init.zeros_(self.gate_spatial.weight)  # 零初始化：起步严格 G（恒等）
        else:
            self.gate_spatial = None

        if self.temporal:
            self.gate_temporal = nn.Conv3d(cw, cw, kernel_size=(3, 1, 1),
                                           padding=(1, 0, 0), groups=cw, bias=False)
            nn.init.zeros_(self.gate_temporal.weight)
        else:
            self.gate_temporal = None

        # A 版：时间分支可学习 gate。
        # 注意：gate_temporal.weight 是零初始化（保证起步严格恒等），若这里也置 0，
        # tanh(0)=0 与零 conv 形成双重零锁——两个参数的梯度都依赖对方非零，永不苏醒。
        # 故 gate 初始化为小正值 0.1：起步时 conv 输出仍为 0（整体严格恒等），
        # 但 tanh(0.1)!=0 使 conv 权重第一步即有梯度，随后 gate 自身也渐活。
        if self.adaptive and self.temporal:
            self.temporal_gate = nn.Parameter(torch.tensor(0.1))
        else:
            self.temporal_gate = None

        # Dual-Act（可选，与 SwiGLU 同语义）
        if self.dual_act:
            self.log_threshold = nn.Parameter(torch.tensor(math.log(init_threshold)))
            self.compress_slope = 0.1
        else:
            self.log_threshold = None

    def extra_repr(self) -> str:
        return (f"dim={self.dim} cb={self.cb} cw={self.cw} "
                f"spatial={self.spatial} temporal={self.temporal} "
                f"adaptive={self.adaptive} dual_act={self.dual_act}")

    def _gate_conv(self, g: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        """g: [B,N,Cw] -> gate 邻域混合 -> [B,N,Cw]。卷积权重零初始化时严格恒等。"""
        if not self.needs_grid:
            return g
        B, N, Cw = g.shape
        T, H, W = int(grid[0]), int(grid[1]), int(grid[2])
        if T * H * W != N:
            raise ValueError(f"HGConvGLU grid {grid} -> {T*H*W} != token N {N}")
        key = (B, T, H, W, Cw)
        plan = self._grid_plan_cache.get(key)
        if plan is None:
            plan = ((B, T, H, W, Cw), (0, 1, 4, 2, 3),
                    (B * T, Cw, H, W), (B, T, Cw, H, W),
                    (B, T, Cw, H, W), (0, 2, 1, 3, 4),
                    (0, 1, 3, 4, 2), (B, N, Cw))
            self._grid_plan_cache[key] = plan
        # token 顺序与 uvit3d patchify 一致：view(B,T,H,W,C) 行优先。
        g4 = g.view(*plan[0]).permute(*plan[1])  # [B,T,Cw,H,W]
        if (self.gate_spatial is not None
                and os.environ.get("SAKIKO_DISABLE_DEPTHWISE") != "1"):
            # 2026-12-03 NaN 定位：ROCm + expandable_segments + depthwise conv
            # 的 bf16 回退路径疑似产生 NaN。该开关只绕过前向，权重与 ckpt 完全不变。
            gs = self.gate_spatial(g4.reshape(*plan[2]))
            gs = gs.view(*plan[3])
            g4 = g4 + gs
        if self.gate_temporal is not None:
            g4_t = g4.permute(*plan[5])  # [B,T,Cw,H,W] -> [B,Cw,T,H,W]
            gt = self.gate_temporal(g4_t)  # Conv3d 需要通道在第 2 维
            gt = gt.permute(*plan[5])      # 回到 [B,T,Cw,H,W]
            if self.temporal_gate is not None:
                g4 = g4 + torch.tanh(self.temporal_gate) * gt
            else:
                g4 = g4 + gt
        return g4.permute(*plan[6]).reshape(*plan[7])

    def forward(self, x: torch.Tensor,
                t_cond: Optional[torch.Tensor] = None,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        if self.needs_grid and grid is None:
            raise ValueError("HGConvGLU 需要 grid=(T,H,W)，UViTBlock.forward 已提供")
        # U = W_d(X)                       [B,N,Cb]
        u = self.w_d(x)
        # [G, V] = W_e(U)                  [B,N,2Cw]
        g, v = self.w_e(u).chunk(2, dim=-1)
        # Gate 邻域混合（S/ST）
        g = self._gate_conv(g, grid)
        # 激活：SiLU 或 Dual-Act 分段
        if self.dual_act:
            t = self.log_threshold.exp()
            if t_cond is not None:
                t = t + t_cond
            lo = F.silu(g)
            hi = F.silu(t) + (g.abs() - t) * self.compress_slope * torch.sign(g)
            act = torch.where(g.abs() < t, lo, hi)
        else:
            act = F.silu(g)
        # H = act(G) ⊙ V ; Y = W_o(W_c(H))
        h = act * v
        return self.w_o(self.w_c(h))

    def init_from_swiglu(self, swiglu: nn.Module) -> None:
        """Best-effort 热启动：把原 SwiGLU 的 w12/w3 映射到 HG-ConvGLU。

        非严格等价（结构是四投影 vs 三矩阵），仅作为 E3 起点的合理初始化，
        不能保证 loss 连续。若 Cw<=hidden，取 w12 的前 2Cw 行；
        w_d 取单位下投影，w_o 取 w3 的前 Cb 列对应的输出映射。
        """
        with torch.no_grad():
            if hasattr(swiglu, "w12") and hasattr(swiglu, "w3"):
                w12 = swiglu.w12.weight  # [2*hidden, dim]
                d, h = self.dim, swiglu.hidden_dim
                z, v = w12[:h], w12[h:2 * h]
                # 2026-12-01 1.3 修复：w_e 的输入维是 cb，不是 dim。
                # 原实现直接 copy [cw, dim] 到 [cw, cb]，cb<dim 时必崩。
                # 这里先截到 cb 维，与 w_d 取前 cb 个输入维度的单位映射一致。
                cw = min(self.cw, h)
                cb = min(self.cb, d)
                self.w_e.weight.zero_()
                self.w_e.weight[:cw, :cb].copy_(z[:cw, :cb])
                self.w_e.weight[cw:2 * cw, :cb].copy_(v[:cw, :cb])
                # 下投影：前 cb 维单位映射（其余维不参与）
                self.w_d.weight.zero_()
                eye = torch.eye(cb, device=self.w_d.weight.device,
                                dtype=self.w_d.weight.dtype)
                self.w_d.weight[:cb, :cb].copy_(eye)
                # 回归投影 w_c: [cb, cw]，取前 min(cb,cw) 维单位
                self.w_c.weight.zero_()
                wc = min(cb, cw)
                eye_c = torch.eye(wc, device=self.w_c.weight.device,
                                  dtype=self.w_c.weight.dtype)
                self.w_c.weight[:wc, :wc].copy_(eye_c)
                # w3: [dim, hidden] -> w_o: [dim, cb]，只取可对齐的前 cb 列
                self.w_o.weight.zero_()
                wo = min(cb, swiglu.w3.weight.shape[1])
                self.w_o.weight[:, :wo].copy_(swiglu.w3.weight[:, :wo])
                # bias 只在源/目标都存在且形状一致时复制，避免二次崩。
                if (getattr(swiglu.w3, "bias", None) is not None
                        and self.w_o.bias is not None):
                    bo = min(self.w_o.bias.numel(), swiglu.w3.bias.numel())
                    self.w_o.bias[:bo].copy_(swiglu.w3.bias[:bo])


def build_hg_convglu(dim: int, hidden_dim: Optional[int] = None,
                     version: str = "S", layer_idx: Optional[int] = None,
                     total_layers: Optional[int] = None,
                     dual_act: bool = False) -> HGConvGLU:
    """按版本字面量构造。version ∈ {S, ST, A}。"""
    v = str(version).upper()
    if v == "S":
        return HGConvGLU(dim, hidden_dim, spatial=True, temporal=False,
                         adaptive=False, dual_act=dual_act)
    if v == "ST":
        return HGConvGLU(dim, hidden_dim, spatial=True, temporal=True,
                         adaptive=False, dual_act=dual_act)
    if v == "A":
        return HGConvGLU(dim, hidden_dim, spatial=True, temporal=True,
                         adaptive=True, layer_idx=layer_idx,
                         total_layers=total_layers, dual_act=dual_act)
    raise ValueError(f"未知 HG-ConvGLU 版本: {version} (期望 S/ST/A)")


# ----------------------------------------------------------------------
# J-09 Factorized Higher-Order Interaction Core（opt-in，独立类，默认不进主干）
# ----------------------------------------------------------------------
class FactorizedHigherOrderCore(nn.Module):
    """J-09 分解式高阶交互核：Y = W_o[ Σ_{r=1..R} Π_{k=1..K} U_{r,k}(X) ]。

    与 HGConvGLU 的关系：K=2、act="silu" 时每秩为 ``silu(U1)⊙U2``，
    即当前 GLU 门控的 2 阶近似；K=3 为低秩三阶交互；``spatial_cond=True``
    时其中一个因子经过 3x3 DWConv（空间条件高阶）。

    本类为**新增 opt-in 独立类**：不注册到任何主干、不改 HGConvGLU 默认路径。
    ``zero_init=True``（默认）时 W_o 零初始化 -> 起步输出严格为 0，
    作为残差分支接入时恒等；回滚 = 不实例化，或保持 W_o=0。

    Args:
        dim: 输入/输出通道。
        rank: 交互秩 R。
        order: 阶数 K（>=1）。
        inner: 每个因子的宽度（默认 dim）。
        act: 因子激活；"none" 严格按公式连乘，"silu"/"tanh" 得到门控式交互。
        spatial_cond: 是否给第 0 个因子加空间 3x3 DWConv（需 grid）。
        bias: U / W_o 线性层是否带 bias。
        zero_init: W_o 是否零初始化（opt-in 残差安全）。
    """

    def __init__(self, dim: int, rank: int = 4, order: int = 2,
                 inner: Optional[int] = None, act: str = "silu",
                 spatial_cond: bool = False, bias: bool = False,
                 zero_init: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.rank = max(1, int(rank))
        self.order = max(1, int(order))
        self.inner = int(inner) if inner is not None else self.dim
        self.act = str(act)
        if self.act not in ("none", "silu", "tanh"):
            raise ValueError(f"act must be none|silu|tanh, got {self.act!r}")
        self.spatial_cond = bool(spatial_cond)
        # R 组、每组 K 个因子投影 U_{r,k}: dim -> inner。
        self.factors = nn.ModuleList([
            nn.ModuleList([
                nn.Linear(self.dim, self.inner, bias=bias)
                for _ in range(self.order)
            ]) for _ in range(self.rank)
        ])
        if self.spatial_cond:
            self.spatial = nn.Conv2d(self.inner, self.inner, kernel_size=3,
                                     padding=1, groups=self.inner, bias=False)
            nn.init.zeros_(self.spatial.weight)  # 残差式 -> 起步严格恒等
        else:
            self.spatial = None
        self.w_o = nn.Linear(self.inner, self.dim, bias=bias)
        if zero_init:
            nn.init.zeros_(self.w_o.weight)
            if self.w_o.bias is not None:
                nn.init.zeros_(self.w_o.bias)

    def extra_repr(self) -> str:
        return (f"dim={self.dim} R={self.rank} K={self.order} "
                f"inner={self.inner} act={self.act} spatial={self.spatial_cond}")

    def forward(self, x: torch.Tensor,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        if x.dim() == 5:
            B, T, H, W, C = x.shape
            N = T * H * W
            xin = x.reshape(B, N, C)
            g = (T, H, W)
        elif x.dim() == 3:
            B, N, C = x.shape
            xin = x
            g = tuple(int(v) for v in grid) if grid is not None else None
        else:
            raise ValueError("FactorizedHigherOrderCore 输入须为 [B,N,C] 或 [B,T,H,W,C]")
        if self.spatial is not None:
            if g is None or g[0] * g[1] * g[2] != N:
                raise ValueError("spatial_cond=True 需有效 grid=(T,H,W) 且 T*H*W==N")
            T, H, W = g

        total = None
        for r in range(self.rank):
            prod = None
            for k in range(self.order):
                u = self.factors[r][k](xin)
                if self.spatial is not None and k == 0:
                    ur = u.view(B, T, H, W, self.inner).permute(0, 1, 4, 2, 3)
                    ur = ur.reshape(B * T, self.inner, H, W)
                    ur = ur + self.spatial(ur)
                    u = ur.reshape(B, T, self.inner, H, W).permute(0, 1, 3, 4, 2)
                    u = u.reshape(B, N, self.inner)
                if k < self.order - 1:
                    if self.act == "silu":
                        u = F.silu(u)
                    elif self.act == "tanh":
                        u = torch.tanh(u)
                prod = u if prod is None else prod * u
            total = prod if total is None else total + prod
        out = self.w_o(total)
        if x.dim() == 5:
            out = out.reshape(B, T, H, W, C)
        return out
