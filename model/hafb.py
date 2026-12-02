"""HAFB-HG: Hybrid Adaptive Feature Block (High-order Gated).

设计目标（2026-12-02 方案）：
  * 不新增主干、不改变 SDS 双链职责、不新增输出头；
  * 只在 Rendering 链后段追加一个残差出口；
  * 输出零初始化 -> step0 严格恒等，旧 ckpt 可直接热启动；
  * 参数集中在本模块内，规模远小于主干（R_dim=2304 时约 0.35M/层）。

核心算子三件套（都是成熟机制，不引入新的全局注意力）：
  1. 高阶递归门控卷积（gnConv 思路）：DWConv + 两级 sigmoid 递归门控，
     用极少的参数获得输入自适应的空间交互；
  2. GRN（Global Response Normalization）：通道响应竞争与校准，
     抑制强势通道淹没有效特征（gamma/beta 零初始化 -> 起步恒等）；
  3. 低秩瓶颈 + 部分通道计算：只有 1/4 通道参与空间增强，
     其余通道直通；空间混合在压缩后的 hidden 维上做，
     3072 维特征实际空间算子只有 192 维（本实现 R_dim=2304 -> 144）。

条件调制：
  sigma（必有）+ 可选 aux_cond（WPT 频带统计量 / HWM 世界状态摘要）。
  cond_dim=0 时只由 sigma 驱动，模块仍完整可用；上位机可随时把
  WPT/HWM 摘要求均值后拼进来，无需改本模块。

两个必须守住的实现细节：
  A. 残差必须用**归一化之前**的原始通道值（active_raw），
     否则 y != x，零初始化也不再恒等。
  B. out_proj 与 cond_mlp 末端同时零初始化只是"分层唤醒"而非死锁：
     out_proj 的梯度正比于 h（h 非零，因为 gate=2*sigmoid(0)=1），
     所以 out_proj 第一步就有梯度；cond_mlp 末端随后被激活，
     其前置层才解除零梯度。这一点由 verify_hafb 的梯度探针守护。
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRN(nn.Module):
    """Global Response Normalization（channels-last，输入 [..., C]）。

    gamma/beta 零初始化 -> 起步严格恒等；训练后获得通道竞争能力。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, H, W, C]；按 (H, W) 求 L2 范数得到逐通道能量
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return x + self.gamma * (x * nx) + self.beta


def _as_sigma_bt(sigma, batch: int, frames: int, device, dtype) -> torch.Tensor:
    """把 sigma 规整成 [B*T] 的一维张量（B=frames 分组前的 batch）。"""
    if sigma is None:
        # 无 sigma 时用中性值 0.5：仍可前向，但正式路径应始终传入。
        return torch.full((batch * frames,), 0.5, device=device, dtype=dtype)
    s = sigma
    if not torch.is_tensor(s):
        s = torch.tensor(float(s), device=device, dtype=dtype)
    s = s.to(device=device, dtype=dtype)
    if s.dim() == 0:
        return s.expand(batch * frames)
    if s.dim() == 1:
        if s.numel() == batch * frames:
            return s
        if s.numel() == batch:
            return s[:, None].expand(batch, frames).reshape(-1)
        # 其它长度：取首个值广播，保证不崩（安全退化）。
        return s.reshape(-1)[:1].expand(batch * frames)
    if s.dim() == 2:
        if s.shape == (batch, frames):
            return s.reshape(-1)
        if s.shape[0] == 1:
            return s.expand(batch, frames).reshape(-1)
        return s.reshape(-1)[: batch * frames]
    return s.reshape(-1)[: batch * frames]


class HAFB_HG(nn.Module):
    """Hybrid Adaptive Feature Block - High-order Gated version.

    支持两种输入布局，便于无缝接到现有 token 序列上：
      * ``x`` 为 ``[B, N, C]`` 且给出 ``grid=(T, H, W)``（SDS 内部即此布局）；
      * ``x`` 为 ``[B, T, H, W, C]``（无需 grid）。

    Args:
        dim: 通道数 C（必须能被 4 整除）。
        cond_dim: 除 sigma 外的条件维度（WPT/HWM 摘要）；0 表示只用 sigma。
        channel_divisor: 参与空间增强的通道比例分母，默认 4（即 1/4 通道）。
        rank_divisor: hidden = active_dim / rank_divisor，默认 4。
        eps: RMSNorm / GRN 的数值保护项。
    """

    needs_grid = True   # 与 HGConvGLU 一致：需要 (T,H,W) 才能还原网格

    def __init__(self, dim: int, cond_dim: int = 0,
                 channel_divisor: int = 4, rank_divisor: int = 4,
                 eps: float = 1e-6):
        super().__init__()
        dim = int(dim)
        div = int(channel_divisor)
        if div < 1 or dim % div != 0:
            raise ValueError(f"HAFB dim={dim} 不能被 channel_divisor={div} 整除")

        self.dim = dim
        self.active_dim = dim // div
        self.hidden_dim = max(16, self.active_dim // int(rank_divisor))
        self.cond_dim = int(cond_dim)
        self.channel_divisor = div

        # 交错选择通道，避免只增强连续的一段通道。
        # persistent=False：不进 state_dict，避免改变 ckpt 的 key 集合。
        self.register_buffer(
            "active_idx",
            torch.arange(0, dim, div, dtype=torch.long),
            persistent=False,
        )

        a, r = self.active_dim, self.hidden_dim

        self.norm = nn.RMSNorm(a, eps=float(eps))

        # 低秩：只在 1/4 通道上做投影
        self.in_proj = nn.Linear(a, 3 * r, bias=False)
        # 空间混合只在压缩后的 hidden 维上做
        self.dwconv = nn.Conv2d(r, r, kernel_size=3, padding=1,
                                groups=r, bias=True)
        self.grn = GRN(r, eps=eps)

        # sigma + 可选 WPT/HWM 紧凑条件 -> 逐通道调制
        self.cond_mlp = nn.Sequential(
            nn.Linear(1 + self.cond_dim, r),
            nn.SiLU(),
            nn.Linear(r, r),
        )

        self.out_proj = nn.Linear(r, a, bias=False)

        # 关键：零初始化 -> 初始严格恒等（旧模型热启动不改变任何输出）
        nn.init.zeros_(self.out_proj.weight)
        # 中性调制起点：gate = 2*sigmoid(0) = 1.0
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

    def extra_repr(self) -> str:
        return (f"dim={self.dim} active={self.active_dim} "
                f"hidden={self.hidden_dim} cond_dim={self.cond_dim} "
                f"div={self.channel_divisor}")

    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor, sigma=None,
                aux_cond: Optional[torch.Tensor] = None,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        """返回与输入同形状、同 dtype 的张量；零初始化时严格等于输入。"""
        if x.dim() == 5:
            B, T, H, W, C = x.shape
            if C != self.dim:
                raise ValueError(f"HAFB 期望最后一维={self.dim}，得到 {C}")
            x5 = x
            x_flat = None
        elif x.dim() == 3:
            if grid is None:
                raise ValueError("HAFB 输入为 [B,N,C] 时必须提供 grid=(T,H,W)")
            B, N, C = x.shape
            if C != self.dim:
                raise ValueError(f"HAFB 期望最后一维={self.dim}，得到 {C}")
            T, H, W = (int(grid[0]), int(grid[1]), int(grid[2]))
            if T * H * W != N:
                raise ValueError(f"HAFB grid={grid} -> {T*H*W} != token N={N}")
            x5 = x.view(B, T, H, W, C)
            x_flat = None
        else:
            raise ValueError("HAFB 输入须为 [B,T,H,W,C] 或 [B,N,C]")

        out5 = self._forward_5d(x5, sigma, aux_cond, B, T, H, W)
        if x.dim() == 3:
            return out5.reshape(x.shape[0], -1, self.dim)
        return out5

    def _forward_5d(self, x, sigma, aux_cond, B, T, H, W):
        C = self.dim
        dev, dt = x.device, x.dtype
        BT = B * T

        # ---- 条件向量 ----
        sig_bt = _as_sigma_bt(sigma, B, T, dev, dt)          # [BT]
        if self.cond_dim:
            if aux_cond is None:
                aux_bt = x.new_zeros(BT, self.cond_dim)
            else:
                ac = aux_cond.to(device=dev, dtype=dt)
                if ac.dim() == 3:      # [B,T,d] 或 [B,N(=T),d]
                    if ac.shape[0] == B and ac.shape[1] == T:
                        aux_bt = ac.reshape(BT, self.cond_dim)
                    else:
                        aux_bt = ac.reshape(-1, self.cond_dim)[:BT]
                elif ac.dim() == 2:    # [BT,d] 或 [B,d]
                    if ac.shape[0] == BT:
                        aux_bt = ac
                    elif ac.shape[0] == B:
                        aux_bt = ac[:, None, :].expand(B, T, self.cond_dim).reshape(BT, -1)
                    else:
                        aux_bt = ac.reshape(-1, self.cond_dim)[:BT]
                else:
                    aux_bt = ac.reshape(-1, self.cond_dim)[:BT]
            cond = torch.cat([sig_bt.unsqueeze(-1), aux_bt], dim=-1)
        else:
            cond = sig_bt.unsqueeze(-1)                       # [BT,1]

        # ---- 部分通道 + 原始值（残差基准，必须是归一化前的） ----
        x_bt = x.reshape(BT, H, W, C)
        active_raw = torch.index_select(x_bt, -1, self.active_idx)   # [BT,H,W,a]
        active = self.norm(active_raw)

        # ---- 低秩投影 -> 网格 -> 递归门控空间混合 ----
        u = self.in_proj(active)                                  # [BT,H,W,3r]
        u = u.permute(0, 3, 1, 2).contiguous()                    # [BT,3r,H,W]
        a_, b_, c_ = u.chunk(3, dim=1)                            # [BT,r,H,W]
        a_ = self.dwconv(a_)                                      # 邻域混合
        a_ = a_.permute(0, 2, 3, 1)                               # [BT,H,W,r]
        b_ = b_.permute(0, 2, 3, 1)
        c_ = c_.permute(0, 2, 3, 1)
        # 两级递归门控（gnConv 思路）
        b_ = b_ * torch.sigmoid(a_)
        c_ = c_ * torch.sigmoid(b_)
        h = a_ + b_ + c_

        # ---- GRN 通道校准 ----
        h = self.grn(h)

        # ---- 噪声条件调制 ----
        gate = 2.0 * torch.sigmoid(self.cond_mlp(cond))            # [BT,r]
        h = h * gate.reshape(BT, 1, 1, self.hidden_dim)

        # ---- 回到原通道，散射回写 ----
        delta = self.out_proj(h)                                   # [BT,H,W,a]
        updated = active_raw + delta                               # 严格恒等（delta=0）
        y = torch.index_copy(x_bt, -1, self.active_idx, updated)    # [BT,H,W,C]
        return y.reshape(B, T, H, W, C)


def hafb_param_count(dim: int, cond_dim: int = 0,
                     channel_divisor: int = 4, rank_divisor: int = 4) -> int:
    """理论参数量（不实例化模块），用于预算核算。"""
    a = dim // channel_divisor
    r = max(16, a // rank_divisor)
    return (a                      # RMSNorm
            + a * 3 * r            # in_proj
            + r * 9 + r            # dwconv (weight + bias)
            + 2 * r                # grn gamma/beta
            + (1 + cond_dim) * r + r + r * r + r   # cond_mlp
            + r * a)               # out_proj


def build_hafb(dim: int, cond_dim: int = 0,
               channel_divisor: int = 4, rank_divisor: int = 4):
    return HAFB_HG(dim, cond_dim=cond_dim,
                   channel_divisor=channel_divisor,
                   rank_divisor=rank_divisor)
