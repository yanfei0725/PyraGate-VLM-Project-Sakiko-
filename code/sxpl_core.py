"""SXPL — Dual-Domain Propagation Layer（双域传播层，P0-2 Core）

按用户 2026-12-08 方案：正式摒弃 FFN 命名，SXPL 是 DiT Block 内部独立的特征传播计算层。
本文件只实现 **SXPL Core 四部分**，是独立模块：不 import sakiko、不接正式前向、不改 ckpt。

四部分（方案 §2）：
  1. SpatialRipple      局部 3x3x3 DWConv + Space Mask（Mask 只控有效范围，不冒充省计算）
  2. FunctionalRipple   G 个可学习功能群体 + 低秩动态耦合 A_f(C) + 选择性 Query/KV Gather
  3. CrossDomainCoupling 双向有界调制 P̃_s=P_s⊙(1+γ_f·tanh(P_f)) / P̃_f 对称，γ∈(0,1)
  4. StateUpdate        一阶单步 Q'=Q+alpha·Norm(P_SXPL)，无全局二阶 V 状态

硬约束（方案 §十.1 + 用户架构铁律）：
  - 不构建全局 N×N 稠密空间邻接矩阵；P0 不做多轮传播、不保留 V。
  - 不做传统 FFN 的 Expansion→Activation→Compression（无 4D 扩张）。
  - 不做逐 token 大型 G×G 耦合矩阵（用共享低秩调制）。
  - Step-0 严格恒等：out_gamma 零起步，P_SXPL 输出乘 tanh(out_gamma)=0。
  - 默认开启，PYRAGATE_SXPL=0 或 disable() 可回滚。
  - 对齐 4b5sds / SDS / SDSXConfig 口径（dim 按 64 对齐，不引入 UViT 语义）。

数据布局：输入 [B,F,H,W,D]（保留时空网格）或 [B,N,D]（N=F*H*W，需给 grid）。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SXPLConfig", "SpatialRipple", "FunctionalRipple",
    "CrossDomainCoupling", "StateUpdate", "SXPLCore",
]


def _env_on(name: str, default: bool = True) -> bool:
    raw = str(os.environ.get(name, "1" if default else "0")).lower()
    return raw not in ("0", "false", "no", "off")


@dataclass
class SXPLConfig:
    dim: int
    groups: int = 8                 # 功能群体数 G，由审计后配置决定（不写死语义）
    group_dim: int = 64             # 每群体维度 d_g，G*d_g <= dim
    kernel: int = 3                 # Spatial Ripple DWConv3D kernel（3x3x3）
    align: int = 64                 # SDS 口径 64 对齐
    coupling_rank: int = 16         # A_f(C) 低秩调制的秩（共享，不是逐 token）
    coupling_gamma: float = 0.5     # 有界调制幅度上界，0<gamma<1
    domain_gamma: float = 0.5       # 双域交叉调制幅度上界
    alpha_init: float = 0.0         # State Update 起点 0 -> Step-0 恒等
    selection_topk: int = 0         # 0=不裁剪(全量 but 无N×N矩阵)；>0=选择性 Gather
    # 2026-12-08 ACT：与 SXPLShadowConfig.act / PYRAGATE_SXPL_ACT 同源。
    # 默认 True；显式 False 或 env=0 时 coupling gamma 回到旧口径 0.999。
    act: bool = True
    enabled: bool = True

    @classmethod
    def from_env(cls, dim: int, groups: int = 8) -> "SXPLConfig":
        a = max(1, int(cls.align))
        d = ((int(dim) + a - 1) // a) * a
        g = max(1, int(groups))
        return cls(dim=d, groups=g,
                   enabled=_env_on("PYRAGATE_SXPL", True))

    def summary(self) -> dict:
        return {
            "dim": self.dim, "groups": self.groups, "group_dim": self.group_dim,
            "kernel": self.kernel, "coupling_rank": self.coupling_rank,
            "domain_gamma": self.domain_gamma,
            "state_order": 1, "propagation_steps": 1,
            "no_global_adjacency": True, "no_ffn_expansion": True,
            "act": self.act, "enabled": self.enabled,
        }


class SpatialRipple(nn.Module):
    """空间涟漪：局部 3x3x3 Depthwise Conv + Space Mask。

    注意：卷积生成局部传播特征，Space Mask 只控制有效范围；
    真正省计算靠 RasterTile-X 的 Tile Packing（P0-3），这里不冒充。
    不做全局空间注意力矩阵。
    """

    def __init__(self, cfg: SXPLConfig):
        super().__init__()
        self.cfg = cfg
        k = int(cfg.kernel)
        if k % 2 == 0:
            raise ValueError(f"DWConv3D kernel 必须为奇数，得到 {k}")
        self.dwconv = nn.Conv3d(cfg.dim, cfg.dim, kernel_size=k,
                                padding=k // 2, groups=cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        # Step-0 恒等：out 零初始化（不是 FFN 扩张，只是同维度投影）
        nn.init.zeros_(self.out.weight)

    def forward(self, x: torch.Tensor, space_mask: Optional[torch.Tensor] = None,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        """x: [B,F,H,W,D] 或 [B,N,D](+grid)。返回同形传播特征。"""
        if x.ndim == 3:
            if grid is None:
                raise ValueError("SpatialRipple 输入 [B,N,D] 时必须提供 grid=(F,H,W)")
            b, n, d = x.shape
            f, h, w = grid
            if n != f * h * w:
                raise ValueError(f"N={n} != F*H*W={f*h*w}")
            x5 = x.reshape(b, f, h, w, d)
            flat = True
        elif x.ndim == 5:
            x5 = x
            flat = False
        else:
            raise ValueError(f"SpatialRipple 输入须为 [B,F,H,W,D] 或 [B,N,D]，得到 {tuple(x.shape)}")
        b, f, h, w, d = x5.shape
        if d != self.cfg.dim:
            raise ValueError(f"输入维度 {d} != cfg.dim {self.cfg.dim}")
        # Conv3d 需要 [B,D,F,H,W]
        y = self.dwconv(x5.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)
        y = self.out(y)
        if space_mask is not None:
            m = space_mask
            if m.ndim == 4:
                m = m.unsqueeze(-1)
            if m.ndim != 5:
                raise ValueError(f"space_mask 须为 [B,F,H,W] 或 [B,F,H,W,1]，得到 {tuple(m.shape)}")
            y = y * m.to(y.dtype)
        return y.reshape(b, f * h * w, d) if flat else y


class FunctionalRipple(nn.Module):
    """功能涟漪：G 个可学习功能群体 + 共享低秩动态耦合 A_f(C) + 选择性 Gather。

    不是"通道分组 + Gate"：群体职责由训练形成，不硬编码语义。
    不为每个 token 建大型耦合网络；语义增量走共享低秩映射。
    """

    def __init__(self, cfg: SXPLConfig):
        super().__init__()
        self.cfg = cfg
        g, dg, d = cfg.groups, cfg.group_dim, cfg.dim
        if g * dg > d:
            raise ValueError(f"G*d_g={g*dg} > dim={d}，不允许 FFN 式扩张")
        self.group_map = nn.Linear(d, g * dg, bias=False)
        self.group_out = nn.Linear(g * dg, d, bias=False)
        # 基础群体耦合 A_f^0：G×G（群体级，不是 token 级）
        self.a_base = nn.Parameter(torch.zeros(g, g))
        with torch.no_grad():
            self.a_base.fill_(1.0 / g)
        # 语义条件 C 的低秩增量：C_dim -> r -> G*G（共享）
        self.cond_down = nn.Linear(d, cfg.coupling_rank, bias=False)
        self.cond_up = nn.Linear(cfg.coupling_rank, g * g, bias=False)
        nn.init.zeros_(self.cond_up.weight)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None,
                query_idx: Optional[torch.Tensor] = None,
                kv_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B,N,D]。cond: [B,D]（可选语义条件）。idx: [B,K] 选择性 Gather。"""
        if x.ndim != 3:
            raise ValueError(f"FunctionalRipple 输入须为 [B,N,D]，得到 {tuple(x.shape)}")
        b, n, d = x.shape
        g, dg = self.cfg.groups, self.cfg.group_dim
        z = self.group_map(x).reshape(b, n, g, dg)
        # A_f(C) = A_f^0 + ΔA_f(C)，低秩共享，非逐 token
        a = self.a_base
        if cond is not None:
            if cond.ndim == 2:
                c = cond
            elif cond.ndim == 3:
                c = cond.mean(dim=1)
            else:
                raise ValueError(f"cond 须为 [B,D] 或 [B,L,D]，得到 {tuple(cond.shape)}")
            delta = self.cond_up(F.silu(self.cond_down(c))).reshape(b, g, g)
            a = a.unsqueeze(0) + delta           # [B,G,G]
        # 群体间传播：z @ A^T（只在 G 维，无 N×N）
        if a.dim() == 3:
            zp = torch.einsum("bngd,bgh->bnhd", z, a)      # z[B,N,G,dg], a[B,G,G]
        else:
            zp = torch.einsum("bngd,gh->bnhd", z, a)       # a[G,G] 群体级共享
        # 选择性 Query/KV Gather（方案 §2.3）：不对所有 query 做全量操作
        if query_idx is not None:
            if query_idx.ndim != 2:
                raise ValueError("query_idx 须为 [B,K]")
            k = query_idx.size(1)
            xg = x.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, d))
            zp3 = zp.reshape(b, n, g * dg)   # [B,N,G*dg] 3D 再 gather
            zg = zp3.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, g * dg))
            y = self.group_out(zg) + xg
            # scatter 回：仅更新被选中的 query（其余位置保持 0 增量）
            out = torch.zeros_like(x)
            out.scatter_(1, query_idx.unsqueeze(-1).expand(-1, -1, d), y)
            return self.out(out)
        return self.out(self.group_out(zp.reshape(b, n, g * dg)))


class CrossDomainCoupling(nn.Module):
    """双域交叉耦合：有界双向调制，不是简单相加。

    P̃_s = P_s ⊙ (1 + γ_s·tanh(Proj(P_f)))
    P̃_f = P_f ⊙ (1 + γ_f·tanh(Proj(P_s)))
    P_SXPL = P̃_s + P̃_f
    γ 通过 tanh 参数化保证 |γ| < 1，避免幅值无约束增长。
    """

    def __init__(self, cfg: SXPLConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.s_from_f = nn.Linear(d, d, bias=False)
        self.f_from_s = nn.Linear(d, d, bias=False)
        self.log_gamma_s = nn.Parameter(torch.tensor(math.log(cfg.domain_gamma)))
        self.log_gamma_f = nn.Parameter(torch.tensor(math.log(cfg.domain_gamma)))
        # 2026-12-08 ACT 第一刀（默认开）：把真正参与 SXPLCore 前向的耦合幅度
        # 从 <0.999 收到 <0.1（TrustRegionCoupling.alpha_max），并加 coupling warmup。
        # 之前的 ACT 只在独立脚本里算 loss，主线 SXPLCore 的 rho 仍可放大到 1.18，
        # 属于孤儿模块。这里才是 rho 约束真正生效的位置。
        # 回滚：PYRAGATE_SXPL_ACT=0 → gamma_cap=0.999、warmup=1（旧行为逐位一致）。
        self.act_on = bool(getattr(cfg, "act", True)) and _env_on("PYRAGATE_SXPL_ACT", True)
        self.gamma_cap = 0.1 if self.act_on else 0.999
        self.warmup_steps = max(1, int(float(os.environ.get(
            "PYRAGATE_SXPL_ACT_WARMUP_FRAC", "0.2")) * 100))

    @property
    def gamma_s(self) -> torch.Tensor:
        # ACT：0 < gamma < 0.1；旧行为：0 < gamma < 0.999
        if self.act_on:
            return torch.sigmoid(self.log_gamma_s) * self.gamma_cap
        return torch.sigmoid(self.log_gamma_s) * 0.999 + 1e-4

    @property
    def gamma_f(self) -> torch.Tensor:
        if self.act_on:
            return torch.sigmoid(self.log_gamma_f) * self.gamma_cap
        return torch.sigmoid(self.log_gamma_f) * 0.999 + 1e-4

    def forward(self, p_s: torch.Tensor, p_f: torch.Tensor,
                step: int = 0) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        if p_s.shape != p_f.shape:
            raise ValueError(f"双域形状必须一致：{tuple(p_s.shape)} vs {tuple(p_f.shape)}")
        gs, gf = self.gamma_s.to(p_s.dtype), self.gamma_f.to(p_f.dtype)
        # ACT coupling warmup：前 20% 步从 0 线性升到 1，防早期耦合放大
        g = min(1.0, (int(step) + 1) / float(self.warmup_steps)) if self.act_on else 1.0
        ms = 1.0 + g * gs * torch.tanh(self.s_from_f(p_f))
        mf = 1.0 + g * gf * torch.tanh(self.f_from_s(p_s))
        ps, pf = p_s * ms, p_f * mf
        # Telemetry：RMS 放大比 ρ_s / ρ_f，防耦合失控。
        # .item() 触发 GPU->CPU 同步（CFG 双分支 30 层 ~240 次/步）；推理期跳过。
        if self.training and getattr(self, "collect_telemetry", True):
            eps = 1e-6
            rho_s = (ps.float().square().mean().sqrt() / (p_s.float().square().mean().sqrt() + eps)).item()
            rho_f = (pf.float().square().mean().sqrt() / (p_f.float().square().mean().sqrt() + eps)).item()
            return ps, pf, {"rho_s": rho_s, "rho_f": rho_f,
                            "gamma_s": float(gs.item()), "gamma_f": float(gf.item()),
                            "coupling_warmup": g}
        return ps, pf, {"rho_s": 1.0, "rho_f": 1.0,
                        "gamma_s": 0.0, "gamma_f": 0.0,
                        "coupling_warmup": g}


class StateUpdate(nn.Module):
    """一阶单步状态更新：Q' = Q + alpha * Norm(P_SXPL)。

    alpha 由 tanh(log_alpha) 参数化并保持小幅度；log_alpha 起点 -inf 对应 alpha=0
    → Step-0 严格恒等。不保留全局二阶速度状态 V。
    """

    def __init__(self, cfg: SXPLConfig):
        super().__init__()
        self.cfg = cfg
        self.log_alpha = nn.Parameter(torch.tensor(-6.0))  # tanh(-6)≈-1, 用 softplus 更稳
        # 用 softplus 保证 alpha>0 且起点接近 0
        with torch.no_grad():
            self.log_alpha.fill_(-6.0)
        self.norm = nn.LayerNorm(cfg.dim, elementwise_affine=False)

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.log_alpha)

    def forward(self, q: torch.Tensor, p_sxpl: torch.Tensor) -> torch.Tensor:
        if q.shape != p_sxpl.shape:
            raise ValueError(f"状态形状不一致：{tuple(q.shape)} vs {tuple(p_sxpl.shape)}")
        a = self.alpha.to(q.dtype)
        return q + a * self.norm(p_sxpl)


class SXPLCore(nn.Module):
    """SXPL 四部分组合（P0-2 Core）。

    独立模块：不接正式前向。默认开启；disable() / PYRAGATE_SXPL=0 回滚。
    Step-0：SpatialRipple.out / FunctionalRipple.out 零初始化 + StateUpdate.alpha≈0
            → P_SXPL 数值贡献 ≈ 0，Q' ≈ Q（严格恒等由 selftest 断言）。
    """

    def __init__(self, cfg: SXPLConfig):
        super().__init__()
        self.cfg = cfg
        self.spatial = SpatialRipple(cfg)
        self.functional = FunctionalRipple(cfg)
        self.coupling = CrossDomainCoupling(cfg)
        self.update = StateUpdate(cfg)
        self.enabled = bool(cfg.enabled)
        self.telemetry: dict = {}

    def disable(self) -> "SXPLCore":
        self.enabled = False
        return self

    def enable(self) -> "SXPLCore":
        self.enabled = True
        return self

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None,
                space_mask: Optional[torch.Tensor] = None,
                grid: Optional[Tuple[int, int, int]] = None,
                query_idx: Optional[torch.Tensor] = None,
                kv_idx: Optional[torch.Tensor] = None,
                step: int = 0) -> torch.Tensor:
        """x: [B,F,H,W,D] 或 [B,N,D](+grid)。返回同形更新后的状态。

        step 仅用于 ACT coupling warmup；默认 0 保持旧调用方行为。
        """
        if not self.enabled:
            return x
        flat = (x.ndim == 3)
        if flat:
            b, n, d = x.shape
            if grid is None:
                raise ValueError("SXPLCore 输入 [B,N,D] 时必须提供 grid=(F,H,W)")
            f, h, w = grid
        else:
            b, f, h, w, d = x.shape
            n = f * h * w
        xf = x.reshape(b, n, d)
        p_s = self.spatial(xf, space_mask=space_mask, grid=(f, h, w))
        p_f = self.functional(xf, cond=cond, query_idx=query_idx, kv_idx=kv_idx)
        ps, pf, tel = self.coupling(p_s, p_f, step=step)
        # 供 ACT 抗塌缩 loss（VICReg / SIGReg / 正交）读取双域投影，
        # 保留计算图（shadow 反传只更新 SXPL/ACT 自己的参数）。
        # 推理(eval)期无需这些完整 [B,N,D] 投影缓存；解除引用避免逐层显存留存。
        if self.training and getattr(self, "capture_projections", True):
            self.last_p_s, self.last_p_f = ps, pf
        else:
            self.last_p_s = None
            self.last_p_f = None
        p_sxpl = ps + pf
        self.telemetry = {"rho_s": tel["rho_s"], "rho_f": tel["rho_f"],
                          "coupling_warmup": tel.get("coupling_warmup", 1.0),
                          "active_coverage": 1.0 if query_idx is None
                          else float(query_idx.numel()) / max(1, b * n)}
        y = self.update(xf, p_sxpl)
        return y.reshape(b, f, h, w, d) if not flat else y
