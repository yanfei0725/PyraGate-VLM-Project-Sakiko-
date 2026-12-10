"""DPL — Dual-Domain Propagation Layer（双域传播层，P0-2 Core）

按用户 2026-12-08 方案：正式摒弃 FFN 命名，DPL 是 DiT Block 内部独立的特征传播计算层。
本文件只实现 **DPL Core 四部分**，是独立模块：不 import sakiko、不接正式前向、不改 ckpt。

四部分（方案 §2）：
  1. SpatialRipple      局部 3x3x3 DWConv + Space Mask（Mask 只控有效范围，不冒充省计算）
  2. FunctionalRipple   G 个可学习功能群体 + 低秩动态耦合 A_f(C) + 选择性 Query/KV Gather
  3. CrossDomainCoupling 双向有界调制 P̃_s=P_s⊙(1+γ_f·tanh(P_f)) / P̃_f 对称，γ∈(0,1)
  4. StateUpdate        一阶单步 Q'=Q+alpha·Norm(P_DPL)，无全局二阶 V 状态

硬约束（方案 §十.1 + 用户架构铁律）：
  - 不构建全局 N×N 稠密空间邻接矩阵；P0 不做多轮传播、不保留 V。
  - 不做传统 FFN 的 Expansion→Activation→Compression（无 4D 扩张）。
  - 不做逐 token 大型 G×G 耦合矩阵（用共享低秩调制）。
  - Step-0 严格恒等：out_gamma 零起步，P_DPL 输出乘 tanh(out_gamma)=0。
  - 默认开启，PYRAGATE_DPL=0 或 disable() 可回滚。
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
    "DPLConfig", "SpatialRipple", "FunctionalRipple",
    "CrossDomainCoupling", "StateUpdate", "DPLCore",
    "SpatialRippleSparse3N",   # opt-in 新类：三邻域稀疏消息传递（默认路径不启用）
]


def _env_on(name: str, default: bool = True) -> bool:
    raw = str(os.environ.get(name, "1" if default else "0")).lower()
    return raw not in ("0", "false", "no", "off")


def _state_norm_mode() -> str:
    """StateUpdate 归一化口径。

    默认 bound（2026-12-09 修复）：只做逐 token 有界化，不做单位化，
    保留输入尺度响应。
    可回滚：PYRAGATE_DPL_STATE_NORM=layernorm / rmsnorm（两者都会抹平尺度）。
    """
    raw = str(os.environ.get("PYRAGATE_DPL_STATE_NORM", "bound")).strip().lower()
    if raw in ("layernorm", "ln", "layer_norm"):
        return "layernorm"
    if raw in ("rmsnorm", "rms"):
        return "rmsnorm"
    return "bound"


class _BoundedNormNoAffine(nn.Module):
    """逐 token 有界化：x / (1 + |x|_rms / c)。

    设计意图（2026-12-09）：StateUpdate 需要的不是"归一化"而是"有界化"。
    实测证据（trace_scale_propagation）：
        |x| 放大 100 倍时 |p_dpl| 精确放大 98.3 倍（p_s/p_f 各 100 倍），
        说明传播域本身是尺度线性响应的；但 LayerNorm/RMSNorm 之后
        |norm| 比值只有 1.001 —— 尺度被单位化抹平，这才是
        "delta 模长恒定 38.0、与输入无关" 的真正根因。
    RMSNorm 同样归一化（x/rms(x) 对纯缩放完全不变），所以换 RMSNorm 无效
    （verify_state_norm_fix 实测 span 1.001 vs 1.006，两者一样）。

    bound 形式的性质：
      * 小输入 (|x| << c)：|out| ≈ |x| → 保留尺度响应
      * 大输入 (|x| >> c)：|out| → c → 有界，防耦合失控
      * 严格单调、C∞ 可导、无 eps 除零风险
    无参数 → state_dict 键不变，既有 ckpt 可 strict 加载。
    回滚：PYRAGATE_DPL_STATE_NORM=layernorm（旧行为逐位一致）。
    """

    def __init__(self, dim: int, bound: float = 1.0):
        super().__init__()
        self.dim = int(dim)
        self.bound = float(bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).clamp_min(0).sqrt()
        return x / (1.0 + rms / self.bound)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, bound={self.bound}"


class _RMSNormNoAffine(nn.Module):
    """无仿射 RMSNorm：x / sqrt(mean(x^2) + eps)。

    保留作为回滚/对照选项（PYRAGATE_DPL_STATE_NORM=rmsnorm）。
    注意：它对纯缩放完全不敏感（x/t 输入 → 输出不变），
    因此**不能**解决 delta 与输入无关的问题，仅用于 A/B 对照。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(ms + self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"


def _make_state_norm(dim: int, mode: str) -> nn.Module:
    if mode == "layernorm":
        return nn.LayerNorm(dim, elementwise_affine=False)
    if mode == "rmsnorm":
        return _RMSNormNoAffine(dim)
    return _BoundedNormNoAffine(dim)



@dataclass
class DPLConfig:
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
    # 2026-12-08 ACT：与 DPLShadowConfig.act / PYRAGATE_DPL_ACT 同源。
    # 默认 True；显式 False 或 env=0 时 coupling gamma 回到旧口径 0.999。
    act: bool = True
    enabled: bool = True

    @classmethod
    def from_env(cls, dim: int, groups: int = 8) -> "DPLConfig":
        a = max(1, int(cls.align))
        d = ((int(dim) + a - 1) // a) * a
        g = max(1, int(groups))
        return cls(dim=d, groups=g,
                   enabled=_env_on("PYRAGATE_DPL", True))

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

    def __init__(self, cfg: DPLConfig):
        super().__init__()
        self.cfg = cfg
        k = int(cfg.kernel)
        if k % 2 == 0:
            raise ValueError(f"DWConv3D kernel 必须为奇数，得到 {k}")
        self.dwconv = nn.Conv3d(cfg.dim, cfg.dim, kernel_size=k,
                                padding=k // 2, groups=cfg.dim, bias=False)
        # 缓存常量：不注册为参数/buffer，state_dict key 不变。
        self._pad = k // 2
        self._groups = int(cfg.dim)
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
        # Conv3d 需要 [B,D,F,H,W]。直接取 dwconv.weight 走 F.conv3d，
        # 与 self.dwconv(...) 逐 op 相同（bias=False，padding/groups 一致），
        # 省掉 nn.Module 前向的参数解包与属性查找；weight 仍是 state_dict 的
        # `dwconv.weight`，老 ckpt strict 加载不受影响。
        v = x5.permute(0, 4, 1, 2, 3)
        y = F.conv3d(v, self.dwconv.weight, None, padding=self._pad,
                     groups=self._groups).permute(0, 2, 3, 4, 1)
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

    def __init__(self, cfg: DPLConfig):
        super().__init__()
        self.cfg = cfg
        g, dg, d = cfg.groups, cfg.group_dim, cfg.dim
        if g * dg > d:
            raise ValueError(f"G*d_g={g*dg} > dim={d}，不允许 FFN 式扩张")
        self.group_map = nn.Linear(d, g * dg, bias=False)
        self.group_out = nn.Linear(g * dg, d, bias=False)
        self._g = int(g)
        self._gdg = int(g * dg)
        # 基础群体耦合 A_f^0：G×G（群体级，不是 token 级）
        self.a_base = nn.Parameter(torch.zeros(g, g))
        with torch.no_grad():
            self.a_base.fill_(1.0 / g)
        # 语义条件 C 的低秩增量：C_dim -> r -> G*G（共享）
        self.cond_down = nn.Linear(d, cfg.coupling_rank, bias=False)
        self.cond_up = nn.Linear(cfg.coupling_rank, g * g, bias=False)
        # 2026-12-09 条件分支死锁修复（默认开、可回滚）：
        # 原本 cond_up 严格 zero-init，意图是 Step-0 恒等（只有 out 零初始化就够了）。
        # 但实测训练 50 步后 cond_up 仍是 3072/3072 元素全零 —— 因为：
        #   ① shadow 调用 core(xg) 从未传 cond → 该分支连前向都不走；
        #   ② 即便走了，zero-init 的 up 层会让 down 层梯度恒为 0，永久死锁。
        # Step-0 恒等由 self.out（zero-init）+ alpha≈0 双保险，本来就不需要
        # cond_up 也零初始化。这里改成小幅度非零初始化，打破死锁。
        # 回滚：PYRAGATE_DPL_COND_ZERO_INIT=1（恢复旧零初始化）。
        with torch.no_grad():
            if _env_on("PYRAGATE_DPL_COND_ZERO_INIT", False) is False:
                nn.init.normal_(self.cond_up.weight, std=1.0 / max(1.0, float(g * g)))
            else:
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
        # 群体间传播：z @ A^T（只在 G 维，无 N×N）。
        # 两条路径数学同一式 out[n,h,d]=Σ_g z[n,g,d]*a[g,h]，已逐位验证等价：
        #   * 小 workload 保留原 einsum（微基准 B*N<=256 时比手写 bmm 快 ~2x，
        #     因为 bmm 的 reshape/expand/transpose 开销占主导）；
        #   * 大 workload 用合并 B*N 的 bmm（einsum 在大张量上会走低效 contract，
        #     实测 4x256x8x64：7.23ms -> 0.27ms）。
        # 两者都不建 N×N 矩阵；分支只按 shape，不改变任何数值语义。
        if b * n <= 256:
            if a.dim() == 3:
                zp = torch.einsum("bngd,bgh->bnhd", z, a)
            else:
                zp = torch.einsum("bngd,gh->bnhd", z, a)
        else:
            zb = z.reshape(b * n, self._g, dg).transpose(1, 2)   # [B*N,dg,G]
            if a.dim() == 3:
                ab = a.unsqueeze(1).expand(b, n, self._g, self._g).reshape(
                    b * n, self._g, self._g)
            else:
                ab = a.unsqueeze(0).expand(b, n, self._g, self._g).reshape(
                    b * n, self._g, self._g)
            zp = torch.bmm(zb, ab).transpose(1, 2).reshape(b, n, self._g, dg)
        # 选择性 Query/KV Gather（方案 §2.3）：不对所有 query 做全量操作
        if query_idx is not None:
            if query_idx.ndim != 2:
                raise ValueError("query_idx 须为 [B,K]")
            k = query_idx.size(1)
            xg = x.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, d))
            zp3 = zp.reshape(b, n, self._gdg)   # [B,N,G*dg] 3D 再 gather
            zg = zp3.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, self._gdg))
            y = self.group_out(zg) + xg
            # scatter 回：仅更新被选中的 query（其余位置保持 0 增量）
            out = torch.zeros_like(x)
            out.scatter_(1, query_idx.unsqueeze(-1).expand(-1, -1, d), y)
            return self.out(out)
        return self.out(self.group_out(zp.reshape(b, n, self._gdg)))


class CrossDomainCoupling(nn.Module):
    """双域交叉耦合：有界双向调制，不是简单相加。

    P̃_s = P_s ⊙ (1 + γ_s·tanh(Proj(P_f)))
    P̃_f = P_f ⊙ (1 + γ_f·tanh(Proj(P_s)))
    P_DPL = P̃_s + P̃_f
    γ 通过 tanh 参数化保证 |γ| < 1，避免幅值无约束增长。
    """

    def __init__(self, cfg: DPLConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.s_from_f = nn.Linear(d, d, bias=False)
        self.f_from_s = nn.Linear(d, d, bias=False)
        self.log_gamma_s = nn.Parameter(torch.tensor(math.log(cfg.domain_gamma)))
        self.log_gamma_f = nn.Parameter(torch.tensor(math.log(cfg.domain_gamma)))
        # 2026-12-08 ACT 第一刀（默认开）：把真正参与 DPLCore 前向的耦合幅度
        # 从 <0.999 收到 <0.1（TrustRegionCoupling.alpha_max），并加 coupling warmup。
        # 之前的 ACT 只在独立脚本里算 loss，主线 DPLCore 的 rho 仍可放大到 1.18，
        # 属于孤儿模块。这里才是 rho 约束真正生效的位置。
        # 回滚：PYRAGATE_DPL_ACT=0 → gamma_cap=0.999、warmup=1（旧行为逐位一致）。
        self.act_on = bool(getattr(cfg, "act", True)) and _env_on("PYRAGATE_DPL_ACT", True)
        self.gamma_cap = 0.1 if self.act_on else 0.999
        self.warmup_steps = max(1, int(float(os.environ.get(
            "PYRAGATE_DPL_ACT_WARMUP_FRAC", "0.2")) * 100))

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
        # 共享归约：分母的 p_s/p_f RMS 只算一次，不再为分子分母各算一遍；
        # 同一批归约、同一 eps、同一 .item()，数值逐位相同。
        eps = 1e-6
        rms_s0 = p_s.float().square().mean().sqrt()
        rms_f0 = p_f.float().square().mean().sqrt()
        rho_s = (ps.float().square().mean().sqrt() / (rms_s0 + eps)).item()
        rho_f = (pf.float().square().mean().sqrt() / (rms_f0 + eps)).item()
        return ps, pf, {"rho_s": rho_s, "rho_f": rho_f,
                        "gamma_s": float(gs.item()), "gamma_f": float(gf.item()),
                        "coupling_warmup": g}


class StateUpdate(nn.Module):
    """一阶单步状态更新：Q' = Q + alpha * Norm(P_DPL)。

    alpha 由 tanh(log_alpha) 参数化并保持小幅度；log_alpha 起点 -inf 对应 alpha=0
    → Step-0 严格恒等。不保留全局二阶速度状态 V。

    2026-12-09 归一化口径修复（默认开、可回滚）：
    旧实现用 nn.LayerNorm(dim, elementwise_affine=False)，把 P_DPL 强制归一到
    单位方差 → 输出幅度自由度被彻底抹掉。实测（trace_scale_propagation）：
        |x| 放大 100 倍 → |p_dpl| 精确放大 98.3 倍（传播域本身尺度线性响应）
                       → |LayerNorm(p_dpl)| 比值只有 1.001（尺度被抹平）
                       → |delta| 常数 38.0，与输入无关
    梯度只能把 alpha 从 0.0025 顶到 0.6857（275 倍、趋近饱和）来降 loss，
    方向完全学不出来（cos(delta, 真实残差目标) = -0.0028 ≈ 随机基线）。
    修法：LayerNorm → 有界化 _BoundedNormNoAffine（x / (1 + rms(x)/c)）。
      * 小输入保留尺度响应，大输入饱和到 c，兼顾"能学"与"不失控"
      * 无参数，state_dict 键不变，既有 ckpt 可 strict 加载
    注意：RMSNorm 无效（x/rms(x) 对纯缩放完全不变，实测 span 1.001 vs 1.006），
    保留它只为 A/B 对照。
    回滚：PYRAGATE_DPL_STATE_NORM=layernorm（旧行为逐位一致）/ rmsnorm（对照）
    """

    def __init__(self, cfg: DPLConfig):
        super().__init__()
        self.cfg = cfg
        self.log_alpha = nn.Parameter(torch.tensor(-6.0))  # tanh(-6)≈-1, 用 softplus 更稳
        # 用 softplus 保证 alpha>0 且起点接近 0
        with torch.no_grad():
            self.log_alpha.fill_(-6.0)
        self._norm_mode = _state_norm_mode()
        self.norm = _make_state_norm(cfg.dim, self._norm_mode)

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.log_alpha)

    def forward(self, q: torch.Tensor, p_dpl: torch.Tensor) -> torch.Tensor:
        if q.shape != p_dpl.shape:
            raise ValueError(f"状态形状不一致：{tuple(q.shape)} vs {tuple(p_dpl.shape)}")
        a = self.alpha.to(q.dtype)
        if self._norm_mode == "bound":
            # 有界 norm 融合：把 _BoundedNormNoAffine.forward 的算子序列
            # 内联到这里，省一次 nn.Module 前向调用；操作与顺序完全相同
            # （pow → mean → clamp_min → sqrt → div → add），逐位等价。
            bound = self.norm.bound
            rms = p_dpl.pow(2).mean(dim=-1, keepdim=True).clamp_min(0).sqrt()
            pn = p_dpl / (1.0 + rms / bound)
        else:
            # layernorm / rmsnorm 回滚路径保持原模块调用。
            pn = self.norm(p_dpl)
        return q + a * pn


class DPLCore(nn.Module):
    """DPL 四部分组合（P0-2 Core）。

    独立模块：不接正式前向。默认开启；disable() / PYRAGATE_DPL=0 回滚。
    Step-0：SpatialRipple.out / FunctionalRipple.out 零初始化 + StateUpdate.alpha≈0
            → P_DPL 数值贡献 ≈ 0，Q' ≈ Q（严格恒等由 selftest 断言）。
    """

    def __init__(self, cfg: DPLConfig):
        super().__init__()
        self.cfg = cfg
        self.spatial = SpatialRipple(cfg)
        self.functional = FunctionalRipple(cfg)
        self.coupling = CrossDomainCoupling(cfg)
        self.update = StateUpdate(cfg)
        self.enabled = bool(cfg.enabled)
        self.telemetry: dict = {}

    def disable(self) -> "DPLCore":
        self.enabled = False
        return self

    def enable(self) -> "DPLCore":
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
                raise ValueError("DPLCore 输入 [B,N,D] 时必须提供 grid=(F,H,W)")
            f, h, w = grid
        else:
            b, f, h, w, d = x.shape
            n = f * h * w
        xf = x.reshape(b, n, d)
        # 注意：必须传 xf（3D），让 spatial 也返回 [B,N,D]；
        # 若直接传 5D x 会得到 5D p_s，与 p_f 形状不一致（已实测踩坑）。
        # 这里复用已算好的 grid 元组，避免重复构造。
        _grid = (f, h, w)
        p_s = self.spatial(xf, space_mask=space_mask, grid=_grid)
        p_f = self.functional(xf, cond=cond, query_idx=query_idx, kv_idx=kv_idx)
        ps, pf, tel = self.coupling(p_s, p_f, step=step)
        # 供 ACT 抗塌缩 loss（VICReg / SIGReg / 正交）读取双域投影，
        # 保留计算图（shadow 反传只更新 DPL/ACT 自己的参数）。
        self.last_p_s, self.last_p_f = ps, pf
        p_dpl = ps + pf
        self.telemetry = {"rho_s": tel["rho_s"], "rho_f": tel["rho_f"],
                          "coupling_warmup": tel.get("coupling_warmup", 1.0),
                          "active_coverage": 1.0 if query_idx is None
                          else float(query_idx.numel()) / max(1, b * n)}
        y = self.update(xf, p_dpl)
        return y.reshape(b, f, h, w, d) if not flat else y


class SpatialRippleSparse3N(nn.Module):
    """opt-in 新类：三邻域稀疏消息传递（t/h/w 三个 1D depthwise conv）。

    与 SpatialRipple 的 3x3x3 全核 **数学不同**（27 MAC → 9 MAC），
    因此不能静默替换默认路径。本类默认不被 DPLCore 使用、不注册进任何
    正式 ckpt；要使用需显式构造该类并单独训练/验收。

    说明：本版 SpatialRipple 的 space_mask 本就是逐元素稀疏乘，并不存在
    "稠密 mask einsum"；三邻域替代方案只在需要更便宜的局部传播时才有意义。
    """

    def __init__(self, cfg: DPLConfig):
        super().__init__()
        self.cfg = cfg
        k = int(cfg.kernel)
        if k % 2 == 0:
            raise ValueError(f"kernel 必须奇数，得到 {k}")
        d = cfg.dim
        pad = k // 2
        self.conv_t = nn.Conv3d(d, d, (k, 1, 1), padding=(pad, 0, 0), groups=d, bias=False)
        self.conv_h = nn.Conv3d(d, d, (1, k, 1), padding=(0, pad, 0), groups=d, bias=False)
        self.conv_w = nn.Conv3d(d, d, (1, 1, k), padding=(0, 0, pad), groups=d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.n_add = 3 * k
        self.n_mul_orig = k ** 3

    def forward(self, x: torch.Tensor, space_mask: Optional[torch.Tensor] = None,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        if x.ndim == 3:
            if grid is None:
                raise ValueError("需提供 grid=(F,H,W)")
            b, n, d = x.shape
            f, h, w = grid
            if n != f * h * w:
                raise ValueError(f"N={n} != F*H*W={f*h*w}")
            x5 = x.reshape(b, f, h, w, d)
            flat = True
        elif x.ndim == 5:
            x5, flat = x, False
        else:
            raise ValueError(f"输入须为 [B,F,H,W,D] 或 [B,N,D]，得到 {tuple(x.shape)}")
        b, f, h, w, d = x5.shape
        v = x5.permute(0, 4, 1, 2, 3)
        v = self.conv_w(self.conv_h(self.conv_t(v)))
        y = v.permute(0, 2, 3, 4, 1)
        y = self.out(y)
        if space_mask is not None:
            m = space_mask
            if m.ndim == 4:
                m = m.unsqueeze(-1)
            y = y * m.to(y.dtype)
        return y.reshape(b, f * h * w, d) if flat else y
