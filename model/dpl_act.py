# -*- coding: utf-8 -*-
"""DPL ACT：Anti-Collapse Training 抗塌缩约束模块（对齐用户方案，SDS/4b5sds 口径）。

针对 100-step 实测暴露的 eff_rank 3072→64 塌缩 + coupling rho 放大 1.18。
本模块是独立的 loss/约束组件，供 dpl_shadow_train.py 组合进训练目标。

当前保留（2026-12-10 清理后，生产实际使用）：
  第一刀 rho 约束：rho = sigmoid(rho_raw) * 0.9，硬保证 <1（阻尼，波平息）。
  第二刀 反塌缩：VICReg 方差下限 + 协方差去冗余（256 维辅助投影）。
  ACT 增补：SIGReg 分组随机投影分布约束；双视图 stop-grad 一致性；可预测残差分解。

已删除的 Legacy 实现（设计意图已被 dpl.py 正式版吸收并接主线）：
  第三刀 SpatialResidualConv / SparseGroupMixer → dpl.py:SpatialRipple / FunctionalRipple
  TrustRegionCoupling → dpl.py:CrossDomainCoupling（gamma_cap=0.1 + warmup）
  第四刀 delta() 仍保留方法但生产未调用（out_norm/LayerNorm+scale）。

默认开启；PYRAGATE_DPL_ACT=0 回滚（loss 全 0，等价旧训练目标）。
全部数学在 CPU 可验证，不依赖 GPU kernel。
详见 operator_intel/md/OP_023_DPLACT_legacy_classification.md。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ACTConfig", "act_enabled", "bounded_rho", "vicreg_loss",
    "orthogonal_loss", "SIGReg", "predictable_residual",
    "view_consistency_loss", "DPLACT",
]
# 2026-12-10: SpatialResidualConv / SparseGroupMixer / TrustRegionCoupling 已删除，
# 正式实现在 dpl.py 的 SpatialRipple / FunctionalRipple / CrossDomainCoupling。


def act_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_DPL_ACT", "1")).lower() not in ("0", "false", "no", "off")


@dataclass
class ACTConfig:
    dim: int = 3072
    proj_dim: int = 256             # VICReg 辅助投影维度（方案建议 256）
    gamma_var: float = 1.0          # 方差下限
    lam_var: float = 0.05
    lam_cov: float = 0.05
    lam_orth: float = 0.01
    lam_sigreg: float = 0.0         # 第二阶段启用
    lam_inv: float = 0.0            # 第二阶段启用
    sig_samples: int = 64           # SIGReg 随机投影采样数
    sig_ts: int = 8                 # SIGReg t 采样点
    rho_max: float = 0.9            # 第一刀：rho 硬上界 <1
    alpha_max: float = 0.1          # trust-region 调制上界
    coupling_warmup_frac: float = 0.2
    total_steps: int = 100
    out_scale: float = 1e-3         # 第四刀：输出 scale 1e-6 → 1e-3
    enabled: bool = True

    def summary(self) -> dict:
        return {k: getattr(self, k) for k in (
            "dim", "proj_dim", "gamma_var", "lam_var", "lam_cov", "lam_orth",
            "lam_sigreg", "lam_inv", "rho_max", "alpha_max",
            "coupling_warmup_frac", "out_scale", "enabled")}


# ---- 第一刀：rho 硬约束 ----
def bounded_rho(rho_raw: torch.Tensor, rho_max: float = 0.9) -> torch.Tensor:
    """rho = sigmoid(raw)*rho_max，硬保证 0<rho<rho_max<1（阻尼，波必平息）。"""
    return torch.sigmoid(rho_raw) * float(rho_max)


# ---- 第二刀：VICReg 方差 + 协方差（256 维辅助投影）----
def vicreg_loss(z: torch.Tensor, gamma: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """z:[B,N,D_proj]。var 防通道失活，cov 防通道冗余。返回 (L_var, L_cov)。"""
    if z.numel() == 0:
        return z.sum() * 0.0, z.sum() * 0.0
    # 等价统计融合：z.float() 只做一次并复用（原实现 std/mean/zc 各转一遍）
    zf = z.float()
    # 方差：每个投影维的 std 低于 gamma 才罚
    std = zf.std(dim=0, unbiased=False)                    # [D_proj]
    l_var = F.relu(float(gamma) - std).pow(2).mean()
    # 协方差：中心化后非对角元平方（去冗余）
    zc = zf - zf.mean(dim=0, keepdim=True)
    if z.shape[0] <= 1:
        l_cov = z.new_zeros(())
    else:
        cov = (zc.T @ zc) / (z.shape[0] - 1)
        d = cov.shape[0]
        mask = ~torch.eye(d, dtype=torch.bool, device=cov.device)
        l_cov = cov[mask].pow(2).mean()
    return l_var, l_cov


# ---- 正交正则：群体混合矩阵行正交 ----
def orthogonal_loss(m: torch.Tensor) -> torch.Tensor:
    """m:[G,G] 群体混合矩阵，罚 M·M^T 偏离单位阵（防群体表征趋同）。"""
    mm = m.float() @ m.float().T
    return (mm - torch.eye(mm.shape[0], device=mm.device)).pow(2).mean()


# 2026-12-10 清理：SpatialResidualConv / SparseGroupMixer 已删除（Legacy）。
# 正式版见 dpl.py:SpatialRipple / FunctionalRipple，已接 DPLShadow.step()。
# 详见 md/OP_023_DPLACT_legacy_classification.md。

# ---- SIGReg：随机投影特征函数匹配高斯（分组，组内中心化）----
class SIGReg(nn.Module):
    def __init__(self, proj_dim: int, n_samples: int = 64, n_ts: int = 8, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        a = torch.randn(proj_dim, n_samples, generator=g)
        a = a / a.norm(dim=0, keepdim=True)              # 单位方向
        self.register_buffer("a", a)
        self.register_buffer("t", torch.linspace(0.5, 3.0, n_ts))
        # 默认做等价统计融合；PYRAGATE_DPL_ACT_SIGREG_FUSED=0 回滚到逐 t 循环。
        self._fused = str(os.environ.get("PYRAGATE_DPL_ACT_SIGREG_FUSED", "1")).strip().lower() not in (
            "0", "false", "no", "off")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z:[B,N,D_proj]，按 batch 分组、组内中心化。小样本组自动跳过。"""
        if z.shape[0] < 4:
            return z.sum() * 0.0
        zf = z.float()
        zc = zf - zf.mean(dim=1, keepdim=True)   # 组内中心化
        u = torch.einsum("bnd,dk->bnk", zc, self.a)
        if not self._fused:
            loss = z.new_zeros(())
            for t in self.t:
                phi_hat = torch.exp(1j * t * u).mean(dim=1)    # [B,K]
                phi_g = torch.exp(-t * t / 2)
                loss = loss + (phi_hat.abs() - phi_g).pow(2).mean()
            return loss / len(self.t)
        # 等价统计融合：Σ_t mean_{b,k}(|φ̂_t|-g_t)^2 / T
        #              == mean_{b,k,t}(|φ̂_t|-g_t)^2（同一批量、同一 exp/abs）
        # 一次复数 exp + 一次 mean 替代 T 次循环 launch；无参数/buffer 变化。
        t = self.t.to(u.dtype)
        phi_hat = torch.exp(1j * u.unsqueeze(-1) * t).mean(dim=1)   # [B,K,T]
        phi_g = torch.exp(-(t * t) / 2)                             # [T]
        return (phi_hat.abs() - phi_g.view(1, 1, -1)).pow(2).mean()


# ---- 可预测残差分解 ----
def predictable_residual(r: torch.Tensor, h: torch.Tensor,
                         target: Optional[nn.Module] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """R = R_predictable + R_uncertain。返回 (R_p, R_full诊断)。

    target: 轻量目标构造器 F_target(R,H,C)；None 时用局部时空一致性近似
    （3x3x3 局部均值，但保留运动边缘：用原残差与局部均值的加权和）。
    """
    r_full = r.detach()
    if target is None:
        if r.ndim == 5:     # [B,C,T,H,W]
            local = F.avg_pool3d(r_full.float(), (1, 3, 3), stride=1, padding=(0, 1, 1))
        elif r.ndim == 4:   # [B,T,H,W]
            local = F.avg_pool2d(r_full.float(), 3, stride=1, padding=1)
        else:
            return r_full, r_full
        # 不把高频当噪声：R_p = 0.5*局部结构 + 0.5*原残差
        rp = 0.5 * local + 0.5 * r_full.float()
        return rp.detach(), r_full
    return target(r_full, h).detach(), r_full


# ---- 双视图一致性（stop-gradient）----
def view_consistency_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """||sg(Z1) - Z2||^2，必须与 VICReg 配合（防两个视图都输出常量）。"""
    return F.mse_loss(z2.float(), z1.float().detach())


# 2026-12-10 清理：TrustRegionCoupling 已删除（Legacy）。
# 正式版见 dpl.py:CrossDomainCoupling（参数量完全相同 18,874,370，
# gamma_cap=0.1 + warmup 已接主线），dpl.py:304-309 有"旧 ACT 是孤儿模块"原话。

# ---- 总装 ----
class DPLACT(nn.Module):
    """ACT 总装：投影头 + SIGReg + 输出 LayerNorm/scale（不进正式输出）。"""

    def __init__(self, cfg: ACTConfig, groups: int = 8, group_dim: int = 64):
        super().__init__()
        self.cfg = cfg
        self.enabled = bool(cfg.enabled) and act_enabled()
        self.proj_s = nn.Linear(cfg.dim, cfg.proj_dim, bias=False)
        self.proj_f = nn.Linear(cfg.dim, cfg.proj_dim, bias=False)
        self.sigreg = SIGReg(cfg.proj_dim, cfg.sig_samples, cfg.sig_ts)
        self.out_norm = nn.LayerNorm(cfg.dim, elementwise_affine=False)
        # 2026-12-10 清理 Legacy 三件套（经实证 + 设计文档核实）：
        #   spatial  = SpatialResidualConv  → 正式版 dpl.py:SpatialRipple
        #   mixer    = SparseGroupMixer     → 正式版 dpl.py:FunctionalRipple
        #   coupling = TrustRegionCoupling  → 正式版 dpl.py:CrossDomainCoupling
        # 三者生产 forward 从不执行、合计 22.1M(93%) 参数死在 ckpt 里；
        # mixer.ortho() 是唯一 loss 出口但 grad 恒 0（mix=eye 正交损失=常数）。
        # 设计意图已被 dpl.py 正式版吸收并接入 DPLShadow.step()，故删除。
        # 保留 groups/group_dim 形参仅为构造签名兼容（不再使用）。
        self.rho_raw = nn.Parameter(torch.tensor(-2.0))
        self.telemetry: Dict = {}

    def disable(self) -> "DPLACT":
        self.enabled = False
        return self

    def enable(self) -> "DPLACT":
        self.enabled = True
        return self

    def rho(self) -> torch.Tensor:
        return bounded_rho(self.rho_raw, self.cfg.rho_max)

    def delta(self, p: torch.Tensor) -> torch.Tensor:
        """第四刀：delta 前 LayerNorm + scale 1e-3（不再 1e-6 锁死）。"""
        return self.cfg.out_scale * self.out_norm(p.float()).to(p.dtype)

    def losses(self, p_s: torch.Tensor, p_f: torch.Tensor,
               z2: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """返回各约束 loss（未加权），供训练组合。disabled 时全 0。"""
        zero = p_s.sum() * 0.0
        if not self.enabled:
            return {k: zero for k in ("var", "cov", "orth", "sigreg", "inv")}
        # 等价统计融合：float() 转换各做一次并复用（同值，无参数变化）
        psf = p_s.float()
        pff = p_f.float()
        z_s = self.proj_s(psf.reshape(-1, p_s.shape[-1]))
        z_f = self.proj_f(pff.reshape(-1, p_f.shape[-1]))
        v_s, c_s = vicreg_loss(z_s, self.cfg.gamma_var)
        v_f, c_f = vicreg_loss(z_f, self.cfg.gamma_var)
        # 2026-12-10 清理：mixer.ortho() 恒为 0（mix=eye 正交损失是常数，
        # grad=0，训练中 mix 永不更新），且与 dpl.py:FunctionalRipple.a_base
        # 是两套独立参数。正式的正交/群体交互约束已由 dpl.py 正式版承担。
        # 保留 "orth" key 返回 0，维持 dpl_shadow.py:279 的接口不变。
        out = {
            "var": (v_s + v_f) / 2,
            "cov": (c_s + c_f) / 2,
            "orth": zero,
            "sigreg": self.sigreg(z_s) if self.cfg.lam_sigreg > 0 else zero,
            "inv": zero,
        }
        if z2 is not None and self.cfg.lam_inv > 0:
            out["inv"] = view_consistency_loss(z_s, z2)
        return out

    def summary(self) -> dict:
        # 2026-12-10 清理：coupling 已删（TrustRegionCoupling 是 Legacy，
        # 正式版在 dpl.py:CrossDomainCoupling，gamma_cap=0.1+warmup 已接主线）。
        # alpha/coupling_warmup 保留 key 但返回中性值，接口兼容。
        return {"enabled": self.enabled, "cfg": self.cfg.summary(),
                "rho": float(self.rho().detach()), "alpha": None,
                "coupling_warmup": 1.0}
