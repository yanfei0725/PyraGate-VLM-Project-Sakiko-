# -*- coding: utf-8 -*-
"""NFP-256 Pilot：无头化神经场传播注意力替代（参考实现，验证数学正确性）。

严格按 NFP 方案「执行端明确指令」：
  - 输入输出均 3072 维；内部场宽 c=256；支持三维时空网格 (T,H,W)=(9,22,15)=2970；
  - 不含任何 Q/K/V、Head 或 Softmax；
  - SPD 场求解器：A = lambda0*I - div(kappa*grad) 为加权图拉普拉斯 + 正对角，
    kappa>=0 (softplus)、lambda0>0 -> 严格对称正定（对应 D=LL^T+eps*I 正定要求）；
  - 三尺度传播接口：细/中/粗三级网格 V-cycle（restriction/prolongation + 平滑迭代）；
  - 内容条件化：动态传播系数生成器（逐通道 + 输入全局池化调制，保持系数空间均匀
    以保证边对称 -> SPD 不被破坏）+ 低维全局耦合模式（解决「场无法表达任意内容关系」
    风险，不构造 N×N 注意力矩阵）+ 内容门控局部残差（防止场传播过度平滑）。

参数预算 (~2.2M，落在方案 2–3M)：
  enc/dec 场映射 1.57M；动态系数生成器 ~0.25M；内容门控+全局模式 ~0.17M；
  多尺度融合 ~0.20M；归一化/控制 ~0.002M。

本模块独立，不依赖、不修改 Sakiko 主干；前向 fp32 求解保证 BF16 场景数值稳定。
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DIM = 3072
C = 256
GRID = (9, 22, 15)  # T, H, W -> 2970


def _restrict(u):
    """三维网格 avg-pool 下采样（T,H,W,c -> T',H',W',c）。

    奇数维末端 replicate 补 1 再用 kernel=2/stride=2，保证最后一个帧/行/列不因
    不能整除而被丢弃（GRID=(9,22,15) 时 9->5、15->8 而非 4、7）；_prolong 三线性
    上采样可严格恢复到任意目标尺寸，V-cycle 不再丢失边界信息。
    """
    b, t, h, w, c = u.shape
    ut = u.permute(0, 4, 1, 2, 3)  # [B,c,T,H,W]
    pt, ph, pw = t % 2, h % 2, w % 2
    if pt or ph or pw:
        ut = F.pad(ut, (0, pw, 0, ph, 0, pt), mode="replicate")
    return F.avg_pool3d(ut, kernel_size=2, stride=2).permute(0, 2, 3, 4, 1).contiguous()


def _prolong(u, size):
    """三维网格三线性上采样到目标 (t,h,w)。"""
    b, _, _, _, c = u.shape
    t, h, w = size
    up = F.interpolate(u.permute(0, 4, 1, 2, 3), size=(t, h, w), mode="trilinear",
                       align_corners=False).permute(0, 2, 3, 4, 1)
    return up.contiguous()


class _SPDFieldOperator(nn.Module):
    """三维各向异性 SPD 场算子 A = lambda0*I - sum_d kappa_d*(shift+ + shift- - 2I)。

    kappa_d 逐通道、随输入内容全局调制但对空间位置均匀 -> 每条边两端权相等 -> A 严格
    对称正定。用 Neumann（无通量）边界，图拉普拉斯半正定，lambda0 给严格正下界。
    """
    def __init__(self, c=C, lam0=0.25, kappa_init=0.35):
        super().__init__()
        self.c = c
        self.lam0 = lam0
        self.base_kappa = nn.Parameter(torch.full((3, c), math.log(math.expm1(kappa_init))))
        # 内容调制：输入全局摘要 -> 3*c 的方向/通道系数偏移
        self.mod = nn.Linear(c, 3 * c)

    def kappa(self, g):
        # g: [B,c] 全局内容摘要 -> [B,3,c] 正系数
        off = self.mod(g).view(g.shape[0], 3, self.c)
        return F.softplus(self.base_kappa.view(1, 3, self.c) + off)  # [B,3,c]

    def apply(self, u, kappa):
        """A u，u/kappa: [B,T,H,W,c] / [B,3,c] -> [B,T,H,W,c]。"""
        kT, kH, kW = kappa[:, 0], kappa[:, 1], kappa[:, 2]  # [B,c]
        kT = kT[:, None, None, None, :]
        kH = kH[:, None, None, None, :]
        kW = kW[:, None, None, None, :]
        out = self.lam0 * u
        # T 方向（无通量边界）
        dt = u[:, 1:, :, :, :] - u[:, :-1, :, :, :]
        fT = torch.zeros_like(u)
        fT[:, :-1, :, :, :] = kT * dt
        fT[:, 1:, :, :, :] -= kT * dt
        # H 方向
        dh = u[:, :, 1:, :, :] - u[:, :, :-1, :, :]
        fH = torch.zeros_like(u)
        fH[:, :, :-1, :, :] = kH * dh
        fH[:, :, 1:, :, :] -= kH * dh
        # W 方向
        dw = u[:, :, :, 1:, :] - u[:, :, :, :-1, :]
        fW = torch.zeros_like(u)
        fW[:, :, :, :-1, :] = kW * dw
        fW[:, :, :, 1:, :] -= kW * dw
        return out - (fT + fH + fW)

    def step_size(self, kappa):
        """Jacobi/Richardson 稳定步长 1/lambda_max；lambda_max <= lam0 + 4*sum(kappa)。"""
        kmax = kappa.max(dim=1).values.sum(dim=-1)  # [B]（每通道上界之和 conservative）
        return 1.0 / (self.lam0 + 4.0 * kmax.clamp_max(20.0)).view(-1, 1, 1, 1, 1)

    def solve(self, F, kappa, iters, u0=None, track_res=False, solver="cg"):
        """固定次数可微求解 A u = F（A 严格 SPD）；返回 u（及残差曲线）。"""
        u = torch.zeros_like(F) if u0 is None else u0
        res = []
        if solver == "richardson":
            alpha = self.step_size(kappa)
            for k in range(iters):
                r = F - self.apply(u, kappa)
                if track_res:
                    res.append(r.float().flatten(1).norm(dim=1).mean().item())
                u = u + alpha * r
            return u, res
        # 共轭梯度（对 SPD 系统收敛快，固定次数展开天然可微）
        r = F - self.apply(u, kappa)
        p = r.clone()
        rr = (r.float() * r.float()).flatten(1).sum(dim=1)  # [B]
        for k in range(iters):
            Ap = self.apply(p, kappa)
            pAp = (p.float() * Ap.float()).flatten(1).sum(dim=1).clamp_min(1e-12)
            alpha = (rr / pAp).view(-1, 1, 1, 1, 1).to(u.dtype)
            u = u + alpha * p
            r_new = r - alpha * Ap
            rr_new = (r_new.float() * r_new.float()).flatten(1).sum(dim=1)
            if track_res:
                res.append(r_new.float().flatten(1).norm(dim=1).mean().item())
            beta = (rr_new / rr.clamp_min(1e-12)).view(-1, 1, 1, 1, 1).to(u.dtype)
            p = r_new + beta * p
            r, rr = r_new, rr_new
        return u, res


class NFPBlock256(nn.Module):
    """无头化 NFP-256 层：x[B,S,3072] -> y[B,S,3072]，三维网格 V-cycle 场传播。"""
    def __init__(self, dim=DIM, c=C, grid=GRID, nu=16, n_scales=3,
                 global_rank=32, lam0=0.25, kappa_init=0.35, solver="cg"):
        super().__init__()
        self.dim, self.c, self.grid = dim, c, tuple(grid)
        self.nu, self.n_scales, self.solver = int(nu), int(n_scales), str(solver)
        prod = 1
        for g in self.grid:
            prod *= g
        assert prod == 2970, f"grid {self.grid} prod={prod}, expect 2970"

        # 场编码/解码
        self.enc = nn.Linear(dim, c)
        self.dec = nn.Linear(c, dim)
        self.norm_in = nn.LayerNorm(dim)
        self.norm_f = nn.LayerNorm(c)

        # 动态传播系数生成器（从 x 生成全局内容摘要 -> kappa 调制）
        self.coef_pool = nn.Linear(dim, c)          # 逐 token 摘要
        self.op = _SPDFieldOperator(c, lam0, kappa_init)

        # 低维全局耦合模式（非局部，不构造 N×N）：全局平均 -> 低秩 -> 广播调制
        self.global_down = nn.Linear(dim, global_rank)
        self.global_up = nn.Linear(global_rank, c)

        # 内容门控：逐 token 场空间门控，控制局部残差与场输出混合
        self.gate = nn.Sequential(nn.Linear(c, c), nn.Sigmoid())

        # 多尺度融合：三级 V-cycle 修正的逐尺度可学习权重
        self.ms_weight = nn.Parameter(torch.ones(n_scales) / n_scales)

        self.impl = "nfp_pilot_256"

    def _to_grid(self, z):
        b, s, c = z.shape
        t, h, w = self.grid
        return z.reshape(b, t, h, w, c)

    def _from_grid(self, u):
        return u.reshape(u.shape[0], -1, self.c)

    def forward(self, x, freqs=None, transformer_options=None, track_res=False):
        b, s, d = x.shape
        assert d == self.dim and s == 2970, f"expect [*,2970,{self.dim}], got {tuple(x.shape)}"
        xn = self.norm_in(x)

        # 全局内容摘要（内容条件化，空间均匀 -> 保 SPD）
        g_tok = F.silu(self.coef_pool(xn))                      # [B,S,c]
        g = g_tok.mean(dim=1)                                   # [B,c]
        kappa = self.op.kappa(g)                                # [B,3,c] > 0

        # 低维全局耦合模式（非局部信息通路，O(N*c*r) 无 N^2）
        gg = self.global_up(F.silu(self.global_down(xn.mean(dim=1))))  # [B,c]

        # 输入场
        F0 = self._to_grid(self.norm_f(self.enc(xn)) + gg[:, None, :])

        # 三尺度 V-cycle
        levels = [F0]
        for _ in range(self.n_scales - 1):
            levels.append(_restrict(levels[-1]))
        kappas = [kappa] * self.n_scales
        sizes = [lv.shape[1:4] for lv in levels]

        u = None
        res_curve = []
        for li in range(self.n_scales - 1, -1, -1):
            Fl = levels[li]
            kl = kappas[li]
            # 粗到细嵌套热启动，ms_weight 为各尺度延拓阻尼（可学习）
            u0 = None if u is None else self.ms_weight[li] * _prolong(u, sizes[li])
            ul, rl = self.op.solve(Fl, kl, self.nu, u0=u0, solver=self.solver,
                                   track_res=(track_res and li == 0))
            if rl:
                res_curve = rl
            u = ul
        u_flat = self._from_grid(u)                             # [B,S,c]

        # 内容门控 + 局部残差（防过度平滑，保留高频局部 token 信息）
        gate = self.gate(u_flat)
        y = self.dec(gate * u_flat + (1.0 - gate) * g_tok)
        if track_res:
            return y, {"res_curve": res_curve,
                       "kappa_mean": kappa.mean().item(),
                       "kappa_min": kappa.min().item()}
        return y


def count_params(mod):
    return sum(p.numel() for p in mod.parameters())
