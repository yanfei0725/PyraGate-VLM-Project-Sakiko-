"""真 SXPLCore 四部分紧凑原生核心 (teacher-free, 有理函数激活, K 步状态递归)。

★ 与作废的 ASTRRSXPL 的根本区别:
  ASTRRSXPL = 自建 pointwise 递归 MLP (Ein/K步 sAᵀ+xBᵀ+c→R(u)/Eout), 不是 SXPL。
  本类直接使用 sxpl_core.py 的真四部分:
    SpatialRipple(3x3x3 空间涟漪) + FunctionalRipple(G 功能群 + 群耦合 a_base)
    + CrossDomainCoupling(双域有界调制) + StateUpdate(一阶状态更新)
  激活 = ChebRational 有理函数 (替换 STI.install 的 GELU), 状态在紧凑 ds=G*dg 空间
  内递归 K 步, teacher-free (不保留教师 W1/W2 全宽), 装进 M85 FFN 槽。

接口对齐 ASTRRSXPL, 供 k2n E1/E2/E3/E4 整套协议原样调用:
  __init__(ds, K, rat), forward(x, return_traj=False)->(y,outs,states),
  init_weight_gene(W1,b1,W2,b2,idx), nparams()
"""
import sys, os, math, types
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.environ.get("PYRA_K_ROOT", "K:" if os.name == "nt" else "<K_ROOT>") + "/ai/2026-12-01-16-45-03/sxpl_repo/src")
import sxpl_core as SC
import sxpl_teacher_init as STI

D = 3072
STI.install()  # StateUpdate→scale 线性传播; CrossDomainCoupling→skip 分支


class TrueSXPLCoreNative(nn.Module):
    """真 SXPLCore 四部分 + ChebRational + K 步递归, 紧凑 ds, teacher-free。"""
    def __init__(self, ds, K, rat, grid=(9, 15, 22), use_spatial=True, use_coupling=True):
        super().__init__()
        self.ds = ds; self.K = K; self.grid = grid
        self.use_spatial = use_spatial; self.use_coupling = use_coupling
        # 选 G, dg 使 G*dg == ds (紧凑, 不扩张, ds<=D)
        dg = 64
        G = ds // dg
        assert G * dg == ds and G >= 1, f"ds={ds} 须被 64 整除"
        cfg = SC.SXPLConfig(dim=ds, groups=G, group_dim=dg, enabled=True)
        self.cfg = cfg
        # 真 SXPLCore 四部分
        self.spatial = SC.SpatialRipple(cfg)
        self.functional = SC.FunctionalRipple(cfg)
        self.coupling = SC.CrossDomainCoupling(cfg)
        self.update = SC.StateUpdate(cfg)
        # 课堂线性传播 scale (STI.install 口径) + K 步增量门控 alpha[k] (对齐方案)
        with torch.no_grad():
            self.update.register_parameter("scale", nn.Parameter(torch.ones((), dtype=torch.float32)))
            self.update.log_alpha.fill_(1.0)
        self.step_gate = nn.Parameter(torch.tensor([1.0] + [0.25] * (K - 1), dtype=torch.float32))
        # 桥接 D <-> ds
        self.Ein = nn.Linear(D, ds, bias=True)
        self.Eout = nn.Linear(ds, D)
        # functional 满结构: group_map(ds→ds) + 有理激活 + a_base 群耦合 + group_out(ds→ds)
        with torch.no_grad():
            self.functional.group_map.weight.copy_(torch.eye(ds) * 0.01)
            self.functional.group_out.weight.copy_(torch.eye(ds))
            self.functional.a_base.copy_(torch.eye(G))
            if hasattr(self.functional, "map_bias"): self.functional.map_bias.zero_()
            if hasattr(self.functional, "out_bias"): self.functional.out_bias.zero_()
            self.Ein.weight.zero_()
        self.spatial.skip = not use_spatial
        self.coupling.skip = not use_coupling
        for k, v in rat.items(): self.register_buffer(f"rat_{k}", v)
        # 把功能群激活换成 ChebRational 有理函数 (替换 STI.install 的 GELU)
        self.functional._rat_ref = {k: v for k, v in rat.items()}
        self.functional.forward = types.MethodType(_fr_rational, self.functional)

    def R(self, u):
        """ChebRational 有理函数 (HI2 系数, 与 ASTRRSXPL.R 完全同口径)。"""
        un = ((u - self.rat_mu) / self.rat_sig.clamp(min=1e-3)).clamp(-10, 10)
        T0 = torch.ones_like(un); p = self.rat_p
        P = p[0] * T0; T1 = un; P = P + p[1] * T1
        for i in range(2, len(p)):
            Tn = 2 * un * T1 - T0; P = P + p[i] * Tn; T0, T1 = T1, Tn
        q = F.softplus(self.rat_q); u2 = un * un
        Q = 1 + q[0] * u2 + q[1] * u2 ** 2 + q[2] * u2 ** 3
        return P / Q

    def _spatial_pointwise(self, s):
        """E1/E2 随机 token 采样无 3D 网格时, 空间涟漪取 3x3x3 中心项 (逐通道缩放), 保留空间域梯度。"""
        if not self.use_spatial:
            return torch.zeros_like(s)
        c = self.spatial.dwconv.weight[:, 0, 1, 1, 1]  # [ds]
        return self.spatial.out(s * c.view(1, 1, -1))

    def _one_step(self, s, inp, grid=None, gate=1.0):
        """s: 累积状态 [1,N,ds]; inp: 本步输入 [1,N,ds]。四部分全部走 3D 形状。"""
        p_f = self.functional(inp)                                    # 功能群有理传播
        if grid is not None:
            p_s = self.spatial(inp, grid=grid)                        # 真 3x3x3 空间涟漪
        else:
            p_s = self._spatial_pointwise(inp)
        if self.use_coupling:
            ps, pf, _ = self.coupling(p_s, p_f, step=0)               # 双域有界调制
        else:
            ps, pf = p_s, p_f
        s = self.update(s, gate * (ps + pf))                          # 一阶状态更新 (s += scale*gate*(ps+pf))
        return s

    def forward(self, x, return_traj=False, grid=None):
        """x: [N,D] (E1/E2) 或 [B,N,D] (E3/E4 完整网格)。"""
        flat = (x.ndim == 2)
        if flat:
            z = self.Ein(x).unsqueeze(0)
        else:
            b, n, d = x.shape
            z = self.Ein(x.reshape(-1, d)).unsqueeze(0)  # [1,B*N,ds]
        s = torch.zeros_like(z)                   # 累积状态从 0 起步 (K=1 精确对齐权重基因)
        full_grid = (not flat) and (self.grid[0] * self.grid[1] * self.grid[2] == x.shape[1])
        g = grid if grid is not None else (self.grid if full_grid else None)
        outs, states = [], []
        for k in range(self.K):
            s = self._one_step(s, z if k == 0 else s, grid=g, gate=self.step_gate[k])
            if return_traj:
                states.append(s.squeeze(0))
                outs.append(self.Eout(s).squeeze(0))
        y = self.Eout(s).squeeze(0)
        if not flat:
            y = y.reshape(b, n, D)
        return (y, outs, states) if return_traj else y

    def nparams(self): return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def init_weight_gene(self, W1, b1, W2, b2, idx):
        """L0 BoT 权重基因: 教师 top-ds 神经元主子空间 → 真 SXPLCore 初始状态。
        K=1, functional=eye, spatial/coupling=0 时:
          y = Eout(R(Ein(x))) = W2[:,idx]·R(W1[idx]x+b1[idx]) + b2 ≈ 教师 top-ds 重建。
        推理不含教师 W1/W2 全宽, 训练后为独立参数 (teacher-free)。"""
        self.Ein.weight.copy_(W1[idx])
        self.Ein.bias.copy_(b1[idx])
        self.Eout.weight.copy_(W2[:, idx])
        self.Eout.bias.copy_(b2)
        # 初始 functional 群内映射恒等, 双域耦合置零 (ms=mf=1), 使 K=1 = 教师 top-ds 重建
        with torch.no_grad():
            self.functional.group_map.weight.copy_(torch.eye(self.ds))
            self.update.scale.fill_(1.0)
            if hasattr(self.coupling, "s_from_f"): self.coupling.s_from_f.weight.zero_()
            if hasattr(self.coupling, "f_from_s"): self.coupling.f_from_s.weight.zero_()


def _fr_rational(self, x, cond=None, query_idx=None, kv_idx=None):
    """FunctionalRipple 前向: ChebRational 有理函数替换 GELU (真 SXPLCore 结构不变)。"""
    rat = self._rat_ref
    b, n, d = x.shape
    g, dg = self.cfg.groups, self.cfg.group_dim
    z = self.group_map(x).reshape(b, n, g, dg)
    if hasattr(self, "map_bias"):
        z = z + self.map_bias.view(1, 1, g, dg).to(z.dtype)
    a = self.a_base
    # 有理函数逐元素作用 (用模块寄存的 rat 系数)
    un = ((z - rat["mu"].view(1, 1, 1, -1)) / rat["sig"].clamp(min=1e-3).view(1, 1, 1, -1)).clamp(-10, 10)
    T0 = torch.ones_like(un); p = rat["p"].view(1, 1, 1, -1)
    P = p[..., 0] * T0; T1 = un; P = P + p[..., 1] * T1
    for i in range(2, p.shape[-1]):
        Tn = 2 * un * T1 - T0; P = P + p[..., i] * Tn; T0, T1 = T1, Tn
    q = F.softplus(rat["q"].view(1, 1, 1, -1)); u2 = un * un
    Q = 1 + q[..., 0] * u2 + q[..., 1] * u2 ** 2 + q[..., 2] * u2 ** 3
    z = (P / Q).to(z.dtype)
    if a.dim() == 3:
        zp = torch.einsum("bngd,bgh->bnhd", z, a)
    else:
        zp = torch.einsum("bngd,gh->bnhd", z, a)
    return self.group_out(zp.reshape(b, n, g * dg))


class TrueSXPLCoreV2(TrueSXPLCoreNative):
    """ARST-SXPL: Adaptive Rational State Transport (状态表达/输运最小开关)。

    对齐《思考了 28s》ARST-SXPL 设计:
      S_{t+1} = B_{t+1}^T [ Q_t B_t S_t + R_t(S_t,x) - D_t B_t S_t ]
      B_t : 输入条件化 Adaptive State Basis (asKAN Active Subspace)    -> variant B
      Q_t : 输入条件化正交状态旋转 (AUSSM 斜对称生成元, 保范数) + 受控耗散 D_t
                                                                    -> variant C
      R_t : 真 SXPLCore 四部分 + ChebRational 有理递归增量 (父类主体, 恒定)
    全部保持真 SXPLCore 四部分 + ChebRational + teacher-free, 不扩 ds,
    step0 精确退化 B0 (init_weight_gene 后 K=1 逐位对齐教师 top-ds)。
    variant ∈ {B0, B, C, D}: A=B0 原始基线, B=自适应状态基,
                             C=正交有理输运, D=B+C 组合协同。
    """
    def __init__(self, ds, K, rat, variant="D", rank=256, grid=(9, 15, 22),
                 use_spatial=True, use_coupling=True):
        super().__init__(ds, K, rat, grid=grid,
                         use_spatial=use_spatial, use_coupling=use_coupling)
        assert variant in ("B0", "B", "C", "D"), f"未知 variant={variant}"
        self.variant = variant
        r = min(rank, ds)
        self.use_basis = variant in ("B", "D")
        self.use_transport = variant in ("C", "D")
        if self.use_basis:
            # 输入条件化状态基 B(z) = I + ((s@U) * tanh(z@P)) @ V^T (rank r, 逐 token,
            # 无 N×ds×ds)。P 用极小随机初值(非精确 0): 避免 tanh(z@P)=0 使 U/V 一阶梯度死锁;
            # step0 偏差 ~O(init²) 可忽略, init_weight_gene 后 K=1 仍贴教师 top-ds。
            self.basis_P = nn.Parameter(torch.empty(ds, r))
            self.basis_U = nn.Parameter(torch.empty(ds, r))
            self.basis_V = nn.Parameter(torch.empty(r, ds))
            nn.init.normal_(self.basis_P, std=0.005 / (ds ** 0.5))
            nn.init.normal_(self.basis_U, std=0.02 / (r ** 0.5))
            nn.init.normal_(self.basis_V, std=0.02 / (ds ** 0.5))
        if self.use_transport:
            # 输入条件化正交旋转 Q: 共享斜对称 Ω 一阶正交 + 保范数 + 输入门控 tanh(z@q_p)。
            # q_p 极小随机初值: 避免 g_q=0 使 omega 一阶死锁; step0 Q≈I。
            self.omega = nn.Parameter(torch.empty(ds, ds))
            nn.init.normal_(self.omega, std=0.005 / (ds ** 0.5))
            self.q_p = nn.Parameter(torch.empty(ds))
            nn.init.normal_(self.q_p, std=0.005 / (ds ** 0.5))
            # 受控耗散 D_t: softplus(log_d)*sigmoid(z@d_p), log_d 起点 -12 (softplus≈6e-6)
            self.log_d = nn.Parameter(torch.tensor(-12.0))
            self.d_p = nn.Parameter(torch.zeros(ds))

    def _basis_apply(self, s, z):
        """B(z)@s: 输入条件化状态基坐标变换, step0 = I。"""
        u = torch.tanh(z @ self.basis_P)                       # [1,N,r]
        return s + ((s @ self.basis_U) * u) @ self.basis_V     # [1,N,ds]

    def _transport(self, s_b, z):
        """Q_t B_t S_t - D_t B_t S_t 的线性输运部分 (R_t 由真四部分给出)。

        数值纪律: 斜对称生成元按 Frobenius 归一化 (||Ω||_2<=1), 门控 tanh 有界,
        单步放大下界 n0*0.5, 耗散上限 0.5 -> 每步状态范数严格有界, 防真实网格 NaN。
        """
        omega = self.omega - self.omega.T                      # [ds,ds] 斜对称
        omega = omega / ((omega * omega).sum().clamp(min=1e-12).sqrt() + 1e-6)  # 谱半径<=1
        g_q = (0.5 * torch.tanh(z @ self.q_p)).unsqueeze(-1)     # [1,N,1], (-0.5,0.5)
        rot = s_b + g_q * (s_b @ omega)                         # ||rot||<=1.5||s_b||, JVP 全平滑
        d_gate = F.softplus(self.log_d).clamp(max=0.5) * torch.sigmoid(z @ self.d_p).unsqueeze(-1)
        return rot - d_gate * s_b                               # 受控耗散

    def _one_step(self, s, inp, grid=None, gate=1.0, z=None):
        """覆写父类: 四部分+ChebRational 完全不变, 外加状态坐标输运。"""
        zc = z if z is not None else inp
        p_f = self.functional(inp)
        if grid is not None:
            p_s = self.spatial(inp, grid=grid)
        else:
            p_s = self._spatial_pointwise(inp)
        if self.use_coupling:
            ps, pf, _ = self.coupling(p_s, p_f, step=0)
        else:
            ps, pf = p_s, p_f
        inc = self.update.scale * gate * (ps + pf)              # R_t (含 scale, 对齐 B0)
        s_b = self._basis_apply(s, zc) if self.use_basis else s      # B_t S_t
        s_base = self._transport(s_b, zc) if self.use_transport else s_b
        s = s_base + inc                                        # + R_t(S_t, x)
        if self.use_basis:
            s = self._basis_apply(s, zc)                        # B_{t+1}^T
        return s

    def forward(self, x, return_traj=False, grid=None):
        flat = (x.ndim == 2)
        if flat:
            z = self.Ein(x).unsqueeze(0)
        else:
            b, n, d = x.shape
            z = self.Ein(x.reshape(-1, d)).unsqueeze(0)
        s = torch.zeros_like(z)
        full_grid = (not flat) and (self.grid[0] * self.grid[1] * self.grid[2] == x.shape[1])
        g = grid if grid is not None else (self.grid if full_grid else None)
        outs, states = [], []
        for k in range(self.K):
            s = self._one_step(s, z if k == 0 else s, grid=g,
                               gate=self.step_gate[k], z=z)
            if return_traj:
                states.append(s.squeeze(0))
                outs.append(self.Eout(s).squeeze(0))
        y = self.Eout(s).squeeze(0)
        if not flat:
            y = y.reshape(b, n, D)
        return (y, outs, states) if return_traj else y
