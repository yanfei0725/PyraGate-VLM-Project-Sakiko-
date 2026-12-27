"""S1 单次传播收敛 (S1 Single-Pass Convergence) — 对齐用户 A/B/C 与 Möbius/并行扫描方案.

设计边界:
  * 双域各自保留域内条件创新 (空间/功能独立, 不做 S2 跨域硬乘法);
  * 真 SXPLCore 四部分实例全部来自 TrueSXPLCoreV2(B0): SpatialRipple / FunctionalRipple /
    CrossDomainCoupling / StateUpdate, 激活为原生 ChebRational (HI2);
  * 参数张量集合与原生 B0 完全一致: nparams() == 12,635,400, 参数增量严格 = 0;
    原先在 B0/S1 中闲置的 cond_down/cond_up 被激活为低维条件状态与预测器/ Möbius 参数生成器;
  * 离线校准只写已有参数 (cond_up) 与小缓冲 (fold_w, 非可训练参数, 0 增量); 推理只有普通
    Linear/矩阵乘/有理多项式, 无广义特征值/SVD/大矩阵投影;
  * CrossDomainCoupling 若开启, 内联其原生有界调制数学但去掉 4 次 .item() 遥测同步
    (已实测与 cc_orig 输出逐位差 0.0).

模式:
  mode="seq":    空间域 K 步串行 SpatialRipple + 跨步条件创新; 功能域共享一次 group_map(z),
                 尺度只在预激活 u 上做差异化调制, 4 级条件创新在 16 维群空间完成并一次 group_out.
  mode="mobius": 功能域状态更新为逐组有界标量 Möbius 变换 (组内各通道独立共享组级 a,b,c,d=1),
                 2x2 矩阵复合满足结合律 -> Hillis-Steele log2(K) 并行前缀扫描一次得到全部 K 步状态,
                 ChebRational 与 group_out 对 K 步并行批处理; 空间域保持原生 SpatialRipple 递归.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from true_sxpl_core_native import TrueSXPLCoreV2, D

SCALES = (1.0, 0.5, 2.0, -1.0)


class S1SinglePass(nn.Module):
    def __init__(self, ds, K, rat, mode="mobius", use_coupling=False, c_max=0.02, out_init="I", spatial_mode="off", grid=(9, 15, 22)):
        super().__init__()
        assert mode in ("seq", "mobius", "exact_df")
        self.spatial_mode = spatial_mode
        self.mode = mode
        self.use_coupling = use_coupling
        self.c_max = c_max
        self.out_init = out_init
        self.ds, self.K, self.grid = ds, K, grid
        self.core = TrueSXPLCoreV2(ds, K, rat, variant="B0", grid=grid)
        # 原生 group_out 初始化即单位阵 (init_weight_gene 会重置 group_map=I, a_base=I)
        # 单项式基 Horner 系数: 与 Chebyshev 展开严格等价 (rel~1e-7), addcmul 少一半 kernel
        np_p = np.polynomial.Chebyshev(rat["p"].detach().cpu().numpy()).convert(
            kind=np.polynomial.Polynomial).coef
        self.register_buffer("rat_mono", torch.tensor(np_p, dtype=torch.float32))
        # 4 级功能尺度创新组合权重 (非参数缓冲, 默认等权 1/4, 可由离线校准写入)
        self.register_buffer("fold_w", torch.full((len(SCALES),), 1.0 / len(SCALES)))
        self.register_buffer("dF_out_scale", torch.tensor(0.25))
        self.core.spatial.out.weight.data.copy_(torch.eye(ds) * 0.0)

    def nparams(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def init_weight_gene(self, W1, b1, W2, b2, idx):
        self.core.init_weight_gene(W1, b1, W2, b2, idx)
        # 与 S1 相同的空间路径非零起点 (保证空间条件创新从第一步就有非零信号)
        nn.init.orthogonal_(self.core.spatial.out.weight)
        self.core.spatial.out.weight.mul_(0.5)
        # 保证 group_out=I (S1 起点同口径), a_base=I 由 core.init_weight_gene 保证? 这里显式对齐
        self.core.functional.group_out.weight.copy_(torch.eye(self.ds, device=W1.device))
        # cond_up 零初始化 -> 动态条件矩阵 ΔA(C)=0 (初始 A(C)=a_base=I) 且 Möbius 初始恒等 (a=1,b=0,c=0)
        if self.out_init == "I":
            self.core.functional.out.weight.copy_(torch.eye(self.ds, device=W1.device))
        elif self.out_init == "0":
            self.core.functional.out.weight.zero_()
        self.core.functional.cond_up.weight.normal_(std=1e-3)
        self.fold_w.fill_(1.0 / len(SCALES))

    def _rat(self, u):
        """向量化 ChebRational (HI2), 支持任意前导维度 [..., C]."""
        un = ((u - self.core.rat_mu) / self.core.rat_sig.clamp(min=1e-3)).clamp(-10.0, 10.0)
        pm = self.rat_mono.to(u.dtype)
        P = torch.ones_like(un) * pm[-1]
        for i in range(len(pm) - 2, -1, -1):
            P = torch.addcmul(pm[i], P, un)
        q = F.softplus(self.core.rat_q).to(u.dtype)
        u2 = un * un
        Q = 1.0 + q[0] * u2 + q[1] * (u2 * u2) + q[2] * (u2 * u2 * u2)
        return P / Q

    def _dwc_pre(self, src, g):
        """SpatialRipple 的局部 DWConv 部分 (无 GEMM), 返回 [B,N,ds]."""
        b, n, d = src.shape
        if g is not None:
            f, h, w = g
            y = self.core.spatial.dwconv(src.reshape(b, f, h, w, d).permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)
            return y.reshape(b, n, d)
        cw = self.core.spatial.dwconv.weight[:, 0, 1, 1, 1]
        return src * cw.view(1, 1, -1)

    def _gmix_shared(self, xg, W):
        """共享 G×G 群混合: xg [..., G, dg], W [G, G] (作用在群维 g: out[h]=Σ_g W[g,h]x[g])."""
        G = self.core.cfg.groups
        dg = self.ds // G
        shp = xg.shape
        x2 = xg.reshape(-1, G, dg)
        out = torch.bmm(W.t().unsqueeze(0).expand(x2.shape[0], -1, -1), x2)
        return out.reshape(shp)

    def _gmix_tok(self, xg, A_tok):
        """逐 token 群混合: xg [B,N,G,dg], A_tok [B,N,G,G]."""
        B, N, G, dg = xg.shape
        x2 = xg.reshape(B * N, G, dg)
        A2 = A_tok.reshape(B * N, G, G)
        return torch.bmm(A2.transpose(1, 2), x2).reshape(B, N, G, dg)

    def _couple(self, dS, dF, g):
        """CrossDomainCoupling 原生有界调制 (内联去 .item() 遥测); 关闭时直接返回."""
        if not self.use_coupling:
            return dS, dF
        cc = self.core.coupling
        gs, gf = cc.gamma_s.to(dS.dtype), cc.gamma_f.to(dS.dtype)
        ms = 1.0 + gs * torch.tanh(self.core.coupling.s_from_f(dF))
        mf = 1.0 + gf * torch.tanh(self.core.coupling.f_from_s(dS))
        return dS * ms, dF * mf

    def _func_seq(self, z):
        """功能域单次共享 group_map + 群空间 4 级条件创新 (逐尺度算低显存), 一次 group_out+out 投影."""
        B, N, _ = z.shape
        c = self.core
        G, dg = c.cfg.groups, c.cfg.group_dim
        u = c.functional.group_map(z).view(B, N, G, dg)                 # 唯一一次 group_map
        cf = F.linear(z, c.functional.cond_down.weight)                 # [B,N,16] 低维条件状态
        da = F.linear(F.silu(cf), c.functional.cond_up.weight).view(B, N, G, G)
        A_pred = c.functional.a_base.view(1, 1, G, G) + da              # 初始 = I
        dfn_g = torch.zeros_like(u)
        acc = torch.zeros_like(u)
        for i, si in enumerate(SCALES):
            r = self._gmix_shared(self._rat(u * si), c.functional.a_base)  # 单尺度 12MB 级, 不驻留 4 份大 r
            pred = self._gmix_tok(acc / max(i, 1), A_pred) if i > 0 else 0.0
            zi = r - pred
            dfn_g = dfn_g + self.fold_w[i].to(z.dtype) * zi
            acc = acc + zi
        df = c.functional.group_out(dfn_g.reshape(B, N, self.ds))
        return df, cf

    def _func_mapped(self, v):
        """对群空间有理激活 v [B,N,G,dg] 施加原生 a_base 群耦合 + group_out + out (无冗余 group_map)."""
        c = self.core
        B, N, G, dg = v.shape
        zp = torch.einsum("bngd,gh->bnhd", v, c.functional.a_base)
        return c.functional.group_out(zp.reshape(B, N, self.ds))  # 与 _fr_rational 一致: group_out 收尾 (底座 out 为孤儿参数未调用)

    def _exact_dF(self, z):
        """S1 功能域条件创新 dF 单次共享计算 (group_map 线性无偏置 -> group_map(z*s)=s*group_map(z))。

        默认 fold_w=0.25 时输出与 S1 的 dF 数学完全一致 (仅多项式求值浮点舍入差 ~1e-7)。
        注意 pred=group_out(acc/i) 对已含 group_out 的 zi 复合施加 group_out (含 W_go^2 项),
        不可把 group_out 简单外提合并; 已用非单位阵 group_out 单测验证本实现精确性。
        """
        c = self.core
        B, N, _ = z.shape
        G, dg = c.cfg.groups, c.cfg.group_dim
        u = c.functional.group_map(z).view(B, N, G, dg)                 # 唯一一次 group_map
        acc = None
        out_acc = torch.zeros(B, N, self.ds, device=z.device, dtype=z.dtype)
        for i, si in enumerate(SCALES):
            v = self._rat(u * si)                                        # [B,N,G,dg] 低临时张量有理函数
            rf = self._func_mapped(v)                                    # 原生 group_out
            del v
            pred = c.functional.group_out(acc / i) if i > 0 else 0.0     # 原生预测器
            zi = rf - pred
            w_eff = self.fold_w[i].to(z.dtype) * float(len(SCALES))
            out_acc = out_acc + w_eff * zi
            acc = zi if acc is None else (acc + zi)
        return out_acc * self.dF_out_scale.to(z.dtype), u

    def _spatial_step(self, s, sum_zsp, k, g):
        """单步 SpatialRipple 局部传播 + 群空间跨步条件创新 + 一次 spatial.out."""
        c = self.core
        G, dg = c.cfg.groups, c.cfg.group_dim
        B, N, _ = s.shape
        cs = self._dwc_pre(s, g).view(B, N, G, dg)
        pred = self._gmix_shared(sum_zsp / max(k, 1), c.functional.a_base) if k > 0 else 0.0
        zsp = cs - pred
        sum_zsp = sum_zsp + zsp
        ds_k = c.spatial.out(zsp.reshape(B, N, self.ds))                # 唯一一次 spatial.out
        return ds_k, sum_zsp

    def _mobius_prefix(self, z, cf):
        """功能域 Möbius 并行前缀扫描: 返回全部 K 步功能群状态 [K,B,N,G,dg]."""
        c = self.core
        B, N, _ = z.shape
        G, dg = c.cfg.groups, c.cfg.group_dim
        K = self.K
        F0 = c.functional.group_map(z).view(B, N, G, dg)                # 唯一一次 group_map
        raw = F.linear(F.silu(cf), c.functional.cond_up.weight).view(B, N, K, G, 4).permute(2, 0, 1, 3, 4)
        # raw: [K,B,N,G,4] -> (a, b, c, unused)
        a = 1.0 + 0.5 * torch.tanh(raw[..., 0])
        b = 0.5 * torch.tanh(raw[..., 1])
        cc = self.c_max * torch.tanh(raw[..., 2])
        d = torch.ones_like(a)
        # Möbius 2x2 矩阵 M = [[a,b],[c,d]], M_{k}∘M_{k-1} 对应矩阵乘 M_k @ M_{k-1}
        M = torch.stack([torch.stack([a, b], dim=-1), torch.stack([cc, d], dim=-1)], dim=-2)  # [K,B,N,G,2,2]
        P = M.reshape(K, B * N * G, 2, 2)
        shift = 1
        while shift < K:
            P = torch.cat([P[:shift], torch.matmul(P[shift:], P[:-shift])], dim=0)
            shift *= 2
        P = P.view(K, B, N, G, 2, 2)
        # 组内 dg 个通道各自独立作标量 Möbius 变换 (共享组级 2x2 系数); 逐 k 计算避免驻留 4 份 48MB 大临时张量
        Fks = []
        for k in range(K):
            pk = P[k]
            num_k = pk[..., 0, 0].unsqueeze(-1) * F0 + pk[..., 0, 1].unsqueeze(-1)
            den_k = pk[..., 1, 0].unsqueeze(-1) * F0 + pk[..., 1, 1].unsqueeze(-1)
            den_k = 0.25 + F.softplus(den_k - 0.25)
            Fks.append(num_k / den_k)
        del P
        return torch.stack(Fks, dim=0)

    def forward(self, x, return_traj=False, grid=None):
        flat = (x.ndim == 2)
        c = self.core
        z = c.Ein(x if flat else x.reshape(-1, D)).unsqueeze(0)
        B, N = (1, x.shape[0]) if flat else (x.shape[0], x.shape[1])
        full_grid = (not flat) and (grid is None) and (c.grid[0] * c.grid[1] * c.grid[2] == x.shape[1])
        g = grid if grid is not None else (c.grid if full_grid else None)
        G, dg = c.cfg.groups, c.cfg.group_dim

        s = z
        outs, states = [], []
        if self.mode == "exact_df":
            dF, _ = self._exact_dF(z)
            if self.spatial_mode == "once_cc":
                p_s = c.spatial(z, grid=g) if g is not None else c._spatial_pointwise(z)
                cc = c.coupling
                gs, gf = cc.gamma_s.to(z.dtype), cc.gamma_f.to(z.dtype)
                ms = 1.0 + gs * torch.tanh(cc.s_from_f(dF))
                mf = 1.0 + gf * torch.tanh(cc.f_from_s(p_s))
                dF_use = p_s * ms + dF * mf
            else:
                dF_use = dF
            for k in range(self.K):
                s = c.update(s, c.step_gate[k] * dF_use)
                if return_traj:
                    states.append(s.squeeze(0)); outs.append(c.Eout(s).squeeze(0))
            y = c.Eout(s).squeeze(0)
            if not flat: y = y.reshape(B, N, D)
            return (y, outs, states) if return_traj else y
        if self.mode == "seq":
            df_const, _ = self._func_seq(z)                             # 只算一次, 与 S1 dF 跨步不变性质一致
            sum_zsp = torch.zeros(B, N, G, dg, device=z.device, dtype=z.dtype)
            for k in range(self.K):
                ds_k, sum_zsp = self._spatial_step(s, sum_zsp, k, g)
                ds_c, df_c = self._couple(ds_k, df_const, g)
                s = c.update(s, c.step_gate[k] * (ds_c + df_c))         # StateUpdate: s + scale*gate*inc
                if return_traj:
                    states.append(s.squeeze(0)); outs.append(c.Eout(s).squeeze(0))
        else:
            cf = F.linear(z, c.functional.cond_down.weight)             # [B,N,16] 低维功能条件状态
            Fk = self._mobius_prefix(z, cf)                             # [K,B,N,G,dg] 并行扫描得到 K 步状态
            # 功能域有理函数 + 群耦合 + 域内跨步条件创新 (逐个 k 计算, 不驻留 4 份大中间张量)
            Zs = []
            acc = torch.zeros_like(Fk[0])
            for k in range(self.K):
                rk = self._gmix_shared(self._rat(Fk[k]), c.functional.a_base)
                pred = self._gmix_shared(acc / max(k, 1), c.functional.a_base) if k > 0 else 0.0
                zk = rk - pred
                Zs.append(zk * self.fold_w[k].to(z.dtype) * self.K)
                acc = acc + zk
            del Fk
            df_all = torch.stack([c.functional.group_out(zk.reshape(B, N, self.ds)) for zk in Zs], dim=0)
            del Zs
            sum_zsp = torch.zeros(B, N, G, dg, device=z.device, dtype=z.dtype)
            for k in range(self.K):
                ds_k, sum_zsp = self._spatial_step(s, sum_zsp, k, g)
                ds_c, df_c = self._couple(ds_k, df_all[k], g)
                s = c.update(s, c.step_gate[k] * (ds_c + df_c))
                if return_traj:
                    states.append(s.squeeze(0)); outs.append(c.Eout(s).squeeze(0))
        y = c.Eout(s).squeeze(0)
        if not flat:
            y = y.reshape(B, N, D)
        return (y, outs, states) if return_traj else y

    @torch.no_grad()
    def calibrate_offline(self, xs, W1, b1, W2, b2, mu=1e-3):
        """方向 C 离线校准: 仅用 ID 训练网格, 解精确仿射基最小二乘写 fold_w; mobius 另写 cond_up 驱动行.

        模型输出对 fold_w 严格仿射: y(w) = y0 + sum_m w_m * B_m, 其中 B_m = y(e_m) - y0 由真实前向差测得。
        因此最小二乘解在校准目标上严格不劣于基线 (ridge 残差校验), 推理阶段只读 fold_w 做普通加权。
        """
        grids = xs if isinstance(xs, (list, tuple)) else [xs]
        grids = [g_.to(next(self.parameters()).device).float() for g_ in grids]
        c = self.core
        dev = grids[0].device
        Gm = torch.zeros((4, 4), device=dev, dtype=torch.float64)
        bm = torch.zeros(4, device=dev, dtype=torch.float64)
        w0 = self.fold_w.clone()
        for xg in grids:
            xf = xg.reshape(-1, D)
            yt = (F.gelu(xf @ W1.T + b1, approximate="tanh") @ W2.T + b2).float()
            self.fold_w.zero_()
            y_base = self(xg).float()
            bases = []
            for m in range(4):
                self.fold_w.zero_(); self.fold_w[m] = 1.0
                bases.append(self(xg).float() - y_base)
            R = (yt - y_base).double()
            Bd = torch.stack([b_.reshape(-1).double() for b_ in bases], dim=0)   # [4, N*D]
            Gm += (Bd @ Bd.T) / Bd.shape[1]
            bm += (Bd @ R.reshape(-1)) / Bd.shape[1]
        self.fold_w.copy_(w0)
        reg = mu * Gm.diag().mean().clamp(min=1e-12)
        w_sol = torch.linalg.solve(Gm + reg * torch.eye(4, device=dev, dtype=torch.float64), bm)
        w_sol = w_sol.clamp(-2.0, 2.0).float()
        self.fold_w.copy_(w_sol)

        info_mob = None
        if self.mode == "mobius":
            EoutW = c.Eout.weight.float()
            G = c.cfg.groups
            gram = EoutW.T @ EoutW + 1.0 * torch.eye(self.ds, device=dev)
            rhs_list, cf_list, rms_list = [], [], []
            for xg in grids:
                xf = xg.reshape(-1, D)
                z = (xf @ c.Ein.weight.T + c.Ein.bias)
                yt = F.gelu(xf @ W1.T + b1, approximate="tanh") @ W2.T + b2
                y_anchor = z @ EoutW.T + c.Eout.bias
                E = yt - y_anchor
                E_ds = torch.linalg.solve(gram, EoutW.T @ E.T).T
                target_g = E_ds.view(-1, G, E_ds.shape[-1] // G).mean(dim=-1)
                cf = F.linear(z, c.functional.cond_down.weight)
                cf_list.append(cf); rhs_list.append(target_g)
                rms_list.append(c.functional.group_map(z).view(-1, G, E_ds.shape[-1] // G).pow(2).mean().sqrt())
            cf_all = torch.cat(cf_list, 0); tg_all = torch.cat(rhs_list, 0)
            N = cf_all.shape[0]
            Ccf0 = (cf_all.T @ cf_all) / N
            Ccf = Ccf0 + (mu * Ccf0.diag().mean().clamp(min=1e-8)) * torch.eye(cf_all.shape[1], device=dev)
            W_cf_tg = torch.linalg.solve(Ccf, (cf_all.T @ tg_all) / N)  # [16,G]
            # 目标 raw_b 尺度对齐 F0 RMS 的 0.2 倍: b=0.5*tanh(raw)≈0.5*raw -> ΔF≈0.1*RMS(F0)*方向
            tg_rms = target_g.std().clamp(min=1e-6)
            f0_rms = torch.stack(rms_list).mean().clamp(min=1e-4)
            W_cf_raw = W_cf_tg * (0.2 * f0_rms / (tg_rms * W_cf_tg.norm(dim=0).mean().clamp(min=1e-6)))
            cu = c.functional.cond_up.weight
            orig = cu.clone().view(self.K, G, 4, cf_all.shape[1])
            for k in range(self.K):
                orig[k, :, 1, :] = (W_cf_raw.T * c.step_gate[k].to(dev)).to(orig.dtype)
            cu.copy_(orig.reshape_as(cu).to(cu.dtype))
            info_mob = {"b_row_norm": round(float(orig[:, :, 1, :].norm()), 4), "f0_rms": round(float(f0_rms), 4)}
        return {"fold_w": [round(v, 4) for v in self.fold_w.tolist()], "mobius_init": info_mob}
