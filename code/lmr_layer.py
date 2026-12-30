# -*- coding: utf-8 -*-
"""物理层 B — LMR (Light-Material-Radiance Operator)。

按《Sakiko 新增两层完整设计方案 / 训练方案》实现，插入点由阶段0真实激活探针锁定：
block 16 之后（DTCWT6Guide 13-15 结束、后半 Attention 前）。
接收主干残差流 H: [B, N=F*Hs*Ws, C=3072] 与 A(STGM) 输出的几何状态 G_t（经 WorldStateAB），
输出同形状 H_B = H + Trust(F_H(G, M', L', R'))。

可独立开关/统计的子部分：
  B1 Material State             M = {A_like, R_rough, F_metal, R_refl}
  B2 MPLI (4 平面光照)          P1..P4 + 平面交互 Σa_kj(G,M)P_j
  B3 Direct Light + GGX         Lambertian + GGX 微表面先验（受置信度控制的物理残差，不覆盖主干）
  B4 Neural Indirect Illum      E = {E_low, E_mid, E_high} 低维分频辐照
  B5 Reflection + RadianceCache 局部+环境反射，有界时序辐照状态 L_t = L_{t-1} + η_t ΔL_t
  B6 Neural Detail Reconstruct  多频 latent 细节重建（皮肤/毛发/纹理/高光）
  B7 ACO (复用 B 投影)          全局风格/光照/色调/材质/反射/结构保护控制系数

核心：BLMI 双向耦合 M'=F_M(M,G,L) → L'=F_L(L,G,M') → R'=F_R(R,G,M',L')，
B 读取 A 的 G_t 并接受 A 的运动一致性约束，不退化成亮度调节器/独立渲染器。

设计纪律同 STGM：默认 enabled=False 逐位旁路；小初值输出 + 梯度贯穿；门控 fp32。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LMRLayer(nn.Module):
    def __init__(self, dim=3072, width=864, gdim=256, frames=9, hs=15, ws=22,
                 enabled=False, use_b1=True, use_b2=True, use_b3=True,
                 use_b4=True, use_b5=True, use_b6=True, use_b7=True):
        super().__init__()
        self.dim, self.width, self.gdim = dim, width, gdim
        self.frames, self.hs, self.ws = frames, hs, ws
        self.enabled = enabled
        for k, v in dict(use_b1=use_b1, use_b2=use_b2, use_b3=use_b3,
                         use_b4=use_b4, use_b5=use_b5, use_b6=use_b6, use_b7=use_b7).items():
            setattr(self, k, v)
        D, G = width, 4 * gdim

        # 共享紧凑投影
        self.norm_in = nn.LayerNorm(dim, eps=1e-6)
        self.in_proj = nn.Linear(dim, D, bias=False)
        self.out_proj = nn.Linear(D, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1e-4)
        self.sigma_mlp = nn.Sequential(nn.Linear(1, D // 4), nn.SiLU(), nn.Linear(D // 4, 2 * D))
        self.cond_proj = nn.Linear(dim, D, bias=False)
        # 读取 A 的几何状态 G_t [4*gdim] -> D
        self.geom_read = nn.Linear(G, D, bias=False)

        # ---- B1: Material State ----
        self.b1_mat = nn.Linear(D + D, G)       # (H, G_t) -> {A_like,R_rough,F_metal,R_refl}
        self.b1_norm = nn.LayerNorm(G, eps=1e-6)

        # ---- B2: MPLI 4 平面光照 ----
        self.b2_plane = nn.Linear(D + G, 4 * gdim)
        self.b2_mix = nn.Linear(4 * gdim, 4 * 4)  # 平面交互 a_kj(G,M)
        self.b2_norm = nn.LayerNorm(4 * gdim, eps=1e-6)

        # ---- B3: Direct Light + GGX PBR 先验（低成本，不出 4 平面） ----
        # 从 G_t/M/L 预测近似法线 N、光向 L_dir、视线 V、粗糙度、金属度（均为隐式状态）
        self.b3_state = nn.Linear(2 * D + G, 4 * 32)
        self.b3_phys_scale = nn.Parameter(torch.tensor(0.05))  # 物理残差受置信度缩放，绝不覆盖主干

        # ---- B4: Neural Indirect Illumination（低维分频 E_low/mid/high） ----
        self.b4_dw = nn.Conv3d(D, D, kernel_size=3, padding=1, groups=D)
        self.b4_freq = nn.Linear(D + G, 3 * gdim)
        self.b4_norm = nn.LayerNorm(3 * gdim, eps=1e-6)

        # ---- B5: Neural Reflection + Bounded Radiance Cache ----
        self.b5_refl = nn.Linear(D + G + 4 * gdim, 2 * gdim)   # R_local + R_env
        self.b5_cache_gate = nn.Linear(2 * D, D)
        self.b5_norm = nn.LayerNorm(D, eps=1e-6)

        # ---- B6: Neural Detail Reconstruction（多频 latent 细节） ----
        self.b6_dw = nn.Conv3d(D, D, kernel_size=3, padding=1, groups=D)
        self.b6_proj = nn.Linear(D + 4 * gdim, D)
        self.b6_norm = nn.LayerNorm(D, eps=1e-6)

        # ---- B7: ACO（复用 B 投影，仅 6 维控制系数 + 小融合，不加大网络） ----
        # ACO 6 维控制系数用小非零初值（避免零初值门控截断第一步梯度）
        self.aco_ctrl = nn.Parameter(torch.full((6,), 1e-2))
        self.aco_gate = nn.Linear(2 * D, D)
        self.aco_mix = nn.Linear(D + 2 * self.gdim + G, D)
        self.r_to_d = nn.Linear(2 * self.gdim, D, bias=False)
        self.l_to_d = nn.Linear(G, D, bias=False)
        self.e_to_d = nn.Linear(3 * self.gdim, D, bias=False)

        # ---- 输出 Trust ----
        self.out_gate = nn.Linear(D + G, D)
        self.out_mix = nn.Linear(3 * D, D)
        self.out_ch_conf = nn.Linear(D, D)
        self.trust_scale = nn.Parameter(torch.tensor(5e-3))
        self.trust_first_frame = nn.Parameter(torch.tensor(0.5))
        self.trust_boundary = nn.Parameter(torch.tensor(0.8))

    def _5d(self, t, B):
        return t.view(B, self.frames, self.hs, self.ws, -1)

    def _sigma_film(self, sigma, width, dtype, device):
        if sigma is None:
            s = torch.tensor([0.5], dtype=torch.float32, device=device)
        elif torch.is_tensor(sigma):
            s = sigma.reshape(-1).to(torch.float32).mean().unsqueeze(0)
        else:
            s = torch.tensor([float(sigma)], dtype=torch.float32, device=device)
        y = self.sigma_mlp(s.unsqueeze(-1).to(next(self.sigma_mlp.parameters()).dtype))
        return y[:, :width].to(dtype), y[:, width:].to(dtype)

    def forward(self, x, sigma=None, cond=None, geom_state=None, world_state=None):
        """x: [B,N,C]; geom_state: A 输出几何状态 [B,N,4*gdim] 或通过 world_state['G']。"""
        if not self.enabled:
            return x
        B, N, C = x.shape
        D, G = self.width, 4 * self.gdim
        dt = self.in_proj.weight.dtype; dev = x.device
        x = x.to(dt)
        regular_grid = (N == self.frames * self.hs * self.ws)

        if geom_state is None and world_state is not None:
            geom_state = world_state.get("G")
        if geom_state is not None:
            geom_state = geom_state.to(dt)
            if geom_state.shape[1] != N or geom_state.shape[-1] != G:
                geom_state = None

        z = self.in_proj(self.norm_in(x))
        if cond is not None:
            if cond.ndim == 3:
                cond = cond.mean(dim=1)
            if cond.shape[-1] == C:
                z = z + self.cond_proj(cond.to(dt)).unsqueeze(1)
        sc, sh = self._sigma_film(sigma, D, dt, dev)
        z = z * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)
        gD = self.geom_read(geom_state) if geom_state is not None else torch.zeros_like(z)
        zg = torch.cat([z, gD], dim=-1)  # [B,N,2D]

        # ---- B1: Material State（BLMI 第一步，初值） ----
        if self.use_b1:
            M0 = self.b1_norm(F.silu(self.b1_mat(zg)))
        else:
            M0 = torch.zeros(B, N, G, dtype=dt, device=dev)

        # ---- B2: MPLI 4 平面光照 ----
        if self.use_b2:
            P = self.b2_norm(F.silu(self.b2_plane(torch.cat([z, M0], dim=-1))))
            # 平面交互：P_hat_k = Σ_j a_kj(G,M) P_j
            a = self.b2_mix(P).view(B, N, 4, 4)
            Pl = P.view(B, N, 4, self.gdim)
            P_hat = torch.einsum("bnkj,bnjg->bnkg", a, Pl).reshape(B, N, G)
            L = P_hat
        else:
            L = torch.zeros(B, N, G, dtype=dt, device=dev)

        # ---- BLMI 双向耦合：M' = F_M(M,G,L) ----
        if self.use_b1:
            M = self.b1_norm(M0 + 0.5 * F.silu(self.b1_mat(zg) + self.b2_plane(torch.cat([z, L], dim=-1))))
        else:
            M = M0

        # ---- B3: Direct Light + GGX（可微物理先验，受置信度控制） ----
        if self.use_b3:
            st = self.b3_state(torch.cat([zg, M], dim=-1)).float().view(B, N, 4, 32)
            n_vec, l_vec, v_vec, mp = st.unbind(dim=2)  # [B,N,32]
            n = F.normalize(n_vec, dim=-1); l = F.normalize(l_vec, dim=-1)
            v = F.normalize(v_vec, dim=-1); h = F.normalize(n + v, dim=-1)
            rough = torch.sigmoid(mp[:, :, :16].mean(-1, keepdim=True)).clamp(0.08, 1.0)  # [B,N,1]
            metal = torch.sigmoid(mp[:, :, 16:].mean(-1, keepdim=True))
            ndotl = F.relu((n * l).sum(-1, keepdim=True))
            ndoth = F.relu((n * h).sum(-1, keepdim=True)).clamp_min(1e-4)
            # GGX D 项（alpha = rough^2）
            alpha2 = (rough * rough).pow(2)
            denom = (ndoth.pow(2) * (alpha2 - 1.0) + 1.0).clamp_min(1e-4)
            D_ggx = alpha2 / (3.14159265 * denom.pow(2)).clamp_min(1e-4)
            lambert = ndotl
            spec = D_ggx * ndotl / ((n * v).sum(-1, keepdim=True).abs() + ndotl + 1e-3)
            phys = self.b3_phys_scale * (lambert + spec) * (1.0 - 0.5 * metal)
            phys = torch.tanh(phys).to(dt)
        else:
            phys = None

        # ---- B4: Neural Indirect Illumination（低维分频） ----
        if self.use_b4 and regular_grid:
            z5 = self._5d(z, B).permute(0, 4, 1, 2, 3).contiguous()
            e5 = self.b4_dw(z5).permute(0, 2, 3, 4, 1).reshape(B, N, D)
            E = self.b4_norm(F.silu(self.b4_freq(torch.cat([e5, M], dim=-1))))
        elif self.use_b4:
            E = self.b4_norm(F.silu(self.b4_freq(torch.cat([z, M], dim=-1))))
        else:
            E = torch.zeros(B, N, 3 * self.gdim, dtype=dt, device=dev)

        # ---- B5: Reflection + Bounded Radiance Cache ----
        refl_in = torch.cat([z, M, L], dim=-1)
        R = self.b5_refl(refl_in) if self.use_b5 else torch.zeros(B, N, 2 * self.gdim, dtype=dt, device=dev)
        if self.use_b5 and regular_grid:
            # 有界时序辐照状态：L_t = L_{t-1} + η_t ΔL_t，沿 F 轴递推，不无限累积
            eta = torch.sigmoid(self.b5_cache_gate(zg).float()).to(dt).view(B, self.frames, -1, D)
            u = F.silu(z).view(B, self.frames, -1, D)
            cache = torch.zeros_like(u[:, 0])
            cs = []
            for t in range(self.frames):
                cache = 0.85 * cache + eta[:, t] * (u[:, t] - cache)  # 有界（凸组合）
                cs.append(cache)
            C_t = self.b5_norm(torch.cat(cs, dim=1))
        else:
            C_t = z

        # ---- B6: Neural Detail Reconstruction ----
        if self.use_b6 and regular_grid:
            z5 = self._5d(z, B).permute(0, 4, 1, 2, 3).contiguous()
            d5 = self.b6_dw(z5).permute(0, 2, 3, 4, 1).reshape(B, N, D)
            detail = self.b6_norm(F.silu(self.b6_proj(torch.cat([d5, M], dim=-1))))
        elif self.use_b6:
            detail = self.b6_norm(F.silu(self.b6_proj(torch.cat([z, M], dim=-1))))
        else:
            detail = torch.zeros_like(z)

        # 反射/光照/间接辐照状态投影到紧凑主干宽 D，恒入基础通路（保证各子模块梯度可达）
        R_d = self.r_to_d(R)
        L_d = self.l_to_d(L)
        E_d = self.e_to_d(E)

        # ---- B7: ACO（复用 B 投影 + 6 维控制系数，不加大网络） ----
        base = C_t + detail + R_d + L_d + E_d
        if self.use_b7:
            # 6 维控制系数调制各分量贡献（结构保护 c[5] 抑制残差幅度），小非零初值
            w_m, w_l, w_r, w_d, w_c, w_p = [self.aco_ctrl[i].to(dt) for i in range(6)]
            appearance = (base
                          + w_m * self.aco_mix(torch.cat([detail, R, L], dim=-1))
                          + w_l * L_d + w_r * R_d + w_d * detail + w_c * C_t)
            aco_gate = torch.sigmoid((self.aco_gate(zg) + (w_m + w_l + w_r + w_d + w_c)).float()).to(dt)
            feat = aco_gate * appearance * (1.0 - 0.5 * w_p)
        else:
            feat = base

        if phys is not None:
            feat = feat + phys.expand(-1, -1, D) * (1.0 + self.aco_ctrl[1].to(dt))

        # ---- Trust 受限外观残差 ----
        gate = torch.sigmoid(self.out_gate(torch.cat([feat, M], dim=-1)).float()).to(dt)
        conf = torch.sigmoid(self.out_ch_conf(feat).float()).to(dt)
        mix = self.out_mix(torch.cat([feat, detail, C_t - z], dim=-1))
        dH = self.out_proj(gate * conf * torch.tanh(mix))
        dH = self.trust_scale.to(dt) * torch.tanh(dH)
        if regular_grid:
            w = torch.ones(B, self.frames, self.hs, self.ws, 1, dtype=dt, device=dev)
            w[:, 0] = self.trust_first_frame.to(dt)
            edge = torch.zeros(B, self.hs, self.ws, 1, dtype=dt, device=dev)
            edge[:, 0, :] = 1; edge[:, -1, :] = 1
            edge[:, :, 0] = 1; edge[:, :, -1] = 1
            w = w * (1.0 - (1.0 - self.trust_boundary.to(dt)) * edge.unsqueeze(1))
            dH = (dH.view(B, self.frames, self.hs, self.ws, C) * w).reshape(B, N, C)

        # 写入共享世界状态（跨层传递，零参数）
        if world_state is not None:
            world_state.put("G", geom_state)
            world_state.put("M", M)
            world_state.put("L", L)
            world_state.put("R", R)
        return x + dH

    def param_report(self):
        groups = {
            "shared_in_out": [self.norm_in, self.in_proj, self.out_proj, self.sigma_mlp,
                              self.cond_proj, self.geom_read],
            "B1_material": [self.b1_mat, self.b1_norm],
            "B2_MPLI": [self.b2_plane, self.b2_mix, self.b2_norm],
            "B3_GGX": [self.b3_state],
            "B4_indirect": [self.b4_dw, self.b4_freq, self.b4_norm],
            "B5_reflection": [self.b5_refl, self.b5_cache_gate, self.b5_norm],
            "B6_detail": [self.b6_dw, self.b6_proj, self.b6_norm],
            "B7_ACO_out": [self.aco_gate, self.aco_mix, self.r_to_d, self.l_to_d, self.e_to_d,
                           self.out_gate, self.out_mix, self.out_ch_conf],
        }
        rep = {}
        for name, mods in groups.items():
            n = sum(p.numel() for m in mods for p in m.parameters())
            rep[name] = {"params": n, "bf16_MiB": round(n * 2 / 2**20, 2)}
        rep["scalars"] = {"trust_scale": float(self.trust_scale.detach()),
                          "b3_phys_scale": float(self.b3_phys_scale.detach())}
        rep["total_params"] = sum(p.numel() for p in self.parameters())
        rep["total_bf16_MiB"] = round(rep["total_params"] * 2 / 2**20, 2)
        return rep


def self_test():
    torch.manual_seed(0)
    m = LMRLayer(enabled=False)
    x = torch.randn(1, 2970, 3072, dtype=torch.bfloat16)
    assert torch.equal(m(x), x), "bypass not bitwise"
    m.enabled = True
    with torch.no_grad():
        y = m(x, sigma=0.8, geom_state=torch.randn(1, 2970, 1024, dtype=torch.bfloat16))
    d = y.float() - x.float()
    print("[LMR] enabled step0 dH: max=%.6g std=%.6g (x std=%.4f)" %
          (d.abs().max(), d.std(), x.float().std()), flush=True)
    cond = torch.randn(1, 3072, dtype=torch.bfloat16)
    G = torch.randn(1, 2970, 1024, dtype=torch.bfloat16)
    y = m(x, sigma=0.8, cond=cond, geom_state=G)
    y.sum().backward()
    zeros = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    print("[LMR] grad-missing params:", zeros, flush=True)
    print("[LMR] param_report:", m.param_report(), flush=True)


if __name__ == "__main__":
    self_test()
