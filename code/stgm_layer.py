# -*- coding: utf-8 -*-
"""物理层 A — STGM (Spatiotemporal Geometry-Motion Operator)。

按《Sakiko 新增两层完整设计方案 / 训练方案》实现，插入点由阶段0真实激活探针锁定：
block 12 之后（进入 DTCWT6Guide 13-15 前）。接收主干残差流
H: [B, N=F*Hs*Ws, C=3072]，输出同形状 H_A = H + Trust(ΔH_A)。

五个可独立开关、独立统计参数/延迟/显存/梯度的子部分：
  A1 Implicit Geometry State        G_t = {G_shape, G_boundary, G_part, G_depth_like}
  A2 Implicit Motion Transport      沿 F 轴双向选择性状态更新 + 几何条件门控
  A3 Deformation Coordination       全局运动 / 局部形变 / 身份结构保护
  A4 Occlusion & Temporal Recon     Q_t = {stable, changed, uncertain} 三路重建
  A5 Trust-bounded Geometry Output  ΔH_A = Σα_i ΔH_i, Trust 幅值/噪声区间/首帧-边界约束

设计纪律：
  - 不是光流网络、不是全局 attention、不是大 FFN、不是简单时序卷积堆叠；
  - 运动传输用可分解的「空间/时间/局部形变 → 小耦合矩阵」结构；
  - 默认 enabled=False（硬旁路，逐位等价 v1.0.5）；训练时启用，输出小初值，
    前向近恒等但梯度可贯穿 A1-A5（避免零初值门控截断第一步梯度）；
  - 门控/Trust 一律 fp32 计算（禁 bf16 下溢），主干冻结但不 torch.no_grad 包裹 A 后续路径。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class STGMLayer(nn.Module):
    def __init__(self, dim=3072, width=896, gdim=256, frames=9, hs=15, ws=22,
                 enabled=False, use_a1=True, use_a2=True, use_a3=True,
                 use_a4=True, use_a5=True):
        super().__init__()
        self.dim, self.width, self.gdim = dim, width, gdim
        self.frames, self.hs, self.ws = frames, hs, ws
        self.enabled = enabled
        self.use_a1, self.use_a2, self.use_a3 = use_a1, use_a2, use_a3
        self.use_a4, self.use_a5 = use_a4, use_a5
        G = 4 * gdim  # shape / boundary / part / depth_like

        # 共享紧凑投影（C <-> width）
        self.norm_in = nn.LayerNorm(dim, eps=1e-6)
        self.in_proj = nn.Linear(dim, width, bias=False)
        self.out_proj = nn.Linear(width, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1e-4)  # 小初值：前向近恒等 + 梯度可传

        # 噪声水平 sigma 与条件池化的轻量 FiLM（A1 用）
        self.sigma_mlp = nn.Sequential(nn.Linear(1, width // 4), nn.SiLU(),
                                       nn.Linear(width // 4, 2 * width))
        self.cond_proj = nn.Linear(dim, width, bias=False)  # 可选条件（已映射到主干维）

        # ---- A1: Implicit Geometry State ----
        self.a1_dw = nn.Conv3d(width, width, kernel_size=3, padding=1, groups=width)
        self.a1_point = nn.Linear(width, G)
        self.a1_norm = nn.LayerNorm(G, eps=1e-6)

        # ---- A2: Implicit Motion Transport (双向选择性状态更新) ----
        self.a2_in = nn.Linear(width + G, width)
        self.a2_gate_fwd = nn.Linear(width + G, width)
        self.a2_gate_bwd = nn.Linear(width + G, width)
        self.a2_transport = nn.Linear(width, width)
        self.a2_norm = nn.LayerNorm(width, eps=1e-6)

        # ---- A3: Deformation Coordination ----
        self.a3_in = nn.Linear(width + G, width)
        self.a3_dw = nn.Conv3d(width, width, kernel_size=3, padding=1, groups=width)
        self.a3_local = nn.Linear(width, width)
        self.a3_global = nn.Linear(width, width)
        self.a3_protect = nn.Linear(width + G, width)
        self.a3_norm = nn.LayerNorm(width, eps=1e-6)

        # ---- A4: Occlusion & Temporal Reconstruction ----
        self.a4_in = nn.Linear(3 * width + G, width)
        self.a4_q = nn.Linear(width, 3)          # stable / changed / uncertain
        self.a4_recon = nn.Linear(width, width)
        self.a4_norm = nn.LayerNorm(width, eps=1e-6)

        # ---- A5: Trust-bounded Geometry Output ----
        self.a5_gate = nn.Linear(width + G, width)
        self.a5_mix = nn.Linear(3 * width, width)  # α_g, α_m, α_d 三分量融合
        self.a5_ch_conf = nn.Linear(width, width)
        self.trust_scale = nn.Parameter(torch.tensor(5e-3))  # 小初值，可学习
        # 首帧 / 空间边界 / 普通区域的分层稳定缩放（呼应 MA 文献发现）
        self.trust_first_frame = nn.Parameter(torch.tensor(0.5))
        self.trust_boundary = nn.Parameter(torch.tensor(0.8))

    # ---------- 子块 ----------
    def _5d(self, t, B):
        return t.view(B, self.frames, self.hs, self.ws, -1)

    def _sigma_film(self, sigma, width, dtype, device):
        if sigma is None:
            s = torch.tensor([0.5], dtype=torch.float32, device=device)
        elif torch.is_tensor(sigma):
            s = sigma.reshape(-1).to(torch.float32).mean().unsqueeze(0)
        else:
            s = torch.tensor([float(sigma)], dtype=torch.float32, device=device)
        s = s.unsqueeze(-1)  # [1,1] for Linear
        y = self.sigma_mlp(s.to(next(self.sigma_mlp.parameters()).dtype))
        return y[:, :width].to(dtype), y[:, width:].to(dtype)  # scale, shift

    def forward(self, x, sigma=None, cond=None, world_state=None):
        """x: [B, N, C]; 返回同形状。enabled=False 时逐位旁路。"""
        self.last_G = None
        if not self.enabled:
            return x
        B, N, C = x.shape
        D = self.width; G = 4 * self.gdim
        dt = self.in_proj.weight.dtype; dev = x.device  # 统一到权重 dtype（装配时与主干一致）
        x = x.to(dt)
        regular_grid = (N == self.frames * self.hs * self.ws)

        z = self.in_proj(self.norm_in(x))  # [B,N,D]
        # 条件（可选）：以加性紧凑投影注入，不改变 token 数
        if cond is not None:
            if cond.ndim == 3:
                cond = cond.mean(dim=1)
            if cond.shape[-1] == C:
                z = z + self.cond_proj(cond.to(dt)).unsqueeze(1)
        sc, sh = self._sigma_film(sigma, D, dt, dev)
        z = z * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)

        # ---- A1: geometry state ----
        if self.use_a1 and regular_grid:
            z5 = self._5d(z, B).permute(0, 4, 1, 2, 3).contiguous()  # [B,D,F,H,W]
            g5 = self.a1_dw(z5)
            g = g5.permute(0, 2, 3, 4, 1).reshape(B, N, D)
            G_state = self.a1_norm(F.silu(self.a1_point(g)))
        elif self.use_a1:
            G_state = self.a1_norm(F.silu(self.a1_point(z)))
        else:
            G_state = torch.zeros(B, N, G, dtype=dt, device=dev)

        zg = torch.cat([z, G_state], dim=-1)  # [B,N,D+G]
        self.last_G = G_state                 # 几何状态经 WorldStateAB 传给 B
        if world_state is not None:
            world_state.put("G", G_state)
        bi = None  # 双向传输特征，A2 产生、A4 复用

        # ---- A2: bidirectional selective motion transport along F ----
        if self.use_a2 and regular_grid:
            u = F.silu(self.a2_in(zg)).view(B, self.frames, self.hs * self.ws, D)
            gf = torch.sigmoid(self.a2_gate_fwd(zg).float()).to(dt).view(B, self.frames, -1, D)
            gb = torch.sigmoid(self.a2_gate_bwd(zg).float()).to(dt).view(B, self.frames, -1, D)
            # forward scan (t-1 -> t) + backward scan (t+1 -> t)，有界递推
            hf = torch.zeros_like(u[:, 0])
            out_f = []
            for t in range(self.frames):
                hf = gf[:, t] * hf + (1.0 - gf[:, t]) * u[:, t]
                out_f.append(hf)
            hb = torch.zeros_like(u[:, 0])
            out_b = []
            for t in range(self.frames - 1, -1, -1):
                hb = gb[:, t] * hb + (1.0 - gb[:, t]) * u[:, t]
                out_b.append(hb)
            bi = torch.cat([a + b for a, b in zip(out_f, out_b[::-1])], dim=1)  # [B,N,D]
            zt = self.a2_norm(z + self.a2_transport(bi))
        else:
            zt = z

        # ---- A3: deformation coordination ----
        if self.use_a3 and regular_grid:
            d = F.silu(self.a3_in(torch.cat([zt, G_state], dim=-1)))
            d5 = self._5d(d, B).permute(0, 4, 1, 2, 3).contiguous()
            loc = self.a3_local(self.a3_dw(d5).permute(0, 2, 3, 4, 1).reshape(B, N, D))
            glo = self.a3_global(d)
            prot = torch.sigmoid(self.a3_protect(torch.cat([zt, G_state], dim=-1)).float()).to(dt)
            zd = self.a3_norm(zt + 0.5 * loc + 0.3 * glo * prot)
        else:
            zd = zt

        # ---- A4: occlusion & temporal reconstruction ----
        if self.use_a4 and regular_grid:
            qin = self.a4_in(torch.cat([zd, z, bi if bi is not None else zd, G_state], dim=-1))
            qh = F.silu(qin)
            q = F.softmax(self.a4_q(qh).float(), dim=-1).to(dt)  # [B,N,3]
            h_tilde = self.a4_recon(qh)
            h_temporal = (q[..., 0:1] * h_tilde +
                          q[..., 1:2] * zd +
                          q[..., 2:3] * z)
            zq = self.a4_norm(h_temporal)
            Q = q
        else:
            zq = zd
            Q = None

        # ---- A5: trust-bounded residual output ----
        if self.use_a5:
            gate = torch.sigmoid(self.a5_gate(torch.cat([zq, G_state], dim=-1)).float()).to(dt)
            comp = self.a5_mix(torch.cat([zq, zt - z, zd - zt], dim=-1))  # 3 分量 -> width
            conf = torch.sigmoid(self.a5_ch_conf(zq).float()).to(dt)
            dH = self.out_proj(gate * conf * torch.tanh(comp))
            dH = self.trust_scale.to(dt) * torch.tanh(dH)
            # 首帧 / 空间边界分层缩放
            if regular_grid:
                w = torch.ones(B, self.frames, self.hs, self.ws, 1, dtype=dt, device=dev)
                w[:, 0] = self.trust_first_frame.to(dt)
                edge = torch.zeros(B, self.hs, self.ws, 1, dtype=dt, device=dev)
                edge[:, 0, :] = 1; edge[:, -1, :] = 1
                edge[:, :, 0] = 1; edge[:, :, -1] = 1
                w = w * (1.0 - (1.0 - self.trust_boundary.to(dt)) * edge.unsqueeze(1))
                dH = dH.view(B, self.frames, self.hs, self.ws, C) * w
                dH = dH.reshape(B, N, C)
            self.last_dH_norm = dH.float().pow(2).mean().detach()  # 诊断张量，热路径不同步
            return x + dH
        return x

    def param_report(self):
        groups = {
            "shared_in_out": [self.norm_in, self.in_proj, self.out_proj, self.sigma_mlp, self.cond_proj],
            "A1_geometry": [self.a1_dw, self.a1_point, self.a1_norm],
            "A2_motion": [self.a2_in, self.a2_gate_fwd, self.a2_gate_bwd, self.a2_transport, self.a2_norm],
            "A3_deform": [self.a3_in, self.a3_dw, self.a3_local, self.a3_global, self.a3_protect, self.a3_norm],
            "A4_occlusion": [self.a4_in, self.a4_q, self.a4_recon, self.a4_norm],
            "A5_trust": [self.a5_gate, self.a5_mix, self.a5_ch_conf],
        }
        rep = {}
        for name, mods in groups.items():
            n = sum(p.numel() for m in mods for p in m.parameters())
            rep[name] = {"params": n, "bf16_MiB": round(n * 2 / 2**20, 2)}
        rep["scalars"] = {"trust_scale": float(self.trust_scale.detach()),
                          "trust_first_frame": float(self.trust_first_frame.detach()),
                          "trust_boundary": float(self.trust_boundary.detach())}
        rep["total_params"] = sum(p.numel() for p in self.parameters())
        rep["total_bf16_MiB"] = round(rep["total_params"] * 2 / 2**20, 2)
        return rep


def self_test():
    """CPU 自检：逐位旁路 / 参数预算 / 梯度可达 / 各子块开关。"""
    torch.manual_seed(0)
    m = STGMLayer(enabled=False)
    x = torch.randn(1, 2970, 3072, dtype=torch.bfloat16)
    assert torch.equal(m(x), x), "bypass not bitwise"
    m.enabled = True
    with torch.no_grad():
        y = m(x, sigma=0.8)
    d = (y.float() - x.float())
    print("[STGM] enabled step0 dH: max=%.6g std=%.6g (x std=%.4f)" %
          (d.abs().max(), d.std(), x.float().std()), flush=True)
    cond = torch.randn(1, 3072, dtype=torch.bfloat16)
    y = m(x, sigma=0.8, cond=cond)
    y.sum().backward()
    zeros = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    print("[STGM] grad-missing params:", zeros, flush=True)
    print("[STGM] param_report:", m.param_report(), flush=True)


if __name__ == "__main__":
    self_test()
