# -*- coding: utf-8 -*-
"""物理层 A 的 A6 几何先验算子 + 结构保型轻量辅助。

灵感来自（只提炼轻量可落地机制，不照搬重 3D/4D 管线）：
  - PhysReflect (arXiv:2609.23442): 极线/边界投影几何对齐 + DINOv2 感知一致性
      → 提炼「局部抗剪切 / 刚性」约束；
  - UniGeo (arXiv:2604.17565): 严格跨视角几何一致 → 局部各向同性；
  - Wavelet Phase Diffusion (arXiv:2607.21628): 相位/结构保持 → 轮廓保型。

A6 前向算子（Structure-Tensor De-Shear / Contour Preservation）：
  在 A(STGM) 输出之后、主干残差流上做一次结构张量引导的各向异性扩散：
    1. 从隐藏态的确定性通道子集估计局部 2×2 结构张量 J（fp32，3×3 空间平滑）；
    2. 由 J 构造沿轮廓切向导通的 Weickert 扩散张量 D + 边缘停止函数 g(|∇u|)；
    3. 对全通道做一次有界各向异性扩散：去剪切/各向同性化，同时保住强轮廓；
    4. dH6 = g * clamp(strength) * div(D∇u)，strength 初值 0 ⇒ 即使启用也 step-0
       逐位等价，梯度可达 strength，训练中再学出几何校正强度。

结构保型辅助 loss（rigidity / contour / symmetry，均 fp32、零同步）：
  须先单独 probe 梯度再定权，严禁 1.0 直接加权（历史毁训练量级）。

默认关闭（由 PYRAGATE_A6=1 开启），不挂主干 named_modules，不改 STGMLayer.state_dict，
活跃参数账 4,217,517,936 不变。
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as NF


class A6GeomPrior(nn.Module):
    """结构张量去剪切 + 轮廓保型算子；零/极少参数，默认逐位旁路。"""

    def __init__(self, dim=3072, frames=9, hs=15, ws=22,
                 n_probe_ch=32, iso_floor=0.15, edge_k=0.6,
                 strength_init=0.0, enabled=False):
        super().__init__()
        self.dim, self.frames, self.hs, self.ws = dim, frames, hs, ws
        self.n_probe_ch = n_probe_ch
        self.enabled = enabled
        # 确定性通道子集（零参数、无随机种子耦合）
        step = max(1, dim // n_probe_ch)
        idx = torch.arange(0, dim, step)[:n_probe_ch]
        self.register_buffer("probe_idx", idx, persistent=False)
        # 极少可学标量：几何校正强度（0 初值 ⇒ step0 逐位等价）、各向同性底、边缘停止尺度
        self.strength = nn.Parameter(torch.tensor(float(strength_init)))
        self.iso_floor = nn.Parameter(torch.tensor(float(iso_floor)))
        self.edge_k = nn.Parameter(torch.tensor(float(edge_k)))
        self.last_dH6_norm = None

    def _sync_frames(self, x):
        spatial = self.hs * self.ws
        n = x.shape[1]
        if n > 0 and n % spatial == 0:
            self.frames = n // spatial

    @staticmethod
    def _grads(u):
        """u: [..., H, W] -> 中心差分 gx, gy（手工 replicate pad，支持任意维）。"""
        gx = torch.empty_like(u)
        gy = torch.empty_like(u)
        gx[..., :, 1:-1] = (u[..., :, 2:] - u[..., :, :-2]) * 0.5
        gx[..., :, 0] = u[..., :, 1] - u[..., :, 0]
        gx[..., :, -1] = u[..., :, -1] - u[..., :, -2]
        gy[..., 1:-1, :] = (u[..., 2:, :] - u[..., :-2, :]) * 0.5
        gy[..., 0, :] = u[..., 1, :] - u[..., 0, :]
        gy[..., -1, :] = u[..., -1, :] - u[..., -2, :]
        return gx, gy

    def forward(self, x, trust=None):
        """x: [B, N, C]，返回同形状。未启用 / 非规则网格时逐位旁路。"""
        if not self.enabled:
            return x
        B, N, C = x.shape
        self._sync_frames(x)
        if N != self.frames * self.hs * self.ws:
            return x
        F, H, W = self.frames, self.hs, self.ws
        dt = x.dtype
        u = x.view(B, F, H, W, C).permute(0, 4, 1, 2, 3)  # [B,C,F,H,W]

        # ---- 1. 结构张量 J（fp32，确定性通道子集 + 3×3 空间平滑）----
        d = self.probe_idx.numel()
        up = u.index_select(1, self.probe_idx).float()     # [B,d,F,H,W]
        uf = up.reshape(B * d * F, 1, H, W)
        us = NF.avg_pool2d(NF.pad(uf, (1, 1, 1, 1), mode="replicate"), 3, 1)
        us = us.reshape(B, d, F, H, W)
        gx, gy = self._grads(us)
        Jxx = (gx * gx).mean(dim=1)
        Jyy = (gy * gy).mean(dim=1)
        Jxy = (gx * gy).mean(dim=1)

        def sm3(t):
            z = t.reshape(B * F, 1, H, W)
            return NF.avg_pool2d(NF.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1).reshape(B, F, H, W)

        Jxx, Jyy, Jxy = sm3(Jxx), sm3(Jyy), sm3(Jxy)
        tr = Jxx + Jyy
        denom = tr + 1e-6
        # Weickert 扩散张量：沿轮廓切向导通，垂直轮廓方向抑制
        iso = torch.sigmoid(self.iso_floor.float()).clamp(0.05, 0.9)
        Dxx = (Jyy + iso * tr) / denom
        Dyy = (Jxx + iso * tr) / denom
        Dxy = (-Jxy) / denom
        # 边缘停止：强梯度处抑制扩散 → 轮廓保型
        k = self.edge_k.float().clamp(0.05, 4.0)
        gmag = torch.sqrt(tr + 1e-8)
        es = torch.exp(-(gmag / k).pow(2))                 # [B,F,H,W] ∈ (0,1]
        # strength 初值 0 ⇒ w 精确为 0 ⇒ step0 逐位等价，∂/∂strength ≠ 0
        w = es * self.strength.float().clamp(-0.5, 0.5)

        # ---- 2. 全通道各向异性扩散（共享 [B,F,H,W] 结构张量场）----
        ux = u.float()
        gx_all, gy_all = self._grads(ux)                    # [B,C,F,H,W]
        Dxx5 = Dxx.unsqueeze(1); Dyy5 = Dyy.unsqueeze(1); Dxy5 = Dxy.unsqueeze(1)
        fx = Dxx5 * gx_all + Dxy5 * gy_all
        fy = Dxy5 * gx_all + Dyy5 * gy_all
        div = torch.empty_like(fx)
        div[..., :, 1:-1] = (fx[..., :, 2:] - fx[..., :, :-2]) * 0.5
        div[..., :, 0] = fx[..., :, 1] - fx[..., :, 0]
        div[..., :, -1] = fx[..., :, -1] - fx[..., :, -2]
        dvy = torch.empty_like(fy)
        dvy[..., 1:-1, :] = (fy[..., 2:, :] - fy[..., :-2, :]) * 0.5
        dvy[..., 0, :] = fy[..., 1, :] - fy[..., 0, :]
        dvy[..., -1, :] = fy[..., -1, :] - fy[..., -2, :]
        div = div + dvy
        dH6 = (w.unsqueeze(1) * div).to(dt)                 # [B,C,F,H,W]
        if trust is not None:
            dH6 = dH6 * trust.to(dt)
        out = u + dH6
        self.last_dH6_norm = dH6.float().pow(2).mean().detach()
        return out.permute(0, 2, 3, 4, 1).reshape(B, N, C)

    def param_report(self):
        n = sum(p.numel() for p in self.parameters())
        return {"params": n, "bf16_MiB": round(n * 2 / 2**20, 4),
                "strength": float(self.strength.detach()),
                "iso_floor": float(torch.sigmoid(self.iso_floor.detach())),
                "edge_k": float(self.edge_k.detach())}


def geom_aux_losses(field, frames=9, hs=15, ws=22, rigidity_k=0.6, contour_k=0.6):
    """结构保型三项辅助 loss（fp32，零同步）。

    field: 预测 x0 或速度场，允许 [B,C,F,H,W] / [B,C,N] / [B,N,C]。
    返回 dict[str, Tensor]，每项均可反传；须先 probe 梯度再定权。
      - rigidity: 局部结构张量剪切能 Jxy²/tr，去剪切/各向同性；
      - contour : 强轮廓处 (u - 3×3均值)²，抑制轮廓抹平；
      - symmetry: 梯度能量图左右对称差（仅对称物体适用，默认权重应极低）。
    """
    B = field.shape[0]
    if field.ndim == 5:
        u = field.float()
        C, F, H, W = u.shape[1], u.shape[2], u.shape[3], u.shape[4]
    else:
        N = field.shape[1] if field.ndim == 3 else field.shape[2]
        if N != frames * hs * ws:
            z = field.float().pow(2).mean() * 0.0
            return {"rigidity": z, "contour": z, "symmetry": z}
        C = field.shape[2] if field.ndim == 3 else field.shape[1]
        u = (field.view(B, N, C).permute(0, 2, 1) if field.ndim == 3 else field)
        u = u.reshape(B, C, frames, hs, ws).float()
        F, H, W = frames, hs, ws

    # 通道平均的低维几何场 → 局部结构张量
    ub = u.mean(dim=1, keepdim=True)                        # [B,1,F,H,W]
    gx, gy = A6GeomPrior._grads(ub)                         # [B,1,F,H,W]
    Jxx = (gx * gx).mean(dim=1)
    Jyy = (gy * gy).mean(dim=1)
    Jxy = (gx * gy).mean(dim=1)
    tr = Jxx + Jyy
    k = float(rigidity_k)
    conf = 1.0 - torch.exp(-tr / (k * k + 1e-8))            #  contours 置信度
    l_rigidity = ((Jxy.pow(2) / (tr + 1e-6)) * conf).mean()

    # 轮廓保型：强轮廓抑制被 3×3 平滑抹平
    uf = u.reshape(B * C * F, 1, H, W)
    us = NF.avg_pool2d(NF.pad(uf, (1, 1, 1, 1), mode="replicate"), 3, 1).reshape(B, C, F, H, W)
    ck = float(contour_k)
    edge = 1.0 - torch.exp(-tr.unsqueeze(1) / (ck * ck + 1e-8))
    l_contour = ((u - us).pow(2) * edge).mean()

    # 左右对称能量图（弱点，仅对称前景适用）
    E = tr
    l_symmetry = (E - torch.flip(E, dims=[-1])).pow(2).mean()
    return {"rigidity": l_rigidity, "contour": l_contour, "symmetry": l_symmetry}


def self_test():
    """CPU 自检：旁路逐位等价 / 启用 step0 逐位等价 / 梯度可达 / 参数预算 / 辅助 loss 可反传。"""
    torch.manual_seed(0)
    m = A6GeomPrior(enabled=False)
    x = torch.randn(1, 9 * 15 * 22, 3072, dtype=torch.bfloat16)
    assert torch.equal(m(x), x), "bypass not bitwise"
    m.enabled = True
    with torch.no_grad():
        y = m(x)
    assert torch.equal(y, x), "strength=0 step0 not bitwise"
    # 非零强度后 finite + 梯度可达
    with torch.no_grad():
        m.strength.fill_(0.2)
    y = m(x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    zeros = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    print("[A6] grad-missing:", zeros, "param_report:", m.param_report(), flush=True)
    # 辅助 loss
    f = torch.randn(1, 48, 9, 15, 22, requires_grad=True)
    ls = geom_aux_losses(f)
    sum(ls.values()).backward()
    print("[A6] aux losses:", {k: round(float(v.detach()), 6) for k, v in ls.items()}, flush=True)
    assert f.grad is not None and torch.isfinite(f.grad).all()


if __name__ == "__main__":
    self_test()
