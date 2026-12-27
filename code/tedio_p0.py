# -*- coding: utf-8 -*-
"""TeDiO (CVPRW 2026, arXiv:2605.14136) 免训练时序一致性优化 —— 纯 PyTorch 核心实现。

论文做法 (Algorithm 1):
  对 block i 的 self-attention, 将 Q,K reshape 成 [B, HW*Nh, F, Ch] (F=时间帧数),
  每个 spatial-head p 算 F×F 时序注意力 A_p = softmax(Q'_p K'_p^T / sqrt(Ch));
  取对角带 b∈{-1,0,+1}  d^{(b)}_p,i = (A_p)_{i,i+b};
  对角变异度 S(p) = Σ_b Σ_f ((d^{(b)}_p)_{f+1} - (d^{(b)}_p)_f)^2;
  L_TeDiO = (1/k) Σ_{p∈TopK(S)} S(p);
  z_t <- z_t - η ∇_{z_t} L_TeDiO, niters=3, 仅前 ℓ 个扩散步。

注意:
  * 本模块不 import ComfyUI; 模型侧只需在 block i 的 self_attn 前向里把
    (q, k) 后 RoPE 的张量交给 tedio_loss, 由外部对 z_t 求梯度。
  * 论文正文未给 η 数值, 这里提供相对步长口径 (eta_rel): 每次迭代
    ||Δz||/||z|| ≈ eta_rel, 等价于按梯度范数重标定的 η, 避免 bf16 梯度尺度失控。
"""
from __future__ import annotations

import torch


def tedio_temporal_attention(q: torch.Tensor, k: torch.Tensor,
                             num_heads: int, head_dim: int, frames: int) -> torch.Tensor:
    """per spatial-head 的 F×F 时序注意力.

    q, k: [B, S, num_heads*head_dim], S = frames * HW, token 顺序为 (F, H, W) 外层 F.
    返回 A: [B, HW*num_heads, F, F] (float32).
    """
    b, s, d = q.shape
    if s % frames != 0:
        raise ValueError(f"token 数 {s} 不能被 frames={frames} 整除")
    if d != num_heads * head_dim:
        raise ValueError(f"d={d} != num_heads*head_dim={num_heads * head_dim}")
    hw = s // frames
    # [B, F, HW, nh, hd] -> [B, HW, nh, F, hd] -> [B, HW*nh, F, hd]
    q_ = q.view(b, frames, hw, num_heads, head_dim).permute(0, 2, 3, 1, 4).reshape(b, hw * num_heads, frames, head_dim)
    k_ = k.view(b, frames, hw, num_heads, head_dim).permute(0, 2, 3, 1, 4).reshape(b, hw * num_heads, frames, head_dim)
    logits = torch.matmul(q_.float(), k_.float().transpose(-1, -2)) * (head_dim ** -0.5)
    return torch.softmax(logits, dim=-1)


def tedio_diag_band_score(A: torch.Tensor) -> torch.Tensor:
    """对角变异度 S(p) (式 7). A: [..., F, F] -> [..., ]."""
    total = None
    for offset in (-1, 0, 1):
        diag = torch.diagonal(A, offset=offset, dim1=-2, dim2=-1)  # [..., F-|b|]
        var = ((diag[..., 1:] - diag[..., :-1]) ** 2).sum(dim=-1)   # [..., ]
        total = var if total is None else total + var
    return total


def tedio_loss(q: torch.Tensor, k: torch.Tensor, num_heads: int, head_dim: int,
               frames: int, topk: int = 1, return_stats: bool = False):
    """L_TeDiO = (1/k) Σ_{TopK(S)} S(p) (式 8), 按 batch 取平均.

    return_stats=True 时额外返回诊断 dict (float).
    """
    A = tedio_temporal_attention(q, k, num_heads, head_dim, frames)
    S = tedio_diag_band_score(A)          # [B, HW*nh]
    b = S.shape[0]
    S_flat = S.reshape(b, -1)
    kk = max(1, min(int(topk), S_flat.shape[1]))
    vals, idx = torch.topk(S_flat, k=kk, dim=-1)
    L = vals.mean()
    if not return_stats:
        return L
    with torch.no_grad():
        diag_mass = sum(torch.diagonal(A, offset=o, dim1=-2, dim2=-1).sum(dim=-1)
                        for o in (-1, 0, 1)).mean() / 3.0
        stats = {
            "L": float(L.detach()),
            "S_mean": float(S_flat.mean()),
            "S_max": float(S_flat.max()),
            "S_topk_mean": float(vals.mean()),
            "diag_mass_mean": float(diag_mass),
            "n_patchhead": int(S_flat.shape[1]),
        }
    return L, stats


def tedio_relative_step(x: torch.Tensor, grad: torch.Tensor, eta_rel: float) -> torch.Tensor:
    """z <- z - η g, η = eta_rel * ||z|| / (||g|| + eps) (相对步长口径)."""
    g = grad.float()
    xf = x.float()
    gn = g.norm()
    xn = xf.norm()
    if not torch.isfinite(gn) or float(gn) <= 0.0:
        return x
    eta = float(eta_rel) * float(xn) / (float(gn) + 1e-12)
    return (xf - eta * g).to(x.dtype)


def _selftest():
    torch.manual_seed(0)
    B, F, HW, nh, hd = 2, 9, 6, 4, 8
    S = F * HW
    q = torch.randn(B, S, nh * hd, requires_grad=True)
    k = torch.randn(B, S, nh * hd, requires_grad=True)
    L, st = tedio_loss(q, k, nh, hd, F, topk=1, return_stats=True)
    # 参考暴力实现
    q_ = q.view(B, F, HW, nh, hd).permute(0, 2, 3, 1, 4).reshape(B, HW * nh, F, hd)
    k_ = k.view(B, F, HW, nh, hd).permute(0, 2, 3, 1, 4).reshape(B, HW * nh, F, hd)
    A = torch.softmax((q_.double() @ k_.double().transpose(-1, -2)) * hd ** -0.5, -1)
    Sref = []
    for p in range(B):
        for j in range(HW * nh):
            s = 0.0
            for b in (-1, 0, 1):
                d = [float(A[p, j, i, i + b]) for i in range(F) if 0 <= i + b < F]
                for f in range(len(d) - 1):
                    s += (d[f + 1] - d[f]) ** 2
            Sref.append(s)
    Sref = torch.tensor(Sref).view(B, HW * nh)
    top1 = Sref.max(dim=-1).values
    Lref = top1.mean().item()
    assert abs(Lref - st["L"]) < 1e-5, (Lref, st["L"])
    # 梯度: 有限差分检查一个元素
    L.backward()
    g_auto = q.grad[0, 0, 0].item()
    eps = 1e-3
    with torch.no_grad():
        q2 = q.detach().clone(); q2[0, 0, 0] += eps
        Lp = tedio_loss(q2, k.detach(), nh, hd, F, topk=1).item()
        q2[0, 0, 0] -= 2 * eps
        Lm = tedio_loss(q2, k.detach(), nh, hd, F, topk=1).item()
    g_num = (Lp - Lm) / (2 * eps)
    assert abs(g_num - g_auto) < 5e-3 * (abs(g_num) + 1.0), (g_num, g_auto)
    # 相对步长
    z = torch.randn(2, 3, 4)
    g = torch.randn(2, 3, 4)
    z2 = tedio_relative_step(z, g, 0.05)
    rel = (z2 - z).norm() / z.norm()
    assert abs(rel.item() - 0.05) < 1e-5, rel.item()
    # topk=10 与 k=1 不同
    L10 = tedio_loss(q.detach(), k.detach(), nh, hd, F, topk=10)
    assert L10.item() < Lref
    print(f"[tedio_p0] selftest PASS: L={Lref:.6f} grad_auto={g_auto:.6f} grad_num={g_num:.6f} rel_step={rel.item():.4f}")


if __name__ == "__main__":
    _selftest()
