# -*- coding: utf-8 -*-
"""RSDDA-X E1 统一 Head Operator（32Q/8KV GQA）与离线权重迁移。

按 `_doc_in/rsdda_e0_verdict.md`（E0 全 30 层审计）的数据驱动结论：
  - 全 30 层折叠 QKVO 有效秩 571–869（< 1024），8KV=1024 维完整覆盖 K/V 主能量，
    4KV=512 会截断 30/30 层 → 统一采用 32Q/8KV (head_dim=96)。
  - 跨头余弦 0.03（高度互补）→ 保留 32 个全宽 Q 头，压缩只落在 KV（GQA）。
  - 统一后注意力参数 707,788,800，比当前 725,382,144 反降 17.59M (-2.43%)。

接口与 SakikoM85SelfAttention / ASPX2Attention 逐位兼容：forward(x, freqs, transformer_options={})。
E1 只做基础替换 + 最小二乘输出重构，不含有理函数 / 四域耦合 / 虚拟头协同（留 E2/E3）。

权重迁移（无训练、闭式最小二乘，可回滚）：
  1. ASP-X² 与原生层精确折叠为全维 Wq/Wk/Wv/Wo [3072,3072] + norm_q/norm_k + bias。
  2. 由校准激活的 [q0;k0;v0] 协方差取 top-768 主成分 U=[U_0..U_7]（每块 96 维），
     作共享 Q/K/V 坐标系：Wk1=U^T Wk0, Wv1=U^T Wv0, Wq1=U_rep^T Wq0
     （U_rep 把每个 U_j 重复 4 次对应共享该 KV 头的 4 个 Q 头），保证 q_h 与 k_{h//4}
     同处 96 维子空间，点积与 RoPE 频率一致。
  3. 固定 Q/K/V，对校准集求 y1=新 GQA 注意力输出、o0=原层输出，
     闭式岭回归 Wo1 = (y1^T y1 + λI)^{-1} y1^T o0 重构整层输出（最小二乘输出重构）。
"""
from __future__ import annotations
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

try:
    from sakiko_m85_attention import SakikoRMSNorm, _apply_rope1
except ImportError:
    from .sakiko_m85_attention import SakikoRMSNorm, _apply_rope1

DIM = 3072
N_Q = 32
N_KV = 8
HEAD_DIM = DIM // N_Q      # 96
G = N_Q // N_KV            # 4 个 Q 头共享 1 个 KV 头
KV_DIM = N_KV * HEAD_DIM   # 768


def _rope_slice(freqs, head_dim=HEAD_DIM):
    """ComfyUI 预计算 freqs 按原 head_dim=128（half=64）；统一头维 96 取前 48 个复频率。"""
    need = head_dim // 2
    if os.environ.get("RSDDA_DEBUG"):
        print(f"[rope_slice] freqs={tuple(freqs.shape)} need={need}", flush=True)
    # freqs=(1,S,1,64,2,2): dim -3 是 d/2=64，末两维 (2,2) 复数打包 → reshape 得到 d=128
    if freqs.shape[-3] > need:
        return freqs[..., :need, :, :]
    return freqs


def fold_to_qkvo(att):
    """把 ASP-X² 或原生 MHA 精确折叠为等价全维 QKVO（CPU fp32 detached）。

    返回 dict: Wq,Wk,Wv,Wo [D,D], bq,bk,bv,bo [D] or None,
              nq,nk [D] (RMSNorm weight) or None (Identity), eps。
    """
    from asp_x2 import ASPX2Attention, fwht_headwise

    def c(t):
        return t.detach().float().cpu()

    is_asp = isinstance(att, ASPX2Attention)
    if is_asp:
        # ASP 前向: q = x@(Vs@Aq + diag(dq))，即 out = x@W_eff^T
        # 故折叠权重 W_eff = (Vs@Aq + diag(dq))^T = Aq.T@Vs.T + diag(dq)，
        # 与 F.linear(X,W)=X@W^T 及原生 q.weight 约定一致。
        q = att.qkv
        Vs = c(q.Vs)
        Wq = c(q.Aq).T @ Vs.T + torch.diag(c(q.dq))
        Wk = c(q.Ak).T @ Vs.T + torch.diag(c(q.dk))
        if getattr(q, "share", "joint") == "qk_v":
            Wv = c(q.Av).T @ c(q.Vs_v).T + torch.diag(c(q.dv))
        else:
            Wv = c(q.Av).T @ Vs.T + torch.diag(c(q.dv))
        p = att.proj
        Fm = fwht_headwise(torch.eye(DIM, dtype=torch.float32), 24, 128)
        # o = (y@Fm)*g + (y@Vo)@Uo + y*d_o = y@(Fm*g + Vo@Uo + diag(d_o)) = y@Wo_eff^T
        Wo = (Fm * c(p.g).unsqueeze(0) + c(p.Vo) @ c(p.Uo) + torch.diag(c(p.d_o))).T
        bq = bk = bv = bo = None
    else:
        Wq, Wk, Wv, Wo = c(att.q.weight), c(att.k.weight), c(att.v.weight), c(att.o.weight)
        bq = c(att.q.bias) if att.q.bias is not None else None
        bk = c(att.k.bias) if att.k.bias is not None else None
        bv = c(att.v.bias) if att.v.bias is not None else None
        bo = c(att.o.bias) if att.o.bias is not None else None
    nq = c(att.norm_q.weight) if not isinstance(att.norm_q, nn.Identity) else None
    nk = c(att.norm_k.weight) if not isinstance(att.norm_k, nn.Identity) else None
    return dict(Wq=Wq, Wk=Wk, Wv=Wv, Wo=Wo, bq=bq, bk=bk, bv=bv, bo=bo,
                nq=nq, nk=nk, eps=getattr(att.norm_q, "eps", 1e-6), is_asp=is_asp)


class RSDDAHeadOperator(nn.Module):
    """统一 32Q/8KV GQA 注意力算子，签名兼容 ComfyUI WanAttentionBlock。"""

    def __init__(self, dim=DIM, n_q=N_Q, n_kv=N_KV, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = dim // n_q
        self.g = n_q // n_kv
        self.kv_dim = n_kv * self.head_dim
        self.eps = float(eps)
        self.impl = "rsdda_gqa"
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, self.kv_dim)
        self.v = nn.Linear(dim, self.kv_dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = SakikoRMSNorm(dim, eps=eps)
        self.norm_k = SakikoRMSNorm(self.kv_dim, eps=eps)

    def forward(self, x, freqs, transformer_options={}):
        b, s = x.shape[:2]
        nq, nkv, d = self.n_q, self.n_kv, self.head_dim
        fr = _rope_slice(freqs, d)
        q = _apply_rope1(self.norm_q(self.q(x)).view(b, s, nq, d), fr)
        k = _apply_rope1(self.norm_k(self.k(x)).view(b, s, nkv, d), fr)
        v = self.v(x).view(b, s, nkv, d)
        q = q.transpose(1, 2)                    # [B,nq,S,d]
        k = k.transpose(1, 2)                    # [B,nkv,S,d]
        v = v.transpose(1, 2)
        with sdpa_kernel(SDPBackend.MATH):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        out = out.transpose(1, 2).reshape(b, s, self.dim)
        return self.o(out)


def _orig_forward_from_fold(F0, x, freqs):
    """用折叠权重精确复现原层（24×128 MHA）前向，返回 (o0, q0, k0, v0)。"""
    dev, dt = x.device, x.dtype

    def lin(X, W, b):
        return F.linear(X, W.to(dev, dt), b.to(dev, dt) if b is not None else None)

    def rm(X, w):
        return F.rms_norm(X, (DIM,), w.to(dev, dt), F0["eps"]) if w is not None else X

    b, s = x.shape[:2]
    q0 = _apply_rope1(rm(lin(x, F0["Wq"], F0["bq"]), F0["nq"]).view(b, s, 24, 128), freqs)
    k0 = _apply_rope1(rm(lin(x, F0["Wk"], F0["bk"]), F0["nk"]).view(b, s, 24, 128), freqs)
    v0 = lin(x, F0["Wv"], F0["bv"]).view(b, s, 24, 128)
    qh, kh, vh = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
    with sdpa_kernel(SDPBackend.MATH):
        y0 = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
    y0 = y0.transpose(1, 2).reshape(b, s, DIM)
    o0 = lin(y0, F0["Wo"], F0["bo"])
    return o0, q0.reshape(b, s, DIM), k0.reshape(b, s, DIM), v0.reshape(b, s, DIM)


@torch.no_grad()
def migrate_layer(orig_att, calib_x, calib_freqs, lam=1e-3, device=None):
    """离线把单层原注意力迁移到 RSDDAHeadOperator（最小二乘输出重构）。

    calib_x: [B,S,3072] 真实激活；calib_freqs: 对应 freqs。返回 (module, info)。
    """
    F0 = fold_to_qkvo(orig_att)
    dev = device or calib_x.device
    dt = calib_x.dtype
    module = RSDDAHeadOperator(eps=F0["eps"]).to(dev, dt)

    X = calib_x.to(dev, dt)
    fr = calib_freqs.to(dev)
    o0, q0, k0, v0 = _orig_forward_from_fold(F0, X, fr)

    # 1) 共享输入子空间 U [D,768]：对 [q0;k0;v0] 协方差 top-768 主成分
    M = torch.cat([q0.reshape(-1, DIM), k0.reshape(-1, DIM), v0.reshape(-1, DIM)], 0).float().cpu()
    C = (M.T @ M) / max(M.shape[0], 1)
    scale = C.diagonal().mean().clamp_min(1e-6)
    C = C + (1e-4 * scale) * torch.eye(DIM)
    evals, evecs = torch.linalg.eigh(C)
    U = evecs[:, -KV_DIM:].flip(1).contiguous()          # [D,768] 从大到小
    # U_rep [D,3072]：每个 U_j 重复 G 次对应共享该 KV 头的 Q 头
    U_rep = torch.cat([U[:, j * HEAD_DIM:(j + 1) * HEAD_DIM].repeat(1, G)
                       for j in range(N_KV)], dim=1)     # [D,3072]

    # 2) 初始化 Wq/Wk/Wv/Bias；norm_q 继承原 3072 norm，norm_k 用 768 全 1（吸收到 Wo 拟合）
    def proj(W, B, Umat):
        W1 = Umat.T @ W                                  # [out_new, D]
        b1 = Umat.T @ B if B is not None else None
        return W1, b1

    Wq1, bq1 = proj(F0["Wq"], F0["bq"], U_rep)
    Wk1, bk1 = proj(F0["Wk"], F0["bk"], U)
    Wv1, bv1 = proj(F0["Wv"], F0["bv"], U)
    with torch.no_grad():
        module.q.weight.copy_(Wq1.to(dev, dt))
        module.k.weight.copy_(Wk1.to(dev, dt))
        module.v.weight.copy_(Wv1.to(dev, dt))
        for attr, b1 in (("q", bq1), ("k", bk1), ("v", bv1)):
            getattr(module, attr).bias.copy_(
                b1.to(dev, dt) if b1 is not None else torch.zeros_like(getattr(module, attr).bias))
        if F0["nq"] is not None:
            module.norm_q.weight.copy_(F0["nq"].to(dev, dt))
        else:
            nn.init.ones_(module.norm_q.weight)
        nn.init.ones_(module.norm_k.weight)

    # 3) 最小二乘输出重构 Wo [3072,3072]：y1 @ Wo^T ≈ o0
    y1 = module.qkv_attn_only(X, fr) if hasattr(module, "qkv_attn_only") else _gqa_out(module, X, fr)
    Y = y1.reshape(-1, DIM).float()
    O = o0.reshape(-1, DIM).float()
    A = Y.T @ Y + (lam * Y.shape[0]) * torch.eye(DIM, device=Y.device, dtype=Y.dtype)
    B = Y.T @ O
    Wo1 = torch.linalg.solve(A, B).T                     # [D,D], 使 Y @ Wo1^T ≈ O
    bo1 = (O - Y @ Wo1.T).mean(0)
    with torch.no_grad():
        module.o.weight.copy_(Wo1.to(dev, dt))
        module.o.bias.copy_(bo1.to(dev, dt))

    # step-0 对照
    out1 = module(X, fr)
    rel = float((out1.float() - o0.float()).norm() / o0.float().norm().clamp_min(1e-12))
    return module, {
        "rel_calib": round(rel, 5),
        "o0_rms": round(float(o0.float().pow(2).mean().sqrt()), 5),
        "out1_rms": round(float(out1.float().pow(2).mean().sqrt()), 5),
        "evals_top": [round(float(v), 3) for v in evals[-3:].flip(0)],
        "params": sum(p.numel() for p in module.parameters()),
    }


def _gqa_out(module, x, freqs):
    """返回 module 在输出投影之前的注意力输出 y1 [B,S,DIM]。"""
    b, s = x.shape[:2]
    nq, nkv, d = module.n_q, module.n_kv, module.head_dim
    fr = _rope_slice(freqs, d)
    q = _apply_rope1(module.norm_q(module.q(x)).view(b, s, nq, d), fr).transpose(1, 2)
    k = _apply_rope1(module.norm_k(module.k(x)).view(b, s, nkv, d), fr).transpose(1, 2)
    v = module.v(x).view(b, s, nkv, d).transpose(1, 2)
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
    return out.transpose(1, 2).reshape(b, s, module.dim)
