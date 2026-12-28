# -*- coding: utf-8 -*-
"""RSDDA-VHead：注意力替换升级 + 真加头（24 -> 32 可分解虚拟头 + 统一 Head Operator）。

这是对用户纠偏「注意力替换升级，然后加上头」的落地，区别于此前两条已证无效的路径：
  * E1 离线减头压缩（32Q/8KV、降 head_dim）：FAIL，破坏 Q-KV 配对与 RoPE 量纲；
  * E1' 输出侧纯线性旁挂（_IntraHead/_InterHead/_CrossDomain）：latent/pixel 两轮
    BLAPO 训练均 NO-GAIN，因为它没有新增任何注意力头，只是在 o0 上做增量变换。

本模块真正「加头」：保持原 24x128 头的 QKVO/RoPE/SDPA 逐位不动，新增 m_aug=8 个
可分解虚拟头（Virtual Heads，24 + 8 = 32 Query 逻辑头，对齐 RSDDA 方案 §2「32 个
Query 头」与 §2.1「从原 Q/K/V 结构分解虚拟头」）：
  1. 低秩头间组合 C_q,C_k,C_v = U@V (24x8) 从原 24 头 Q/K/V 派生新头 Q/K/V
     （IHA pseudo-head / MEA Head-level Linear Composition 思想，非随机独立头）；
  2. 新头跑各自独立的 SDPA，得到 8 张新注意力图（不改原 24 头 softmax 分母）；
  3. 32 个逻辑头 H = cat(o0_24, h_aug_8) 进入统一 Head Operator 三层次：
       - 头内：有界有理函数残差 R(H)=H+gamma*(a0+a1H+a2H^2)/(1+softplus(b1)|H|+softplus(b2)H^2)，
         分母 >=1，gamma 零初值；
       - 头间：G=U@V^T 低秩结构化传播（32x32，V 零初值）；
       - 域间：沿序列维 depthwise 1D 空间/时间耦合（零初值）；
  4. 全部增量经低秩输出投影回注主干。

step-0 逐位透传硬约束：
  - 全局 gate 为 FP32 标量，初值 0（严禁 bf16 零初值门控）；
  - 所有 Head Operator 输出层零初值，输出乘 gate，故 step-0 o = o0 + 0，max_diff == 0；
  - 内部组合/投影权重为小随机初值，保证 step-0 梯度能经 gate 打开全部通路；
  - 可回滚：unwrap 即还原原 self_attn；不动任何已冻结 ckpt。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

NH = 24
HD = 128
DIM = NH * HD  # 3072


def _sdpa_heads(q, k, v):
    """q/k/v: [B,S,nh,hd] -> [B,S,nh,hd]。ROCm 纪律：每次新建 MATH 后端。"""
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=0.0)
    return out.transpose(1, 2).contiguous()


def extract_qkv(orig, x, freqs):
    """按 orig 类型提取 SDPA 之前的 [B,S,24,128] q,k,v（只读，不改 orig 权重/前向）。

    覆盖 27 层 ASPX2Attention 与 3 层 SakikoM85SelfAttention / 教师 WanSelfAttention。
    """
    b, s = x.shape[:2]
    if hasattr(orig, "_qkv_full") and hasattr(orig, "qkv"):  # ASPX2Attention
        q, k, v, _ = orig._qkv_full(x, freqs)
        return q.view(b, s, NH, HD), k.view(b, s, NH, HD), v.view(b, s, NH, HD)
    from sakiko_m85_attention import _apply_rope1
    n, d = orig.num_heads, orig.head_dim
    if n != NH or d != HD:
        raise ValueError(f"unexpected head layout {n}x{d}, expect {NH}x{HD}")
    q = _apply_rope1(orig.norm_q(orig.q(x)).view(b, s, n, d), freqs).view(b, s, n, d)
    k = _apply_rope1(orig.norm_k(orig.k(x)).view(b, s, n, d), freqs).view(b, s, n, d)
    v = orig.v(x).view(b, s, n, d)
    return q, k, v


class _BoundedRational(nn.Module):
    """头内有界有理残差，分组共享系数，gamma 零初值 -> step-0 增量严格为 0。"""
    def __init__(self, nh=32, hd=HD, groups=4):
        super().__init__()
        assert nh % groups == 0
        self.groups, self.gs, self.hd = groups, nh // groups, hd
        # a 类给小随机初值、b 类负初值（softplus(-3)≈0.049 -> 分母≈1），
        # gamma 保持零初值：避免 gamma=0 且 a*=0 时「双零死锁」导致梯度全零，
        # 同时保证 rational 输出在 step-0 恒等于 0（乘 gamma）。
        for nm in ("a0", "a1", "a2"):
            setattr(self, nm, nn.Parameter(torch.randn(groups, hd) * 0.02))
        for nm in ("b1", "b2"):
            setattr(self, nm, nn.Parameter(torch.full((groups, hd), -3.0)))
        self.gamma = nn.Parameter(torch.zeros(groups, dtype=torch.float32))

    def forward(self, H):
        b, s, nh, hd = H.shape
        x = H.reshape(b, s, self.groups, self.gs, hd)
        a0 = self.a0.to(H.dtype).view(1, 1, self.groups, 1, hd)
        a1 = self.a1.to(H.dtype).view(1, 1, self.groups, 1, hd)
        a2 = self.a2.to(H.dtype).view(1, 1, self.groups, 1, hd)
        b1 = F.softplus(self.b1.to(H.dtype)).view(1, 1, self.groups, 1, hd)
        b2 = F.softplus(self.b2.to(H.dtype)).view(1, 1, self.groups, 1, hd)
        x2 = x * x
        num = a0 + a1 * x + a2 * x2
        den = 1.0 + b1 * x.abs() + b2 * x2  # 严格 >= 1
        gam = self.gamma.to(H.dtype).view(1, 1, self.groups, 1, 1)
        return (gam * (num / den)).reshape(b, s, nh, hd)


class _HeadProp(nn.Module):
    """头间低秩结构化传播 G = U@V^T (nh x nh)，V 零初值 -> step-0 为 0。"""
    def __init__(self, nh=32, rank=8):
        super().__init__()
        self.U = nn.Parameter(torch.randn(nh, rank) * 0.02)
        self.V = nn.Parameter(torch.zeros(rank, nh))

    def forward(self, H):
        # H [B,S,nh,hd]; G[j,h]
        G = (self.V.t() @ self.U.t()).to(H.dtype)
        return torch.einsum("bshd,jh->bsjd", H, G)


class _CrossDomain(nn.Module):
    """沿序列维 depthwise 1D 空间/时间耦合，零初值 -> step-0 为 0。"""
    def __init__(self, dim=DIM, k=3):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2,
                            groups=dim, bias=False)
        nn.init.zeros_(self.dw.weight)

    def forward(self, flat):
        # flat [B,S,DIM]
        return self.dw(flat.transpose(1, 2)).transpose(1, 2)


class RSDDAVirtualHead(nn.Module):
    """step-0 逐位透传的「加头 + 统一 Head Operator」注意力替换升级模块。"""

    def __init__(self, orig, m_aug=8, rank=8, proj_rank=64, groups=4,
                 domain_k=3, gate=0.0):
        super().__init__()
        self.orig = orig
        self.m_aug = int(m_aug)
        self.rank = int(rank)
        nh_all = NH + self.m_aug
        # 低秩头间组合 24 -> m_aug（派生虚拟头 Q/K/V）
        for nm in ("q", "k", "v"):
            setattr(self, "U_" + nm, nn.Parameter(torch.randn(NH, rank) * 0.02))
            setattr(self, "V_" + nm, nn.Parameter(torch.randn(rank, self.m_aug) * 0.02))
        # 统一低秩输出投影：输入 = cat([h_aug(m_aug), Delta32(nh_all)], dim=-1) * HD
        in_dim = (self.m_aug + nh_all) * HD
        self.Wa = nn.Parameter(torch.randn(in_dim, proj_rank) * 0.02)
        # Wb 零初值：即使 gate 打开到 1.0，step-0 回注增量仍严格为 0（逐位透传）；
        # 首步 dL/dWb=(feat@Wa)^T@dL/dout 非零，BLAPO 可安全温和打开全部通路。
        self.Wb = nn.Parameter(torch.zeros(proj_rank, DIM))
        # 统一 Head Operator 三层次
        self.rational = _BoundedRational(nh_all, HD, groups)
        self.prop = _HeadProp(nh_all, rank)
        self.domain = _CrossDomain(DIM, domain_k)
        # 全局 FP32 门控（初值 0 -> step-0 严格透传）
        self.gate = nn.Parameter(torch.tensor(float(gate), dtype=torch.float32),
                                 requires_grad=False)
        self.impl = "rsdda_vhead"
        # 对齐原层设备/dtype，仅 gate 保持 FP32
        p0 = next(orig.parameters())
        for name, p in self.named_parameters():
            if name.startswith("orig.") or name == "gate":
                continue
            p.data = p.data.to(device=p0.device, dtype=p0.dtype)
        self.gate.data = self.gate.data.to(p0.device)

    def param_count(self):
        return sum(p.numel() for n, p in self.named_parameters()
                   if not n.startswith("orig.") and p.numel() > 1)

    def delta(self, o0, x, freqs):
        b, s, d = o0.shape
        assert d == DIM, f"expect {DIM}, got {d}"
        q24, k24, v24 = extract_qkv(self.orig, x, freqs)
        Cq = (self.U_q @ self.V_q).to(q24.dtype)   # [24, m_aug]
        Ck = (self.U_k @ self.V_k).to(k24.dtype)
        Cv = (self.U_v @ self.V_v).to(v24.dtype)
        qa = torch.einsum("bshd,hj->bsjd", q24, Cq)
        ka = torch.einsum("bshd,hj->bsjd", k24, Ck)
        va = torch.einsum("bshd,hj->bsjd", v24, Cv)
        ha = _sdpa_heads(qa, ka, va)                # [B,S,m_aug,HD] 新注意力图
        H32 = torch.cat([o0.view(b, s, NH, HD), ha], dim=2)  # 32 逻辑头
        d_head = self.rational(H32) + self.prop(H32)         # [B,S,32,HD]
        feat = torch.cat([ha.reshape(b, s, self.m_aug * HD),
                          d_head.reshape(b, s, H32.shape[2] * HD)], dim=2)
        out = (feat @ self.Wa) @ self.Wb + self.domain(o0)
        return out * self.gate.to(o0.dtype)

    def forward(self, x, freqs, transformer_options={}):
        o0 = self.orig(x, freqs, transformer_options)
        if float(self.gate.item()) == 0.0 and not self.training:
            return o0  # step-0 快速透传，零额外开销
        return o0 + self.delta(o0, x, freqs)

    def extra_repr(self):
        return f"24+{self.m_aug} virtual heads, gate={float(self.gate):.3f}"


def wrap_model_attentions(mp, layers, **kwargs):
    """把指定层的 self_attn 包装为 RSDDAVirtualHead（幂等，可回滚）。"""
    mods = dict(mp.model.named_modules())
    wrapped = {}
    for li in layers:
        par = mods[f"diffusion_model.blocks.{li}"]
        att = par.self_attn
        if isinstance(att, RSDDAVirtualHead):
            wrapped[li] = att
            continue
        w = RSDDAVirtualHead(att, **kwargs)
        setattr(par, "self_attn", w)
        wrapped[li] = w
    return wrapped


def unwrap_model_attentions(mp, layers):
    """回滚：还原被包装的原 self_attn。"""
    mods = dict(mp.model.named_modules())
    for li in layers:
        par = mods[f"diffusion_model.blocks.{li}"]
        att = par.self_attn
        if isinstance(att, RSDDAVirtualHead):
            setattr(par, "self_attn", att.orig)
