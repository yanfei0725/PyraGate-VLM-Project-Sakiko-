"""HELIOS-X 完整双螺旋主干（蓝图 §3 字面实现）。

与 helios_strands.py 的"旁路版"不同，这里是两条**等地位独立链**全程并行：

  S_{k+1} = F_S(S_k, R_k, C_k)   结构链（coarse 7x12，全局/对象/因果，低频更新）
  R_{k+1} = F_R(R_k, S_k, C_k)   渲染链（fine 14x24，局部/多尺度/细节，高频更新）
  C_{k+1} = F_C(S_{k+1}, R_{k+1}) 跨链接口（紧凑全局状态，由两链共同更新）

关键性质（严格对齐蓝图 §3.3）：
  1. 两链 token 数不同：S 用 coarse 7x12（84/帧），R 用 fine 14x24（336/帧）。
  2. 深度不同：结构链更新频率低（每 struct_update_every 轮一次），渲染链每轮更新。
  3. 稀疏耦合：只在 coupling_every 的整数倍轮做双向 cross-attn，不是每层全融合。
  4. 双向：S 从 R 取 KV（渲染证据支持结构判断），R 从 S 取 KV（结构规划约束渲染）。
  5. C 接口：K 个 slot 的紧凑状态，每轮由两链池化更新，供下轮两链读取。
  6. Unified x0：两链各自产出 x0 贡献，加权融合成统一输出，不各自生成视频。

所有耦合/接口投影默认 gate=0.3（用户拍板：默认启用真实行为，不做零门控恒等）。
"""

import os
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

# 与 helios_efficiency 共享跨链池化口径；两种导入上下文都兼容。
try:
    from .helios_efficiency import _pool_pair as _pool_pair
except Exception:  # pragma: no cover
    try:
        from helios_efficiency import _pool_pair as _pool_pair
    except Exception:  # pragma: no cover - 独立文件加载场景的逐值等价兜底
        def _pool_pair(s, r, need_pair=False, keepdim=False):
            sp = s.mean(dim=1, keepdim=keepdim)
            rp = r.mean(dim=1, keepdim=keepdim)
            if need_pair:
                return sp, rp, torch.cat([sp, rp], dim=-1)
            return sp, rp

# OPT-IN 功能增强（默认全关）：
#   G4_HELIO_SHARED_KV_GEMM=1  同一 Linear 作 q/kv 投影时两次 GEMM 合一次
#   G4_HELIO_UNIFIED_STATE=1   统一 C/S/R 联合读写接口（joint_update/joint_forward）
_G4_SHARED_KV = os.environ.get("G4_HELIO_SHARED_KV_GEMM", "0") == "1"
_G4_UNIFIED_STATE = os.environ.get("G4_HELIO_UNIFIED_STATE", "0") == "1"


def _cross_attn(q_src: torch.Tensor, kv_src: torch.Tensor,
                q_proj: nn.Linear, kv_proj: nn.Linear,
                num_heads: int) -> torch.Tensor:
    """标准 cross-attention：Q 来自 q_src，K/V 来自 kv_src，两者 token 数可不同。"""
    B, Nq, C = q_src.shape
    if _G4_SHARED_KV and q_proj is kv_proj and q_proj.out_features == C:
        # OPT-IN：q_proj 与 kv_proj 是同一个 Linear（CrossStrandInterface 即如此）。
        # 把两路输入沿 token 维拼一次、单 GEMM 投影后切回，少一次内核启动。
        # fp32 下与两次独立 GEMM 最大差 ~8e-6（非逐位等价），故默认关闭。
        proj = q_proj(torch.cat([q_src, kv_src], dim=1))
        q = proj[:, :Nq]
        kv = proj[:, Nq:]
    else:
        q = q_proj(q_src)
        kv = kv_proj(kv_src)
    q = q.view(B, Nq, num_heads, C // num_heads).transpose(1, 2)
    kv = kv.view(B, -1, 2, num_heads, C // num_heads)
    k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(B, Nq, C)


class CrossStrandInterface(nn.Module):
    """跨链接口 C（§3.3）：K 个 slot 的紧凑全局状态。

    C_{k+1} = F_C(S_{k+1}, R_{k+1})：由两链池化后经 GRU 式门控更新，
    保留历史结构/渲染证据，防止每轮耦合丢失长期上下文。
    """

    _g4_unified_state = _G4_UNIFIED_STATE

    def __init__(self, dim: int, k_slots: int = 8, num_heads: int = 8):
        super().__init__()
        self.k = int(k_slots)
        self.slots = nn.Parameter(torch.randn(1, k_slots, dim) * 0.02)
        self.s_read = nn.Linear(dim, dim, bias=False)
        self.r_read = nn.Linear(dim, dim, bias=False)
        self.update = nn.Linear(dim * 3, dim, bias=False)  # [C, S_pool, R_pool]
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.tensor(0.3))

    def forward(self, c_prev: torch.Tensor, s: torch.Tensor,
                r: torch.Tensor) -> torch.Tensor:
        # c_prev: [B,K,C]；s/r: [B,N,C]
        B = s.shape[0]
        c = c_prev if c_prev is not None else self.slots.expand(B, -1, -1)
        # 接口从两链读取证据（cross-attn 汇总到 K 个 slot）
        ev_s = _cross_attn(c, s, self.s_read, self.s_read, 8)
        ev_r = _cross_attn(c, r, self.r_read, self.r_read, 8)
        # 共享池化：与 helios_efficiency._pool_pair 同一口径，逐值不变。
        pool_s, pool_r = _pool_pair(s, r, keepdim=True, need_pair=False)
        pool_s = pool_s.expand_as(c)
        pool_r = pool_r.expand_as(c)
        delta = self.update(torch.cat([ev_s + ev_r, pool_s, pool_r], dim=-1))
        c_new = self.norm(c + torch.tanh(self.gate) * delta)
        return c_new

    def joint_update(self, c_prev: torch.Tensor, s: torch.Tensor,
                     r: torch.Tensor):
        """OPT-IN（G4_HELIO_UNIFIED_STATE=1）：统一 C/S/R 联合读写接口。

        先按原逻辑更新 C，再把新 C 作为共享 KV 回写两链（均复用现有投影，
        不新增参数/state_dict key）。默认关闭，forward 行为逐值不变。
        """
        if not self._g4_unified_state:
            raise RuntimeError(
                "统一状态读写接口为 opt-in；需显式置 G4_HELIO_UNIFIED_STATE=1"
                " 或设置实例属性 _g4_unified_state=True 后调用")
        c_new = self.forward(c_prev, s, r)
        ds = _cross_attn(s, c_new, self.s_read, self.s_read, 8)
        dr = _cross_attn(r, c_new, self.r_read, self.r_read, 8)
        g = torch.tanh(self.gate).to(s.dtype)
        return c_new, s + g * ds, r + g * dr


class HeliosFullBlock(nn.Module):
    """一轮双链更新：F_S + F_R（可选耦合）+ C 更新。

    结构链 S：JointAttention 全局块（token 少，全局感受野）
    渲染链 R：SpatialAttention 局部块 + FFN（token 多，局部细节）
    耦合：稀疏轮里 S<->R 双向 cross-attn（各自 gate）
    """

    _g4_unified_state = _G4_UNIFIED_STATE

    def __init__(self, dim: int, s_attn: nn.Module, r_attn: nn.Module,
                 r_ffn: nn.Module, num_heads: int, coupled: bool):
        super().__init__()
        self.s_attn = s_attn
        self.r_attn = r_attn
        self.r_ffn = r_ffn
        self.s_norm = nn.LayerNorm(dim)
        self.r_norm1 = nn.LayerNorm(dim)
        self.r_norm2 = nn.LayerNorm(dim)
        self.s_gate = nn.Parameter(torch.tensor(0.3))
        self.r_gate = nn.Parameter(torch.tensor(0.3))
        # C 接口注入：S_{k+1}=F_S(S_k,R_k,C_k) 要求 C 参与两链更新。
        # C 作为 KV，两链 token 作为 Q 做 cross-attn（C 的梯度由此回传）。
        self.s_from_c_q = nn.Linear(dim, dim, bias=False)
        self.s_from_c_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.r_from_c_q = nn.Linear(dim, dim, bias=False)
        self.r_from_c_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.c_inject_s = nn.Parameter(torch.tensor(0.3))
        self.c_inject_r = nn.Parameter(torch.tensor(0.3))
        self.coupled = bool(coupled)
        if self.coupled:
            self.s_from_r_q = nn.Linear(dim, dim, bias=False)
            self.s_from_r_kv = nn.Linear(dim, 2 * dim, bias=False)
            self.r_from_s_q = nn.Linear(dim, dim, bias=False)
            self.r_from_s_kv = nn.Linear(dim, 2 * dim, bias=False)
            self.couple_s_gate = nn.Parameter(torch.tensor(0.3))
            self.couple_r_gate = nn.Parameter(torch.tensor(0.3))
        self.num_heads = int(num_heads)

    def forward(self, s: torch.Tensor, r: torch.Tensor, c: torch.Tensor,
                s_grid, r_grid, sigma=None):
        # 结构链自更新（低频）：F_S 的全局部分
        s = s + torch.tanh(self.s_gate) * self.s_attn(self.s_norm(s), grid=s_grid, sigma=sigma)
        # 渲染链自更新（高频）：F_R 的局部部分
        r = r + torch.tanh(self.r_gate) * self.r_attn(self.r_norm1(r), grid=r_grid, sigma=sigma)
        # HGConvGLU 等 FFN 需要 grid 做空间 DWConv；SwiGLU 忽略
        if bool(getattr(self.r_ffn, "needs_grid", False)):
            r = r + self.r_ffn(self.r_norm2(r), grid=r_grid)
        else:
            r = r + self.r_ffn(self.r_norm2(r))
        # C 接口注入两链（每轮）：F_S(S_k,R_k,C_k) / F_R(R_k,S_k,C_k) 的 C_k 项
        cs = _cross_attn(s, c, self.s_from_c_q, self.s_from_c_kv, self.num_heads)
        cr = _cross_attn(r, c, self.r_from_c_q, self.r_from_c_kv, self.num_heads)
        s = s + torch.tanh(self.c_inject_s) * cs
        r = r + torch.tanh(self.c_inject_r) * cr
        # 稀疏双向耦合：S_{k+1}=F_S(...R...), R_{k+1}=F_R(...S...)
        if self.coupled:
            ds = _cross_attn(s, r, self.s_from_r_q, self.s_from_r_kv, self.num_heads)
            dr = _cross_attn(r, s, self.r_from_s_q, self.r_from_s_kv, self.num_heads)
            s = s + torch.tanh(self.couple_s_gate) * ds
            r = r + torch.tanh(self.couple_r_gate) * dr
        return s, r

    def joint_forward(self, c_iface: nn.Module, c_prev: torch.Tensor,
                      s: torch.Tensor, r: torch.Tensor,
                      s_grid, r_grid, sigma=None):
        """OPT-IN（G4_HELIO_UNIFIED_STATE=1）：F_S/F_R 与 C 的联合更新。

        默认 forward 不受影响；显式调用时用 CrossStrandInterface.joint_update
        完成 C,S,R 联合读写，再回填 C。不新增参数/state_dict key。
        """
        if not self._g4_unified_state:
            raise RuntimeError(
                "统一状态读写接口为 opt-in；需显式置 G4_HELIO_UNIFIED_STATE=1"
                " 或设置实例属性 _g4_unified_state=True 后调用")
        s_new, r_new = self.forward(s, r, c_prev, s_grid, r_grid, sigma)
        c_new, s_new, r_new = c_iface.joint_update(c_prev, s_new, r_new)
        return s_new, r_new, c_new


class UnifiedX0Head(nn.Module):
    """Unified x0（蓝图 §3.3）：两链共同约束同一输出。

    结构链 coarse x0 -> 上采样到 fine；渲染链 fine x0；
    按 sigma 门控融合（高σ偏结构，低σ偏渲染，符合 S2PD 语义）。
    """
    def __init__(self, dim: int, out_channels: int):
        super().__init__()
        # 两条链各自出一个 latent 速度场（走 patch out_dim）
        self.s_head = nn.Linear(dim, out_channels)
        self.r_head = nn.Linear(dim, out_channels)
        nn.init.zeros_(self.s_head.weight); nn.init.zeros_(self.s_head.bias)
        nn.init.zeros_(self.r_head.weight); nn.init.zeros_(self.r_head.bias)
        # 注意：两个输出头均为零初始化；fuse_gate=0 时融合权重约 0.25~0.43，
        # 并不是“纯渲染”。只是两个头都从 0 起步，所以残差起点为 0。
        self.fuse_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, s: torch.Tensor, r: torch.Tensor, s_grid=(7, 12),
                r_grid=(14, 24), sigma=None) -> torch.Tensor:
        # s: [B, Nc, dim] coarse; r: [B, Nr, dim] fine
        B = r.shape[0]
        Hc, Wc = tuple(s_grid)
        Hf, Wf = tuple(r_grid)
        Tf = int(r.shape[1] // (Hf * Wf))
        T = Tf
        # 结构链 coarse x0 -> 空间上采样到 fine（每帧双线性）
        sc = self.s_head(s).view(B, T, Hc, Wc, -1).permute(0, 4, 1, 2, 3)  # [B,C,T,Hc,Wc]
        sc = F.interpolate(sc.reshape(B * T, -1, Hc, Wc), size=(Hf, Wf),
                           mode="bilinear", align_corners=False)
        sc = sc.view(B, T, -1, Hf, Wf).permute(0, 2, 1, 3, 4)
        # 渲染链 fine x0
        rc = self.r_head(r).view(B, Tf, Hf, Wf, -1).permute(0, 4, 1, 2, 3)
        # sigmoid 门控融合（sigma 高时结构权重更大）
        if sigma is not None:
            sg = torch.sigmoid(sigma.float().reshape(-1, 1, 1, 1, 1))
        else:
            sg = torch.sigmoid(self.fuse_gate)
        w = torch.sigmoid(self.fuse_gate) * (0.5 + 0.5 * sg)
        return (1 - w) * rc + w * sc
