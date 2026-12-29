# -*- coding: utf-8 -*-
"""CLU (Causal Latent Upscaler) — 确定性 post-denoising latent 超分.

依据: "A Lightweight Latent Upscaling Framework for Scalable Video Generation"
      (Kun Li, Lai-Man Po, Mengyang Liu, IEEE TCSVT 2026).

设计要点（与论文一致）:
  - 确定性后去噪变换: 作用在已采样干净的 latent 上, 不参与随机去噪循环,
    完全解耦于冻结的 4.5581B 扩散管线 (即插即用, 不改任何权重).
  - VAE 感知: 直接在 VAE latent 域做 2x 空间超分 [B,C,T,H,W] -> [B,C,T,2H,2W],
    训练时用 VAE 解码后的像素感知损失对齐 decoder 特性.
  - 因果时序注意力: 沿时间维 T 做 causal mask (第 t 帧只 attend <=t 帧),
    在粗空间网格上池化后做轻量注意力, 保持时序一致且不泄露未来帧.
  - 轻量: ~1M 参数, 零初值门控 gate=0 时退化为纯双线性上采样 (step0 透传).

用途: 独立解码进程 fast_vae_decode.py 在 FULL/tiled 解码前对 latent 施加 CLU,
      输出 2x 分辨率 latent -> tiled24 解码 960x1408.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gate_zero(gate: torch.Tensor, holder, attr: str) -> bool:
    """推理期 gate 冻结：按 (data_ptr, _version) 缓存 CPU 标量，避免每 forward GPU→CPU 同步。

    训练期优化器 in-place 更新会递增 _version；.data 替换会改 data_ptr，二者都会使缓存自动失效，
    因此与每步 .item() 严格等价，只是把同步从「每 forward 一次」降到「gate 变化时才一次」。
    """
    key = (gate.data_ptr(), gate._version)
    cache = getattr(holder, attr, None)
    if cache is not None and cache[0] == key:
        return cache[1]
    z = bool(gate.detach().item() == 0.0)
    setattr(holder, attr, (key, z))
    return z


class CausalTemporalAttention(nn.Module):
    """沿时间维 T 的因果自注意力 (在粗空间网格 token 上), 保持时序一致."""

    def __init__(self, c: int, n_heads: int = 4, eps: float = 1e-6):
        super().__init__()
        self.nh = n_heads
        self.hd = c // n_heads
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv3d(c, 3 * c, 1)
        self.proj = nn.Conv3d(c, c, 1)
        self.gate = nn.Parameter(torch.zeros(1))  # 零初值门控

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate=0 时数学恒等于 0，直接透传 0 张量，省掉整个注意力；无需 .item() 同步
        if _gate_zero(self.gate, self, "_gate_zero_cache"):
            return torch.zeros_like(x)
        # x: [B,C,T,H,W] -> 粗空间池化到 <= (15,22) 降低注意力开销
        b, c, t, h, w = x.shape
        gh, gw = min(h, 15), min(w, 22)
        xp = F.adaptive_avg_pool3d(x, (t, gh, gw)) if (h, w) != (gh, gw) else x
        # 逐帧 GroupNorm: 先 (b,t) 合并到 batch 维 (t 紧跟 b), 再 norm
        xp4 = xp.permute(0, 2, 1, 3, 4).reshape(b * t, c, gh, gw)
        xn = self.norm(xp4).reshape(b, t, c, gh, gw).permute(0, 2, 1, 3, 4)
        # Conv3d 输出 [B,3c,t,gh,gw]; 通道 3c 连续, 拆 (3,nh,hd) 后把 t 移到前面
        qkv = self.qkv(xn).view(b, 3, self.nh, self.hd, t, gh, gw)
        qkv = qkv.permute(0, 1, 4, 2, 5, 6, 3)  # [B,3,t,nh,gh,gw,hd]
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # [B,t,nh,gh,gw,hd]
        # token 轴 = (t,gh*gw), hd 为末维: [B,nh,T*M,hd]
        m = gh * gw
        qf = q.reshape(b, t * m, self.nh, self.hd).transpose(1, 2)
        kf = k.reshape(b, t * m, self.nh, self.hd).transpose(1, 2)
        vf = v.reshape(b, t * m, self.nh, self.hd).transpose(1, 2)
        # 因果按「帧」而非「token」: query 帧 ti 只看 key 帧 0..ti（同帧空间 token 互相可见）。
        # 逐帧切 key/value + SDPA，因果性由切片保证，不再构造 [N,N] mask 或物化 [B,nh,N,N] 矩阵；
        # 峰值注意力从 [B,nh,T*M,T*M] 降到 [B,nh,M,T*M]（本配置 ~9x 显存下降），数学逐项等价
        # （SDPA 内部 scale=hd^-0.5 与原 scale 一致，fp32 softmax）。
        o_frames = []
        for ti in range(t):
            qt = qf[:, :, ti * m:(ti + 1) * m, :]
            kt = kf[:, :, :(ti + 1) * m, :]
            vt = vf[:, :, :(ti + 1) * m, :]
            o_frames.append(F.scaled_dot_product_attention(qt, kt, vt))
        o = torch.cat(o_frames, dim=2).reshape(b, self.nh, t, gh, gw, self.hd)
        o = o.permute(0, 1, 5, 2, 3, 4).reshape(b, c, t, gh, gw)
        # 仅对空间维插值: 把 (b,t) 合并到 batch 维, t 必须紧跟 b 才不跨帧混排
        o4 = o.permute(0, 2, 1, 3, 4).reshape(b * t, c, gh, gw)
        o4 = F.interpolate(o4, size=(h, w), mode="bilinear", align_corners=False)
        o = o4.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return self.gate * torch.tanh(self.proj(o))


class CausalLatentUpscaler(nn.Module):
    """2x 确定性 latent 超分 + 因果时序注意力, 零初值门控."""

    def __init__(self, c: int = 48, scale: int = 2, base_ch: int = 64,
                 n_heads: int = 4, use_causal: bool = True):
        super().__init__()
        self.c = c
        self.scale = scale
        self.use_causal = use_causal
        # 轻量残差超分主干: 48 -> base_ch -> c*scale^2 -> PixelShuffle
        self.stem = nn.Conv3d(c, base_ch, (1, 3, 3), padding=(0, 1, 1))
        self.body = nn.Sequential(
            nn.GELU(),
            nn.Conv3d(base_ch, base_ch, (1, 3, 3), padding=(0, 1, 1)),
            nn.GELU(),
        )
        self.head = nn.Conv3d(base_ch, c * scale * scale, (1, 3, 3), padding=(0, 1, 1))
        self.shuffle = nn.PixelShuffle(scale)
        self.res_gate = nn.Parameter(torch.zeros(1))  # 零初值门控
        self.causal = CausalTemporalAttention(c, n_heads) if use_causal else None

    def forward(self, z_lr: torch.Tensor) -> torch.Tensor:
        """z_lr: [B,C,T,H,W] -> z_hr: [B,C,T,scale*H,scale*W]."""
        b, c, t, h, w = z_lr.shape
        # 仅空间维上采样: (b,t) 合并到 batch 维, t 紧跟 b
        z4 = z_lr.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        base = F.interpolate(z4, scale_factor=(self.scale, self.scale),
                             mode="bilinear", align_corners=False)
        base = base.reshape(b, t, c, h * self.scale, w * self.scale).permute(0, 2, 1, 3, 4)
        # 零同步门控判断：gate 冻结推理期仅首步读一次 CPU 标量，之后命中缓存
        if _gate_zero(self.res_gate, self, "_res_gate_zero_cache") and (
                self.causal is None or _gate_zero(self.causal.gate, self.causal, "_gate_zero_cache")):
            return base  # step0 恒等上采样, 零额外扰动
        feat = self.body(self.stem(z_lr))
        res = self.head(feat)  # [B,C*s^2,T,H,W]
        res4 = res.permute(0, 2, 1, 3, 4).reshape(b * t, c * self.scale * self.scale, h, w)
        res = self.shuffle(res4).reshape(b, t, c, h * self.scale, w * self.scale)
        res = res.permute(0, 2, 1, 3, 4)  # [B,C,T,H*s,W*s]
        # tanh 有界限幅: 从结构上约束残差幅度, 防止破坏 latent 全局方差 (灰化)
        z_hr = base + self.res_gate * torch.tanh(res)
        if self.causal is not None:
            z_hr = z_hr + self.causal(z_hr)
        return z_hr


def clu_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
