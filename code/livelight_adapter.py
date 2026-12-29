# -*- coding: utf-8 -*-
"""LiveLight 3D 光照条件入口（M85 浅层 cross-attn 光照 token 注入）.

设计（参考 LiveLight, TOG 2026 的轻量光照适配器思想，自研实现以适配 Wan/M85）：
  - 用户指定 3D 光照参数 light = (x, y, z, intensity, r, g, b)
      位置 (x,y,z) ∈ [-1,1]^3（光源方向/位置），intensity ≥ 0，颜色 (r,g,b) ∈ [0,1]^3
  - 固定 Fourier 位置编码 + 轻量 MLP（约 1M 参数）把光照参数编码成
    n_tokens 个 lighting token，维度 = cross-attn context dim (3072)
  - 仅注入「浅层」block 的 WanT2VCrossAttention（默认 L0..L5）：
      把 lighting token 作为独立 cross-attention 分支（复用冻结的 k/v/o 投影），
      输出经零初值 gate 门控后残差加到原 cross-attn 输出上。
  - gate=0（默认）时逐位透传冻结基线，零额外计算；深层 L6..L29 完全不动，
    不扰动深层外观先验。
  - 不修改任何冻结权重（4.5581B 只读）；适配器独立可训练/可加载 ckpt。

用法：
    restore, state = UE.apply_livelight(E, light=(0.3,-0.5,0.8,1.0,1.0,0.96,0.90),
                                         ckpt=None, layers=None, strength=1.0)
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn

DIM = 3072          # M85 cross-attn context / q,k,v 维度
N_TOKENS = 4        # lighting token 个数
DEFAULT_LIGHT = (0.30, -0.50, 0.80, 1.00, 1.00, 0.96, 0.90)


class LightingTokenAdapter(nn.Module):
    """3D 光照参数 -> 浅层 cross-attn lighting tokens (~1M 参数).

    Fourier 位置编码让光源方向/位置的细微变化也能被表达；末层零初值 +
    独立 gate 参数保证初始化即恒等（step0 逐位透传）。
    """

    def __init__(self, dim: int = DIM, n_tokens: int = N_TOKENS,
                 hidden: int = 80, n_freqs: int = 24, gate_init: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        self.n_tokens = int(n_tokens)
        self.n_freqs = int(n_freqs)
        # 固定 Fourier 基 (7 维光照 -> sin/cos), 不训练, 与 NeRF/LiveLight 位置编码一致
        self.register_buffer("B", torch.randn(7, n_freqs) * 2.0)
        in_dim = 7 + 2 * n_freqs  # 55
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_tokens * dim),
        )
        # 末层零初值：初始化 tokens 严格为 0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))
        # 当前光照参数作为 buffer，随模型搬到 GPU
        self.register_buffer("light", torch.tensor(DEFAULT_LIGHT, dtype=torch.float32))
        # CPU 侧光照键 + token 缓存：避免在 forward 里读 GPU buffer（.tolist() 会 GPU→CPU 同步），
        # 同一次采样（light/gate 不变）只算一次 Fourier+MLP，所有浅层共享同一 tokens。
        self._light_key = None
        self._tok_cache = None
        self._tok_key = None
        self.set_light(DEFAULT_LIGHT)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_light(self, light):
        v = torch.as_tensor(light, dtype=torch.float32).reshape(7)
        with torch.no_grad():
            self.light.copy_(v)
        # 仅从 CPU 张量生成缓存键，绝不触碰 GPU buffer
        self._light_key = tuple(round(float(x), 5) for x in v.detach().cpu().tolist())

    def forward(self, light=None):
        """返回 [1, n_tokens, dim] 的 lighting tokens（已乘 gate）。"""
        if light is None:
            ck = (self._light_key, self.light.data_ptr(), self.light._version,
                  self.gate.data_ptr(), self.gate._version)
            if self._tok_key == ck and self._tok_cache is not None:
                return self._tok_cache
        x = self.light if light is None else torch.as_tensor(light, dtype=self.light.dtype, device=self.light.device).reshape(7)
        x = x.unsqueeze(0)                                   # [1,7]
        ph = 2.0 * math.pi * (x @ self.B)                    # [1,n_freqs]
        feat = torch.cat([x, torch.sin(ph), torch.cos(ph)], dim=-1)  # [1,55]
        tok = self.net(feat).view(1, self.n_tokens, self.dim)
        tok = self.gate.to(tok.dtype) * tok
        if light is None:
            self._tok_cache = tok
            self._tok_key = ck
        return tok


def light_from_ref_image(img01):
    """从参考图启发式估计光照参数 (无 3D 标注时的可解释默认).

    亮度 -> intensity；平均 RGB 色温 -> color；光源默认置于左上前方。
    """
    import numpy as np
    a = np.asarray(img01, dtype=np.float32)
    mean_rgb = a.reshape(-1, 3).mean(axis=0) / 255.0 if a.max() > 1.5 else a.reshape(-1, 3).mean(axis=0)
    lum = float((0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2]))
    intensity = max(0.2, min(2.0, lum * 2.0))
    # 白平衡：色温相对均值归一，保留轻微色彩倾向
    c = mean_rgb / max(lum, 1e-3)
    c = c / max(float(c.max()), 1e-3)
    return (0.30, -0.50, 0.80, round(intensity, 4),
            round(float(min(1.0, c[0])), 4), round(float(min(1.0, c[1])), 4), round(float(min(1.0, c[2])), 4))


def apply_livelight(E, light=DEFAULT_LIGHT, ckpt=None, layers=None, strength: float = 1.0,
                    n_tokens: int = N_TOKENS, gate: float = 0.0):
    """给 M85 浅层 cross-attn 安装 LiveLight 光照条件入口。

    返回 (restore, state)：
      - restore(): 还原所有被包装的 shallow cross_attn.forward
      - state: 含 adapter / light / layers / calls / gate 等诊断信息
    """
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    mods = E["mods"]; pref = E["pref"]
    DEV = E["cond"][0][0].device
    # 模型权重为 bf16（cond 缓存是 fp32，采样时由 ComfyUI cast 到 bf16）
    DT = mods[f"{pref}blocks.0"].cross_attn.k.weight.dtype
    if layers is None:
        layers = [0, 1, 2, 3, 4, 5]  # 浅层 6 层；深层外观先验不动

    adapter = LightingTokenAdapter(dim=DIM, n_tokens=n_tokens, gate_init=gate).to(DEV, DT)
    if ckpt is not None:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        st = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
        adapter.load_state_dict(st, strict=True)
    adapter.set_light(light)
    for p in adapter.parameters():
        p.requires_grad_(False)
    adapter.eval()

    state = {"adapter": adapter, "light": tuple(float(x) for x in light),
             "layers": list(layers), "strength": float(strength),
             "n_params": adapter.n_params, "enabled": True, "calls": 0,
             "gate_eff": float(adapter.gate.detach()) * float(strength)}

    orig = {}
    for li in layers:
        ca = mods[f"{pref}blocks.{li}"].cross_attn
        orig[li] = ca.forward
        # 每层独立缓存光照 K/V（light 固定 -> 只算一次）
        cache = {"k": None, "v": None, "key": None}

        def make_wrapped(ca, li):
            ofwd = orig[li]
            def wrapped(x, context, transformer_options={}, **kwargs):
                x0 = ofwd(x, context, transformer_options=transformer_options, **kwargs)
                if not state["enabled"] or state["gate_eff"] == 0.0 or state["strength"] == 0.0:
                    return x0
                state["calls"] += 1
                # CPU 侧缓存键，零 GPU→CPU 同步；adapter() 命中内部 token 缓存，全程只算一次
                ck = adapter._light_key
                if cache["key"] != ck or cache["k"] is None:
                    ltok = adapter()                            # [1,n_tokens,dim]
                    with torch.no_grad():
                        cache["k"] = ca.norm_k(ca.k(ltok.to(ca.k.weight.dtype)))
                        cache["v"] = ca.v(ltok.to(ca.v.weight.dtype))
                    cache["key"] = ck
                q = ca.norm_q(ca.q(x))
                xl = optimized_attention(
                    AttentionTensorContainer(q),
                    AttentionTensorContainer(cache["k"]),
                    AttentionTensorContainer(cache["v"]),
                    heads=ca.num_heads, preferred_attention=ca.comfy_attention,
                    transformer_options=transformer_options)
                return x0 + state["strength"] * ca.o(xl)
            return wrapped

        ca.forward = make_wrapped(ca, li)

    def restore():
        for li in orig:
            mods[f"{pref}blocks.{li}"].cross_attn.__dict__.pop("forward", None)

    return restore, state
