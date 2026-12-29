# -*- coding: utf-8 -*-
"""LiveLight E1b 保守档：解析光照系数 + 8维低维基底 + 中性光硬锚定。

来自 12-28 强度扫描：E1b(CFG双分支标定) 在 strength=0.10 有正向收益且画面稳定
（亮度 ±0.073/0.037、色温 R/B 分离 0.59、中性光逐位透传、不改语义、不过曝）。
strength 默认 0.10；light=NEUTRAL 时系数全 0 -> 逐位透传，零开销。

兼容两种 cross-attn 基座：
  - 教师 WanT2VCrossAttention（有 k/v/o/norm_q/norm_k）
  - FAGCC 的 CrossX1Cond（低秩因子 x1.Vs_*/A_*/b_*/norm_*/o）
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

DIM = 3072
N_TOKENS = 4
K = 8
DEFAULT_LIGHT = (0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0)   # 中性光 = 不加任何光照
DEFAULT_STRENGTH = 0.10


def analytic_coeffs(light):
    """8 维解析光照系数，中性光 (0,0,0.5,1,1,1,1) 时严格全 0。"""
    x, y, z, I, r, g, b = light
    dI = I - 1.0
    warm = r - b
    return torch.tensor([dI, warm * 5.0, x, y, (z - 0.5),
                         dI * warm * 5.0, x * dI, y * dI], dtype=torch.float32)


class AnalyticBasisAdapter(nn.Module):
    def __init__(self, dim=DIM, n_tokens=N_TOKENS, k=K):
        super().__init__()
        self.k = k; self.n_tokens = n_tokens; self.dim = dim
        self.Tb = nn.Parameter(torch.zeros(k, n_tokens, dim))
        self.register_buffer("coef", torch.zeros(k, dtype=torch.float32))
        self.tok_max = 0.20
        # 缓存 tok：coef/Tb 版本不变时，同一次采样只算一次，所有浅层共享
        self._tok_cache = None
        self._cache_key = None

    def set_cond(self, light):
        with torch.no_grad():
            self.coef.copy_(analytic_coeffs(light))

    def forward(self):
        key = (self.coef.data_ptr(), self.coef._version,
               self.Tb.data_ptr(), self.Tb._version, self.tok_max)
        if self._cache_key == key and self._tok_cache is not None:
            return self._tok_cache
        tok = (self.coef.view(1, self.k, 1, 1) * self.Tb.unsqueeze(0)).sum(1)
        tok = self.tok_max * torch.tanh(tok / self.tok_max)
        self._tok_cache = tok
        self._cache_key = key
        return tok

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def _static_kv(tok, proj_k, proj_v, norm_k, nh, hd, is_lowrank):
    """lighting token 的静态 K/V，只依赖 tok 与冻结投影权重 -> 可按层缓存。"""
    nt = tok.shape[1]
    if is_lowrank:
        ck = norm_k((tok @ proj_k[0]) @ proj_k[1] + proj_k[2]).view(1, nt, nh, hd).transpose(1, 2)
        cv = ((tok @ proj_v[0]) @ proj_v[1] + proj_v[2]).view(1, nt, nh, hd).transpose(1, 2)
    else:
        ck = norm_k(proj_k(tok)).view(1, nt, nh, hd).transpose(1, 2)
        cv = proj_v(tok).view(1, nt, nh, hd).transpose(1, 2)
    return ck, cv


def _lighting_attn_cached(x, ck, cv, proj_q, norm_q, proj_o, nh, hd, is_lowrank):
    """Q 按当前输入 x 动态计算，K/V 复用按层缓存的静态张量，其余逐位不变。"""
    b, s, d = x.shape
    if is_lowrank:
        q = norm_q((x @ proj_q[0]) @ proj_q[1] + proj_q[2]).view(b, s, nh, hd).transpose(1, 2)
    else:
        q = norm_q(proj_q(x)).view(b, s, nh, hd).transpose(1, 2)
    with sdpa_kernel(SDPBackend.MATH):
        yl = F.scaled_dot_product_attention(q, ck, cv)
    return proj_o(yl.transpose(1, 2).contiguous().view(b, s, d))


def _lighting_attn(x, tok, proj_k, proj_v, proj_q, norm_k, norm_q, proj_o, nh, hd, is_lowrank):
    """保留原签名（向后兼容）：每步现算静态 K/V。热路径用 _static_kv + _lighting_attn_cached。"""
    ck, cv = _static_kv(tok, proj_k, proj_v, norm_k, nh, hd, is_lowrank)
    return _lighting_attn_cached(x, ck, cv, proj_q, norm_q, proj_o, nh, hd, is_lowrank)


def apply_livelight_e1b(E, light=DEFAULT_LIGHT, ckpt=None, layers=None,
                        strength=DEFAULT_STRENGTH, n_tokens=N_TOKENS):
    """给浅层 cross-attn 安装 E1b 保守光照（自动兼容教师 cross 与 CrossX1Cond）。

    light=NEUTRAL 或 strength=0 时逐位透传、零开销。返回 (restore, state)。
    """
    mods = E["mods"]; pref = E["pref"]
    DEV = E["cond"][0][0].device
    c0 = mods[f"{pref}blocks.0"].cross_attn
    is_fagcc = hasattr(c0, "x1")
    DT = (c0.x1.o.weight if is_fagcc else c0.o.weight).dtype
    layers = list(range(6) if layers is None else layers)

    ad = AnalyticBasisAdapter(n_tokens=n_tokens).to(DEV, DT)
    if ckpt is not None:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        st = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
        ad.load_state_dict(st, strict=True)
        ad.tok_max = float(sd.get("tok_max", 0.20)) if isinstance(sd, dict) else ad.tok_max
    ad.set_cond(light)
    for p in ad.parameters():
        p.requires_grad_(False)
    ad.eval()
    active = (float(analytic_coeffs(light).abs().sum()) > 1e-8) and (float(strength) != 0.0)
    state = {"adapter": ad, "light": tuple(float(x) for x in light),
             "layers": layers, "strength": float(strength), "n_params": ad.n_params,
             "enabled": bool(active), "calls": 0, "base": "CrossX1Cond" if is_fagcc else "teacher_cross"}

    orig = {}
    for li in layers:
        ca = mods[f"{pref}blocks.{li}"].cross_attn
        orig[li] = ca.forward
        ofwd = orig[li]
        if is_fgcc := is_fagcc:
            x1 = ca.x1
            pk = (x1.Vs_k.to(DT), x1.A_k.to(DT), x1.b_k.to(DT))
            pv = (x1.Vs_v.to(DT), x1.A_v.to(DT), x1.b_v.to(DT))
            pq = (x1.Vs_q.to(DT), x1.A_q.to(DT), x1.b_q.to(DT))
            po = x1.o; nk = x1.norm_k; nq = x1.norm_q
            nh, hd = x1.nh, x1.hd
        else:
            pk = ca.k; pv = ca.v; pq = ca.q; po = ca.o; nk = ca.norm_k; nq = ca.norm_q
            nh, hd = ca.num_heads, ca.head_dim
        def make_w(ofwd, pk, pv, pq, po, nk, nq, nh, hd, lowrank):
            cache = {"key": None, "ck": None, "cv": None}  # 每层独立缓存静态 K/V
            def wrapped(in_x, ctx, transformer_options={}, **kwargs):
                x0 = ofwd(in_x, ctx, transformer_options=transformer_options, **kwargs)
                if not state["enabled"]:
                    return x0
                state["calls"] += 1
                with torch.no_grad():
                    tok = ad().to(DT)
                    key = ad._cache_key
                    if cache["key"] != key or cache["ck"] is None:
                        cache["ck"], cache["cv"] = _static_kv(tok, pk, pv, nk, nh, hd, lowrank)
                        cache["key"] = key
                    delta = _lighting_attn_cached(in_x, cache["ck"], cache["cv"],
                                                  pq, nq, po, nh, hd, lowrank)
                    return x0 + state["strength"] * delta
            return wrapped
        ca.forward = make_w(ofwd, pk, pv, pq, po, nk, nq, nh, hd, is_fgcc)

    def restore():
        for li in orig:
            mods[f"{pref}blocks.{li}"].cross_attn.__dict__.pop("forward", None)
    return restore, state
