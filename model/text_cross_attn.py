# -*- coding: utf-8 -*-
"""Text cross-attention for the Sakiko/PyraGate bottleneck (v3, 2026-11-27).

Design contract
---------------
* Only the 6 bottleneck blocks get this module.  The encoder/decoder and the
  output head stay untouched, so existing FreqFormer / full_head / band heads
  keep working.
* Text tokens are the official Wan2.2 UMT5 sequence after the official
  ``condition_embedder.text_embedder`` projection: [B, L<=128, 3072].  The
  pooled 4096-d vector remains the AdaLN condition, unchanged.
* Q/K/V/O can be copied 1:1 from official ``blocks.N.attn2``.  Official
  WanAttention normalises the *full* inner dim (3072) before reshaping heads;
  this module follows that exactly.
* ``rank>0`` turns Q/O into a structured low-rank linear (BandLR-style
  down/up factorisation).  K/V stay full and frozen by default, because they
  carry the official text->video prior.
* Gate is sigma-adaptive: ``gate = base_gate * sigma`` (clamped 0..0.2).  At
  sigma=0 the module is exactly identity; at sigma=1 it injects the full
  prior scaled by base_gate (0.1 by default).
* If ``text_tokens`` is None the whole module is a no-op.  This is essential
  for old checkpoints / inference paths that only provide pooled text.

This file is intentionally dependency-light: it does not import uvit3d.
"""

from __future__ import annotations

import glob
import os
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def sigma_to_batch(sigma, x: torch.Tensor) -> torch.Tensor:
    """Normalise sigma to float32 [B,1], accepting None / float / scalar / [B] / [B,1].

    The canonical dtype is float32, independent of the activation dtype.  The
    single-entry contract matters here: bf16 rounds 0.9 to 0.8984375 and makes
    entry/adapter sigma gates disagree.  Call sites that multiply sigma into a
    bf16 activation must cast the *resulting gate* at the point of use.
    """
    B = int(x.shape[0])
    if sigma is None:
        return torch.ones(B, 1, device=x.device, dtype=torch.float32)
    if not torch.is_tensor(sigma):
        sigma = torch.as_tensor(float(sigma), device=x.device, dtype=torch.float32)
    else:
        sigma = sigma.to(device=x.device, dtype=torch.float32)
    if sigma.ndim == 0:
        sigma = sigma.reshape(1, 1)
    elif sigma.ndim == 1:
        sigma = sigma.reshape(-1, 1)
    elif sigma.ndim > 2:
        sigma = sigma.reshape(-1, 1)
    if sigma.shape[0] == 1 and B != 1:
        sigma = sigma.expand(B, 1)
    if sigma.shape[0] != B:
        raise ValueError(f"sigma batch {sigma.shape[0]} != x batch {B}")
    return sigma


# ---------------------------------------------------------------------------
# σ 门控唯一计算入口（架构/门控修复 2026-11-27）
# ---------------------------------------------------------------------------
# 归一化唯一走上面的 sigma_to_batch（MainAgent P2 入口）；本函数是全模型固定
# 噪声级斜坡门控 g(σ) 的唯一真相来源。所有 head 的固定 σ 斜坡门控都调用它，
# 不再各自重写 ramp。
#   - sigma=None -> 全 1（恒等支路，不进图）
#   - 线性 clamp 斜坡 [0,1]，不做平方/立方等高次多项式捷径（旧 adapter 的
#     g=g·g 二次方已在此拆除）
#   - 模块侧不 detach（与现状梯度口径一致）；损失侧权重仍由训练脚本用 detached σ
def sigma_gate(sigma: Optional[torch.Tensor], ref: Optional[torch.Tensor] = None,
               lo: float = 0.0, hi: float = 1.0,
               batch: Optional[int] = None,
               dtype: Optional[torch.dtype] = None,
               device: Optional[torch.device] = None) -> torch.Tensor:
    """把噪声级 σ 归一化为 [B,1] ∈ [0,1] 的线性斜坡门控 g(σ)。

    ref: 提供 device/dtype/batch 的参考激活张量；为 None 时用 batch/dtype/device
    兜底（adapter 等无激活张量的场景）。lo/hi 为斜坡区间，区间内线性升到 1，
    区间外截断到 [0,1]。
    """
    if torch.is_tensor(ref):
        _ref = ref
    else:
        _batch = int(batch or 1)
        _ref = torch.empty(_batch, 1, device=device,
                           dtype=dtype if dtype is not None else torch.float32)
    s = sigma_to_batch(sigma, _ref)                        # 唯一归一化入口
    g = ((s - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0).to(torch.float32)
    if torch.is_tensor(ref):
        g = g.to(dtype=ref.dtype, device=ref.device)
    elif dtype is not None:
        g = g.to(dtype=dtype, device=device)
    return g


# ---------------------------------------------------------------------------
# G8 严格等价优化公共 helper
# ---------------------------------------------------------------------------
# 设计纪律（与 REFACTOR_SPEC 一致）：
#   * 构造签名 / forward 签名 / 参数名 / state_dict key 一律不变；
#   * 默认路径逐运算等价；所有改变数值结合序或后端的行为都走 opt-in 开关；
#   * 缓存只放模块级 dict（非 Parameter / 非 persistent buffer），不进 state_dict；
#   * 缓存键含 data_ptr + _version + shape + dtype + device，optimizer 原地更新
#     后 _version 自增，缓存自然失效。
import functools as _g8_functools

try:  # 老版本 torch 回退
    from torch.nn.attention import SDPBackend as _G8_SDPBackend
    from torch.nn.attention import sdpa_kernel as _g8_sdpa_kernel
except Exception:  # pragma: no cover
    _G8_SDPBackend = None
    _g8_sdpa_kernel = None

# 默认 0：严格等价原路径；1：opt-in 探针（非逐位等价 / 后端切换）
_G8_LR_FUSE = os.environ.get("G8_LR_FUSE", "0") == "1"
_G8_KV_FUSE = os.environ.get("G8_KV_FUSE", "0") == "1"
_G8_SDPA_MATH = os.environ.get("G8_SDPA_MATH", "0") == "1"

_G8_W_CACHE: dict = {}
_G8_W_CACHE_MAX = 32
_G8_MASK_CACHE: dict = {}
_G8_MASK_CACHE_MAX = 64


def _g8_wkey(tensors):
    return tuple((t.data_ptr(), int(t._version), tuple(t.shape),
                  str(t.dtype), str(t.device)) for t in tensors)


def _g8_cache_put(cache, key, value, cap):
    if len(cache) >= cap:
        cache.clear()
    cache[key] = value


def _g8_can_fuse(x, weights):
    """同输入 GEMM 合并的前提：无 autocast、全部 2D、dtype/device 一致、内维相同。"""
    if torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
        return False
    in_dim = int(weights[0].shape[1])
    return all(w.ndim == 2 and int(w.shape[1]) == in_dim
               and w.dtype == x.dtype and w.device == x.device
               for w in weights)


def _g8_cat_linear(x, weights, biases, key):
    """同输入多 Linear -> 单次 GEMM：权重/偏置沿 out 维拼接，梯度散射回原参数。

    参数名、初始化、state_dict key 完全不变；``weights`` 仍是原 nn.Linear 的
    Parameter，合成权重只作为临时缓存。数学等价于多次 F.linear 之和。
    """
    cached = _G8_W_CACHE.get(key)
    if cached is None:
        with torch.no_grad():
            outs = [int(w.shape[0]) for w in weights]
            W = torch.cat([w.detach() for w in weights], dim=0)
            b = None
            if biases is not None and any(v is not None for v in biases):
                b = torch.cat([
                    (v.detach() if v is not None
                     else torch.zeros(o, device=W.device, dtype=W.dtype))
                    for v, o in zip(biases, outs)], dim=0)
        starts, s = [], 0
        for o in outs:
            starts.append((s, s + o))
            s += o
        starts = tuple(starts)
        has_b = b is not None

        class _G8CatLinear(torch.autograd.Function):
            @staticmethod
            def forward(ctx, xx, *params):
                ctx.save_for_backward(xx)
                return F.linear(xx, W, b)

            @staticmethod
            def backward(ctx, go):
                (xx,) = ctx.saved_tensors
                gx = go.matmul(W)
                go2 = go.reshape(-1, go.shape[-1])
                xi = xx.reshape(-1, xx.shape[-1])
                gw = go2.transpose(0, 1).matmul(xi)
                grads = [gx] + [gw[so:si].contiguous() for so, si in starts]
                if has_b:
                    gb = go2.sum(0)
                    grads += [gb[so:si].contiguous() for so, si in starts]
                return tuple(grads)

        cached = (_G8CatLinear, has_b)
        _g8_cache_put(_G8_W_CACHE, key, cached, _G8_W_CACHE_MAX)
    Fn, has_b = cached
    if has_b:
        return Fn.apply(x, *weights, *biases)
    return Fn.apply(x, *weights)


def _g8_lowrank_linear(x, up_w, up_b, down_w, key):
    """低秩权重预合成：W = up @ down，单次 GEMM；梯度散射回 up/down/bias。

    数学等价于 ``up(down(x))``，但浮点结合序不同（非逐位等价），因此默认关闭，
    仅当 ``G8_LR_FUSE=1`` 调用；低秩时 dense GEMM 反而更贵，opt-in 仅作探针。
    """
    cached = _G8_W_CACHE.get(key)
    if cached is None:
        with torch.no_grad():
            W = (up_w.detach() @ down_w.detach()).detach()

        class _G8LowRankLinear(torch.autograd.Function):
            @staticmethod
            def forward(ctx, xx, *params):
                ctx.save_for_backward(xx)
                return F.linear(xx, W, up_b)

            @staticmethod
            def backward(ctx, go):
                (xx,) = ctx.saved_tensors
                gx = go.matmul(W)
                go2 = go.reshape(-1, go.shape[-1])
                xi = xx.reshape(-1, xx.shape[-1])
                gw = go2.transpose(0, 1).matmul(xi)
                gu = gw.matmul(down_w.t())
                gd = up_w.t().matmul(gw)
                gb = (go2.sum(0) if up_b is not None
                      else torch.zeros(0, device=go.device, dtype=go.dtype))
                return gx, gu, gd, gb

        cached = _G8LowRankLinear
        _g8_cache_put(_G8_W_CACHE, key, cached, _G8_W_CACHE_MAX)
    Fn = cached
    dummy = up_b if up_b is not None else x.new_zeros(0)
    return Fn.apply(x, up_w, down_w, dummy)


def _g8_rms_norm(x, mod):
    """F.rms_norm 与 nn.RMSNorm 逐位一致（fp32/bf16 实测 maxabs=0）。

    autocast 或权重 dtype 与激活不一致时回退原模块，避免改变 cast 时点。
    """
    if torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
        return mod(x)
    w = getattr(mod, "weight", None)
    if w is None or w.dtype != x.dtype:
        return mod(x)
    # nn.RMSNorm.eps 在 torch 2.15 默认为 None（F.rms_norm 内部用 1e-5），原样透传。
    return F.rms_norm(x, (int(w.numel()),), w, eps=mod.eps)


def _g8_masked_mean(t, mask, ref):
    """mask-aware 均值归约（与 AdaLNZeroText / SemanticTokenInjector 原式逐运算一致）。"""
    if mask is None:
        return t.mean(dim=1)
    m = mask.to(device=ref.device, dtype=t.dtype)
    if m.ndim == 1:
        m = m.unsqueeze(0)
    w = m.unsqueeze(-1)
    return (t * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


def _g8_bool_mask(mask, ref):
    """text_mask -> SDPA [B,1,1,L] bool，按 (ptr,version,shape,...) 复用。"""
    key = (mask.data_ptr(), int(mask._version), tuple(mask.shape),
           str(mask.dtype), str(mask.device), str(ref.device))
    out = _G8_MASK_CACHE.get(key)
    if out is None:
        m = mask.to(device=ref.device, dtype=torch.bool)
        if m.ndim == 1:
            m = m.unsqueeze(0)
        out = m[:, None, None, :]
        _g8_cache_put(_G8_MASK_CACHE, key, out, _G8_MASK_CACHE_MAX)
    return out


def _g8_sdpa(q, k, v, attn_mask=None, is_causal=False):
    """SDPA 唯一入口。默认透传原 auto；G8_SDPA_MATH=1 时 opt-in 固定 math 后端。"""
    if (_G8_SDPA_MATH and _g8_sdpa_kernel is not None
            and _G8_SDPBackend is not None):
        with _g8_sdpa_kernel([_G8_SDPBackend.MATH]):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0,
                is_causal=is_causal)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal)


# ---------------------------------------------------------------------------
# Low-rank linear (structured BandLR analogue for token-space projections)
# ---------------------------------------------------------------------------
class LowRankLinear(nn.Module):
    """y = up(down(x)) + bias, with an optional dense->low-rank SVD copy.

    It is *not* a conv-band head; it is the token-space analogue used by the
    cross-attention Q/O projections.  Both factors are trainable; bias is kept.
    """

    def __init__(self, in_features: int, out_features: int, rank: int,
                 bias: bool = True):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be > 0 for LowRankLinear")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=bias)
        # Match nn.Linear default init closely enough; the copy path overwrites.
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.kaiming_uniform_(self.up.weight, a=5 ** 0.5)
        # Two kaiming factors multiply to 1/(9*in) variance, while a dense
        # kaiming layer is 1/(3*in).  sqrt(3) restores the step-0 activation
        # scale so a full-backbone low-rank swap does not silently shrink the
        # residual stream.  copy_from_dense overwrites this anyway.
        with torch.no_grad():
            self.up.weight.mul_(3.0 ** 0.5)
        if bias:
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _G8_LR_FUSE and x.ndim >= 2 and _g8_can_fuse(x, [self.down.weight]):
            # opt-in：低秩权重预合成为单次 dense GEMM（数学等价，非逐位等价）。
            key = _g8_wkey([self.up.weight, self.down.weight])
            return _g8_lowrank_linear(
                x, self.up.weight, self.up.bias, self.down.weight, key)
        return self.up(self.down(x))

    @torch.no_grad()
    def copy_from_dense(self, weight: torch.Tensor,
                        bias: Optional[torch.Tensor] = None) -> None:
        """SVD-truncate a dense [out,in] weight into down/up factors."""
        w = weight.detach().float().cpu()
        if w.shape != (self.out_features, self.in_features):
            raise ValueError(
                f"dense weight shape {tuple(w.shape)} != "
                f"{(self.out_features, self.in_features)}")
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        r = min(self.rank, u.shape[1], vh.shape[0])
        up = (u[:, :r] * s[:r]).to(self.up.weight.device, self.up.weight.dtype)
        down = vh[:r, :].to(self.down.weight.device, self.down.weight.dtype)
        self.up.weight.copy_(up)
        self.down.weight.copy_(down)
        if bias is not None and self.up.bias is not None:
            self.up.bias.copy_(bias.to(self.up.bias.device, self.up.bias.dtype))


class _QOLinear(nn.Module):
    """Q/O holder: dense nn.Linear or structured LowRankLinear."""

    def __init__(self, dim: int, rank: int = 0, bias: bool = True):
        super().__init__()
        self.rank = int(rank)
        if self.rank > 0:
            self.proj: nn.Module = LowRankLinear(dim, dim, self.rank, bias=bias)
        else:
            self.proj = nn.Linear(dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    @torch.no_grad()
    def copy_from_dense(self, weight: torch.Tensor,
                        bias: Optional[torch.Tensor] = None) -> None:
        if isinstance(self.proj, LowRankLinear):
            self.proj.copy_from_dense(weight, bias)
        else:
            if weight.shape != self.proj.weight.shape:
                raise ValueError(
                    f"dense weight {tuple(weight.shape)} != "
                    f"{tuple(self.proj.weight.shape)}")
            self.proj.weight.copy_(weight.to(self.proj.weight.device,
                                             self.proj.weight.dtype))
            if bias is not None and self.proj.bias is not None:
                self.proj.bias.copy_(bias.to(self.proj.bias.device,
                                             self.proj.bias.dtype))

    def weight_for_svd(self) -> torch.Tensor:
        if isinstance(self.proj, LowRankLinear):
            return (self.proj.up.weight @ self.proj.down.weight).detach()
        return self.proj.weight.detach()

    @torch.no_grad()
    def zero_out(self) -> None:
        """把出口置零（低秩时零 up 因子，等价零投影）。用于 step0 严格恒等接入。"""
        if isinstance(self.proj, LowRankLinear):
            nn.init.zeros_(self.proj.up.weight)
            if self.proj.up.bias is not None:
                nn.init.zeros_(self.proj.up.bias)
        else:
            nn.init.zeros_(self.proj.weight)
            if self.proj.bias is not None:
                nn.init.zeros_(self.proj.bias)


# ---------------------------------------------------------------------------
# Official Wan text projection (4096 UMT5 -> 3072 transformer width)
# ---------------------------------------------------------------------------
class WanTextProjection(nn.Module):
    """Exact reimplementation of Wan ``condition_embedder.text_embedder``.

    PixArtAlphaTextProjection(4096, 3072, act_fn='gelu_tanh'):
        linear_1 -> GELU(tanh) -> linear_2
    """

    def __init__(self, text_dim: int = 4096, dim: int = 3072):
        super().__init__()
        self.linear_1 = nn.Linear(text_dim, dim, bias=True)
        self.act_1 = nn.GELU(approximate="tanh")
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act_1(self.linear_1(x)))

    @torch.no_grad()
    def load_from_wan(self, tensor_getter) -> None:
        """Load official ``condition_embedder.text_embedder.*`` weights."""
        for name in ("linear_1", "linear_2"):
            layer = getattr(self, name)
            layer.weight.copy_(
                tensor_getter(f"condition_embedder.text_embedder.{name}.weight")
                .to(layer.weight.device, layer.weight.dtype))
            layer.bias.copy_(
                tensor_getter(f"condition_embedder.text_embedder.{name}.bias")
                .to(layer.bias.device, layer.bias.dtype))


# ---------------------------------------------------------------------------
# Main module
# ---------------------------------------------------------------------------
class TextCrossAttention(nn.Module):
    """Bottleneck text cross-attention with sigma-adaptive gate."""

    def __init__(
        self,
        dim: int = 3072,
        num_heads: int = 24,
        text_dim: int = 3072,
        rank: int = 0,
        base_gate: float = 0.1,
        text_scale_alpha: float = 0.0,
        eps: float = 1e-5,
        freeze_kv: bool = True,
        gate_floor: float = 0.0,
        zero_init_o: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.text_dim = int(text_dim)
        self.rank = int(rank)
        self.freeze_kv = bool(freeze_kv)
        self.text_scale_alpha = float(text_scale_alpha)
        # 2026-12-08 门控最低限制保护：σ 斜坡在低噪声端会把门压到 0，
        # 模块在该区间完全不参与前向 → 长期被饿死（实测 semantic injector
        # gate≈0.09 仍在衰减）。给一个非零下限，保证任何 σ 下都有最小注入。
        self.gate_floor = float(gate_floor)
        self.zero_init_o = bool(zero_init_o)

        self.q = _QOLinear(dim, rank=self.rank, bias=True)
        self.k = nn.Linear(text_dim, dim, bias=True)
        self.v = nn.Linear(text_dim, dim, bias=True)
        self.o = _QOLinear(dim, rank=self.rank, bias=True)
        # Official Wan uses RMSNorm over the full inner dim, before head split.
        self.norm_q = nn.RMSNorm(dim, eps=eps, elementwise_affine=True)
        self.norm_k = nn.RMSNorm(dim, eps=eps, elementwise_affine=True)

        self.base_gate = nn.Parameter(torch.tensor(float(base_gate)))
        if self.zero_init_o:
            # 出口零初始化 → 接入瞬间严格恒等（x + gate*0 == x），
            # 但梯度仍能进 o（d/dO = gate*y ≠ 0），o 会自己学起来。
            self.o.zero_out()
        if self.freeze_kv:
            self.k.weight.requires_grad_(False)
            self.k.bias.requires_grad_(False)
            self.v.weight.requires_grad_(False)
            self.v.bias.requires_grad_(False)

    # ------------------------------------------------------------------
    def set_freeze_kv(self, freeze: bool) -> None:
        self.freeze_kv = bool(freeze)
        for p in (self.k.weight, self.k.bias, self.v.weight, self.v.bias):
            p.requires_grad_(not freeze)

    @torch.no_grad()
    def load_from_wan_attn2(self, tensor_getter, src_prefix: str) -> Dict[str, str]:
        """Copy official ``blocks.N.attn2`` into this module 1:1.

        ``tensor_getter(key) -> Tensor`` must resolve keys from the official
        safetensors shards.  Returns a small audit dict.
        """
        report: Dict[str, str] = {"src": src_prefix}
        q_w = tensor_getter(f"{src_prefix}.to_q.weight")
        q_b = tensor_getter(f"{src_prefix}.to_q.bias")
        k_w = tensor_getter(f"{src_prefix}.to_k.weight")
        k_b = tensor_getter(f"{src_prefix}.to_k.bias")
        v_w = tensor_getter(f"{src_prefix}.to_v.weight")
        v_b = tensor_getter(f"{src_prefix}.to_v.bias")
        o_w = tensor_getter(f"{src_prefix}.to_out.0.weight")
        o_b = tensor_getter(f"{src_prefix}.to_out.0.bias")
        nq = tensor_getter(f"{src_prefix}.norm_q.weight")
        nk = tensor_getter(f"{src_prefix}.norm_k.weight")

        # q/o can be low-rank; copy_from_dense does SVD truncation if needed.
        self.q.copy_from_dense(q_w, q_b)
        self.o.copy_from_dense(o_w, o_b)
        # K/V must stay full-rank and exactly official.
        if self.k.weight.shape != k_w.shape or self.v.weight.shape != v_w.shape:
            raise ValueError(
                f"official K/V shapes {tuple(k_w.shape)}/{tuple(v_w.shape)} "
                f"do not match module {tuple(self.k.weight.shape)}/"
                f"{tuple(self.v.weight.shape)}; text_dim must be 3072")
        self.k.weight.copy_(k_w.to(self.k.weight.device, self.k.weight.dtype))
        self.k.bias.copy_(k_b.to(self.k.bias.device, self.k.bias.dtype))
        self.v.weight.copy_(v_w.to(self.v.weight.device, self.v.weight.dtype))
        self.v.bias.copy_(v_b.to(self.v.bias.device, self.v.bias.dtype))
        self.norm_q.weight.copy_(nq.to(self.norm_q.weight.device,
                                      self.norm_q.weight.dtype))
        self.norm_k.weight.copy_(nk.to(self.norm_k.weight.device,
                                      self.norm_k.weight.dtype))
        if self.freeze_kv:
            self.set_freeze_kv(True)
        report.update({
            "q": "lowrank_svd" if self.q.rank > 0 else "dense",
            "o": "lowrank_svd" if self.o.rank > 0 else "dense",
            "kv": "frozen" if self.freeze_kv else "trainable",
        })
        return report

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        text_tokens: Optional[torch.Tensor],
        text_mask: Optional[torch.Tensor] = None,
        sigma: Optional[torch.Tensor] = None,
        text_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        text_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x [B,N,C], text_tokens [B,L,text_dim], text_mask [B,L] bool/int.

        ``text_kv`` optionally supplies pre-projected (K,V) [B,L,C] to skip
        the per-step K/V projections.  K/V are frozen in the default recipe.
        """
        if text_tokens is None and text_kv is None:
            return x
        B, N, C = x.shape
        if C != self.dim:
            raise ValueError(f"x C={C} != dim={self.dim}")

        q = _g8_rms_norm(self.q(x), self.norm_q)
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 噪声感知文本缩放：高 σ 时把文本 token 幅度放大，补偿
        # xt≈噪声时文本条件相对信号过弱。只在 per-token 路径生效；
        # 预投影 text_kv 路径没有原始 token，不做缩放。
        if (self.text_scale_alpha > 0 and text_tokens is not None
                and sigma is not None):
            _sig = sigma_to_batch(sigma, x).reshape(B, 1, 1).to(dtype=x.dtype)
            text_tokens = text_tokens * (1.0 + self.text_scale_alpha * _sig)

        if text_kv is not None:
            k_flat, v_flat = text_kv
        else:
            if text_tokens is None:
                return x
            if text_tokens.shape[-1] != self.text_dim:
                raise ValueError(
                    f"text token dim {text_tokens.shape[-1]} != {self.text_dim}")
            if (_G8_KV_FUSE
                    and _g8_can_fuse(text_tokens, [self.k.weight, self.v.weight])):
                # opt-in：K/V 同输入投影合并为单次 GEMM（数学等价）。
                key = _g8_wkey([self.k.weight, self.v.weight,
                                self.k.bias, self.v.bias])
                kv = _g8_cat_linear(
                    text_tokens, [self.k.weight, self.v.weight],
                    [self.k.bias, self.v.bias], key)
                k_flat, v_flat = kv.chunk(2, dim=-1)
                k_flat = k_flat.contiguous()
                v_flat = v_flat.contiguous()
            else:
                k_flat = self.k(text_tokens)
                v_flat = self.v(text_tokens)
        # Official norm_k is over the full inner dim [B,L,C] before head split.
        k_flat = _g8_rms_norm(k_flat, self.norm_k)
        k = k_flat.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v_flat.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if text_mask is not None:
            attn_mask = _g8_bool_mask(text_mask, x)

        y = _g8_sdpa(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).reshape(B, N, C)

        # 自适应门控：低 σ 关、高 σ 开。唯一 σ 斜坡入口 sigma_gate；输出限幅 [0,0.2]。
        g = sigma_gate(sigma, ref=x, lo=0.0, hi=1.0).reshape(B, 1, 1)
        gate = (self.base_gate.to(x.dtype) * g).clamp(0.0, 0.2)
        if self.gate_floor > 0.0:
            # 最低限制保护：不允许被 σ 斜坡压到 0（防饿死 / 完全输出为 0）。
            gate = gate.clamp(min=min(float(self.gate_floor), 0.2))
        if text_valid is not None:
            # 全链路统一 null 语义：CFG 的 null 样本即使为了 SDPA 用全 True
            # mask + zero token，也必须在这里把整个文本残差精确关掉。
            gate = gate * text_valid.to(device=x.device, dtype=x.dtype).reshape(B, 1, 1)
        return x + gate * self.o(y)


# ---------------------------------------------------------------------------
# 结构化字段槽（2026-12-08）
# ---------------------------------------------------------------------------
class StructuredFieldSlots(nn.Module):
    """把结构化解析出的字段作为**独立条件槽**，而不是摊平成一段文本再平均。

    背景：`structured_prompt()` 已经把 prompt 解析成 ENTITY/APPEARANCE/SPATIAL/
    ACTION 四个字段，但随后又被 render 回一整段字符串送进 UMT5，最后被 mean
    pooling 抹成单向量 —— 字段边界在条件里完全不可见，解析成本白付。

    这里每个字段一个槽向量（离线按 token 区间做掩码均值，见
    `tools/build_structured_field_tokens.py`），再加一个**零初始化**的字段类型
    embedding，让交叉注意力能区分"这个槽是实体还是动作"。零初始化保证接入
    瞬间与"直接用字段均值"逐位等价，不扰动已训主干。

    槽向量会被拼到 text_cross 的 K/V 序列**前面**（[slots ; tokens]），
    与文本细节 token 一起被空间特征读取。
    """

    def __init__(self, text_dim: int = 3072, n_fields: int = 5,
                 type_init: float = 0.0):
        super().__init__()
        self.text_dim = int(text_dim)
        self.n_fields = int(n_fields)
        self.type_emb = nn.Parameter(torch.full((self.n_fields, self.text_dim),
                                                float(type_init)))

    def forward(self, field_tokens: torch.Tensor,
                field_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """field_tokens [B,n,text_dim] -> ([B,n,text_dim], [B,n] bool)"""
        n = int(field_tokens.shape[1])
        if n != self.n_fields:
            raise ValueError(f"field 槽数 {n} != 配置 {self.n_fields}")
        # 类型嵌入只 cast 一次；与"逐字段相加"逐位一致，省一次临时广播副本。
        emb = self.type_emb.to(dtype=field_tokens.dtype).unsqueeze(0)
        out = field_tokens + emb
        if field_mask is None:
            field_mask = torch.ones(field_tokens.shape[:2],
                                    device=field_tokens.device, dtype=torch.bool)
        else:
            field_mask = field_mask.to(device=field_tokens.device, dtype=torch.bool)
        return out, field_mask


# ---------------------------------------------------------------------------
# Lightweight AdaLN-Zero global text injection (parallel, never replaces norm1)
# ---------------------------------------------------------------------------
class AdaLNZeroText(nn.Module):
    """Text-pooled AdaLN-Zero residual injection.

    ``x = x + gate(sigma) * (norm(x) * scale(text) + shift(text))``.
    ``text_proj`` is zero-init, so step-0 is exactly identity.  This is added
    *after* the block's normal residual path; it never replaces norm1/norm2.
    """

    def __init__(self, dim: int = 3072, text_dim: int = 3072,
                 gate_hidden: int = 256, rank: int = 0):
        super().__init__()
        self.dim = int(dim)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.rank = int(rank)
        if self.rank > 0:
            # Low-rank text->scale/shift: 3072->r->6144.  At rank=128 this is
            # ~1.19M/layer instead of 18.9M/layer, so all 30 blocks fit.
            self.text_down = nn.Linear(text_dim, self.rank, bias=False)
            self.text_up = nn.Linear(self.rank, dim * 2, bias=True)
            nn.init.zeros_(self.text_up.weight)
            nn.init.zeros_(self.text_up.bias)
        else:
            self.text_proj = nn.Linear(text_dim, dim * 2, bias=True)
            nn.init.zeros_(self.text_proj.weight)
            nn.init.zeros_(self.text_proj.bias)
        self.sigma_mlp = nn.Sequential(
            nn.Linear(1, max(8, int(gate_hidden))),
            nn.SiLU(),
            nn.Linear(max(8, int(gate_hidden)), 1),
        )
        nn.init.zeros_(self.sigma_mlp[-1].weight)
        nn.init.constant_(self.sigma_mlp[-1].bias, -3.0)
        # Residual scalar gate: g=0 makes this AdaLN path exact identity.
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def _project(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.rank > 0:
            return self.text_up(F.silu(self.text_down(pooled)))
        return self.text_proj(pooled)

    def forward(self, x: torch.Tensor, text_tokens: torch.Tensor,
                text_mask: Optional[torch.Tensor] = None,
                sigma: Optional[torch.Tensor] = None,
                tier_scale: Optional[torch.Tensor] = None,
                text_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        if text_tokens is None:
            return x
        B = x.shape[0]
        tt = text_tokens.to(device=x.device, dtype=x.dtype)
        # 共享 mask-aware 归约 helper（与 SemanticTokenInjector 同一入口）。
        pooled = _g8_masked_mean(tt, text_mask, x)
        scale, shift = self._project(pooled).chunk(2, dim=-1)
        scale = scale.unsqueeze(1)
        shift = shift.unsqueeze(1)
        if sigma is None:
            sig = x.new_ones(B, 1)
        else:
            sig = sigma_to_batch(sigma, x).reshape(B, 1)
        gate = torch.sigmoid(self.sigma_mlp(sig.to(self.sigma_mlp[0].weight.dtype)))
        gate = gate.to(x.dtype).unsqueeze(-1)  # [B,1,1]
        if tier_scale is not None:
            gate = gate * tier_scale.to(device=x.device, dtype=x.dtype).reshape(B, 1, 1)
        if text_valid is not None:
            gate = gate * text_valid.to(device=x.device, dtype=x.dtype).reshape(B, 1, 1)
        return x + self.residual_gate.to(x.dtype) * gate * (self.norm(x) * scale + shift)


# ---------------------------------------------------------------------------
# Sigma sliding adapter (shared backbone, no expert) and 4-tier context tokens
# ---------------------------------------------------------------------------
class SigmaSlidingAdapter(nn.Module):
    """Shared σ-gated residual adapter.  No second expert, no hard routing.

    ``g(σ)=clamp((σ-lo)/(hi-lo),0,1)``（线性斜坡，唯一入口 sigma_gate），
    ``h=h+g(σ)*up(silu(down(norm(h))))``.
    ``up`` is zero-init, so step-0 is exact identity.  Low-σ samples get g=0
    and cannot update this branch, which is what removes the 000/002200
    gradient fight without duplicating the 3.3B backbone.
    """

    def __init__(self, dim: int = 3072, rank: int = 64,
                 lo: float = 0.78, hi: float = 0.98):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.lo = float(lo)
        self.hi = float(hi)
        self.norm = nn.RMSNorm(dim, eps=1e-5, elementwise_affine=True)
        self.down = nn.Linear(dim, rank, bias=True)
        self.up = nn.Linear(rank, dim, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        # Residual scalar gate: g=0 makes the whole adapter identity even if
        # up/down are later unfrozen.  This is the hot-start contract.
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def gate(self, sigma: Optional[torch.Tensor], dtype: torch.dtype,
             device: torch.device, batch: int = 1) -> torch.Tensor:
        # 唯一 σ 斜坡入口 sigma_gate；旧 g=g·g 二次方高次捷径已拆除。
        return sigma_gate(sigma, ref=None, lo=self.lo, hi=self.hi,
                          batch=batch, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, sigma: Optional[torch.Tensor] = None,
                extra_gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        # extra_gate 为历史残留的二次门控旁路，已拆除（A-04）；形参保留仅兼容
        # 旧调用签名，不参与任何计算。
        B = x.shape[0]
        g = self.gate(sigma, x.dtype, x.device, batch=B)
        if g.shape[0] == 1 and B != 1:
            g = g.expand(B, 1)
        # RMSNorm 走共享融合入口（逐位一致）；down/up 两次投影的 cast 时点不变。
        nx = _g8_rms_norm(x, self.norm).to(self.down.weight.dtype)
        y = self.up(F.silu(self.down(nx)).to(x.dtype))
        return x + self.residual_gate.to(x.dtype) * g.unsqueeze(1) * y


class _LowRankTokenCross(nn.Module):
    """Cross-attend two token sets through a rank bottleneck.

    q from ``query``, k/v from ``context``; attention runs in rank space.
    Output projection is zero-init, so the whole module starts as identity.
    """

    def __init__(self, dim: int = 3072, rank: int = 128, heads: int = 8):
        super().__init__()
        assert rank % heads == 0
        self.q_in = nn.Linear(dim, rank, bias=False)
        self.k_in = nn.Linear(dim, rank, bias=False)
        self.v_in = nn.Linear(dim, rank, bias=False)
        self.out = nn.Linear(rank, dim, bias=True)
        self.norm_q = nn.RMSNorm(rank)
        self.norm_k = nn.RMSNorm(rank)
        self.mha = nn.MultiheadAttention(rank, heads, batch_first=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        mha_dtype = self.mha.in_proj_weight.dtype
        q = _g8_rms_norm(self.q_in(query), self.norm_q).to(mha_dtype)
        if (_G8_KV_FUSE
                and _g8_can_fuse(context, [self.k_in.weight, self.v_in.weight])):
            # opt-in：K/V 同 context 投影合并为单次 GEMM（数学等价）。
            key = _g8_wkey([self.k_in.weight, self.v_in.weight])
            kv = _g8_cat_linear(
                context, [self.k_in.weight, self.v_in.weight], None, key)
            k_raw, v_raw = kv.chunk(2, dim=-1)
            k = _g8_rms_norm(k_raw.contiguous(), self.norm_k).to(mha_dtype)
            v = v_raw.contiguous().to(mha_dtype)
        else:
            k = _g8_rms_norm(self.k_in(context), self.norm_k).to(mha_dtype)
            v = self.v_in(context).to(mha_dtype)
        y, _ = self.mha(q, k, v, need_weights=False)
        return self.out(y.to(query.dtype))


class TierContextTokens(nn.Module):
    """Four learnable pyramid tokens: scene / actor / part / pixel.

    They are NOT inserted into the spatial token sequence (that would break
    ``N == T*H*W``).  They read the bottleneck state once, write global context
    back, and are then injected per tier through the existing ``tier_mod`` path.
    This is both self-conditioning and register tokens in one module.
    """

    def __init__(self, dim: int = 3072, n_tiers: int = 4,
                 rank: int = 128, heads: int = 8):
        super().__init__()
        self.dim = int(dim)
        self.n_tiers = int(n_tiers)
        self.tokens = nn.Parameter(torch.zeros(n_tiers, dim))
        nn.init.normal_(self.tokens, std=0.02)
        self.read = _LowRankTokenCross(dim, rank, heads)
        self.write = _LowRankTokenCross(dim, rank, heads)
        self.cond_proj = nn.Sequential(
            nn.Linear(dim, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, dim, bias=True),
        )
        nn.init.zeros_(self.cond_proj[-1].weight)
        nn.init.zeros_(self.cond_proj[-1].bias)
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor):
        B = z.shape[0]
        tok = self.tokens.unsqueeze(0).expand(B, -1, -1).to(z.dtype)
        g = self.residual_gate.to(z.dtype)
        tok = tok + g * self.read(tok, z)
        z = z + g * self.write(z, tok)
        cond = g * self.cond_proj(tok.mean(dim=1))
        return z, tok, cond


class CoarseX0Head(nn.Module):
    """Parameter-free coarse x0 head: 2×2 average pool only.

    It deliberately owns no weights.  Coarse supervision reuses the main x0
    prediction/target, so the budget stays 0 trainable parameters; this module
    exists so the coarse path is an explicit structure, not an ad-hoc loss.
    """

    def __init__(self, kernel=(1, 2, 2), stride=(1, 2, 2)):
        super().__init__()
        self.kernel = tuple(int(x) for x in kernel)
        self.stride = tuple(int(x) for x in stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool3d(x, kernel_size=self.kernel, stride=self.stride)


# ---------------------------------------------------------------------------
# Bottleneck global modulation (cheap, zero-init identity)
# ---------------------------------------------------------------------------
class BottleneckGlobalMLP(nn.Module):
    """Global average-pool -> 2-layer MLP -> per-channel scale.

    ``x = x * (1 + scale(pool(x)))``; the last linear layer is zero-init, so
    step-0 is exactly identity.  Rank=128 keeps it ~0.79M params per block.
    """

    def __init__(self, dim: int = 3072, rank: int = 128):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.down = nn.Linear(dim, rank, bias=True)
        self.up = nn.Linear(rank, dim, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=1)
        # RMSNorm 融合入口（逐位一致）；批量投影 down/up 保持原 cast 时点。
        scale = self.up(F.silu(self.down(_g8_rms_norm(pooled, self.norm)))
                        .to(dtype=self.up.weight.dtype))
        return x * (1.0 + scale.unsqueeze(1).to(dtype=x.dtype))


# ---------------------------------------------------------------------------
# Official checkpoint loader
# ---------------------------------------------------------------------------
def _find_transformer_shards(ckpt_dir: str) -> Iterable[str]:
    pat = os.path.join(ckpt_dir, "transformer", "*.safetensors")
    files = sorted(glob.glob(pat))
    if not files:
        # also accept a direct transformer dir
        files = sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no transformer safetensors under {ckpt_dir}")
    return files


class WanTensorGetter:
    """Lazy key->tensor resolver across official safetensors shards."""

    def __init__(self, ckpt_dir: str):
        from safetensors import safe_open
        self._safe_open = safe_open
        self.files = list(_find_transformer_shards(ckpt_dir))
        # Do NOT scan every key of every ~5GB shard here.  The official
        # transformer has no index json; scanning all five shards made model
        # build take 15+ minutes.  Resolve each requested key lazily instead.
        self.key_to_file = {}

    def __call__(self, key: str) -> torch.Tensor:
        f = self.key_to_file.get(key)
        if f is not None:
            with self._safe_open(f, framework="pt", device="cpu") as sf:
                return sf.get_tensor(key)
        last_err = None
        for f in self.files:
            try:
                with self._safe_open(f, framework="pt", device="cpu") as sf:
                    tensor = sf.get_tensor(key)
                self.key_to_file[key] = f
                return tensor
            except Exception as exc:  # key not in this shard
                last_err = exc
                continue
        raise KeyError(f"official key not found: {key}") from last_err


# The official transformer is scanned once per checkpoint path; decoder and
# encoder text-cross init both reuse this getter instead of re-reading shards.
_WAN_GETTER_CACHE: dict[str, WanTensorGetter] = {}


def _wan_getter(ckpt_dir: str) -> WanTensorGetter:
    key = os.path.abspath(str(ckpt_dir))
    getter = _WAN_GETTER_CACHE.get(key)
    if getter is None:
        getter = WanTensorGetter(ckpt_dir)
        _WAN_GETTER_CACHE[key] = getter
    return getter


def init_text_cross_from_wan(model: nn.Module, ckpt_dir: str,
                             src_blocks: Tuple[int, ...] = (12, 13, 14, 15, 16, 17),
                             dst_attr: str = "bottleneck",
                             module_attr: str = "text_cross",
                             dst_indices: Optional[Tuple[int, ...]] = None
                             ) -> list[Dict[str, str]]:
    """Initialise ``text_cross`` modules from official attn2.

    ``dst_indices`` selects the actual block indices inside ``dst_attr``.
    Without it, every block with the module is initialised in order (old
    behaviour).  For mid/late-layer mounting, pass the real indices so
    ``src_blocks[k]`` maps to the correct destination block, not to the
    first N blocks.
    """
    getter = _wan_getter(ckpt_dir)
    dst_blocks = getattr(model, dst_attr)
    if dst_indices is None:
        dst_indices = tuple(range(len(dst_blocks)))
    reports = []
    for k, i in enumerate(dst_indices):
        blk = dst_blocks[int(i)]
        mod = getattr(blk, module_attr, None)
        if mod is None:
            raise RuntimeError(
                f"{dst_attr}[{i}] has no {module_attr}; dst_indices/src mapping "
                "must point at mounted blocks only")
        src = int(src_blocks[k % len(src_blocks)])
        reports.append(mod.load_from_wan_attn2(getter, f"blocks.{src}.attn2"))
    return reports


# ===========================================================================
# R2-G6 新增：opt-in 联合算子（J-22 / OP_135 / OP_138 / OP_140）
# 本段全部为新增独立类/函数；上文默认路径一行未改。这些类默认不被任何生产
# 调用点引用，因此不进图、不进 state_dict、不影响老 ckpt 的 strict 加载。
# ===========================================================================

class VersionedKVCache:
    """OP_135 版本化 KV 缓存（opt-in；普通 dict，非 Parameter/buffer）。

    命中需同时满足：
      1) token 未变：data_ptr + _version + shape + dtype + device；
      2) 权重未变：K/V 的 weight/bias 逐一做同样签名；
      3) 版本匹配：调用方 model_version 与缓存键一致；
      4) CFG 隔离：cond / uncond 两本独立账本，绝不互查。
    optimizer 原地更新参数或 token 后 _version 自增 -> 自动失效。
    """

    _TAGS = ("cond", "uncond")

    def __init__(self, max_entries: int = 8):
        self.max_entries = int(max_entries)
        self._books = {t: {} for t in self._TAGS}
        self.stats = {"hit": 0, "miss": 0, "reject": 0, "compute": 0}

    @staticmethod
    def _sig(t):
        return (t.data_ptr(), int(t._version), tuple(t.shape),
                str(t.dtype), str(t.device))

    def _key(self, tokens, weights, model_version):
        return (self._sig(tokens),
                tuple(self._sig(w) for w in weights if w is not None),
                int(model_version))

    def get_or_compute(self, proj_k, proj_v, tokens, cfg_tag="cond",
                       model_version=1):
        if cfg_tag not in self._TAGS:
            raise ValueError(f"cfg_tag must be one of {self._TAGS}, got {cfg_tag!r}")
        book = self._books[cfg_tag]
        key = self._key(
            tokens,
            (proj_k.weight, getattr(proj_k, "bias", None),
             proj_v.weight, getattr(proj_v, "bias", None)),
            model_version)
        hit = book.get(key)
        if hit is not None:
            ck, cv, frozen = hit
            if frozen == key:
                self.stats["hit"] += 1
                # 缓存体只存 detach 值，绝不跨 step 复用 autograd 图。
                # 训练态（grad 开启且 token/权重需梯度）时用直通估计重算一次：
                # 前向仍取缓存值，反向梯度走本次新投影，避免二次 backward 报错、
                # 也避免“命中后 K/V 参数永久无梯度”。推理态真正省去投影。
                need_grad = (torch.is_grad_enabled()
                             and (tokens.requires_grad
                                  or proj_k.weight.requires_grad
                                  or proj_v.weight.requires_grad))
                if need_grad:
                    k = proj_k(tokens)
                    v = proj_v(tokens)
                    return (ck + (k - k.detach()),
                            cv + (v - v.detach()), True)
                return ck, cv, True
            self.stats["reject"] += 1
            book.pop(key, None)
        k = proj_k(tokens)
        v = proj_v(tokens)
        if len(book) >= self.max_entries:
            book.clear()
        book[key] = (k.detach(), v.detach(), key)
        self.stats["miss"] += 1
        self.stats["compute"] += 1
        return k, v, False

    def clear(self):
        for b in self._books.values():
            b.clear()
        self.stats.update(hit=0, miss=0, reject=0, compute=0)

    def snapshot(self):
        return {t: len(b) for t, b in self._books.items()}


class TextCrossAttentionCached(TextCrossAttention):
    """OP_135 opt-in：默认 TextCrossAttention 外包一层版本化 KV 缓存。

    缓存只作用于 per-token 的 K/V 投影；注意力本体、σ 门控、零初始化语义、
    state_dict key 全部与默认类一致（继承）。未显式实例化本类时完全不生效。

    回滚：直接改回 ``TextCrossAttention``；或 ``kv_cache=None`` 不共享缓存。
    """

    def __init__(self, *args, cfg_tag="cond", model_version=1,
                 kv_cache=None, **kwargs):
        super().__init__(*args, **kwargs)
        if str(cfg_tag) not in VersionedKVCache._TAGS:
            raise ValueError(f"cfg_tag must be one of {VersionedKVCache._TAGS}")
        self.cfg_tag = str(cfg_tag)
        self.model_version = int(model_version)
        # 普通属性：不进 state_dict，不影响 strict 加载 / ckpt key。
        self.kv_cache = kv_cache if kv_cache is not None else VersionedKVCache()
        self.last_cache_hit = None

    def forward(self, x, text_tokens, text_mask=None, sigma=None,
                text_kv=None, text_valid=None, cfg_tag=None):
        if text_kv is not None or text_tokens is None:
            self.last_cache_hit = None
            return super().forward(x, text_tokens, text_mask, sigma,
                                   text_kv, text_valid)
        tt = text_tokens
        # 与默认 forward 同一条噪声感知缩放公式（默认类一行未改）。
        if self.text_scale_alpha > 0 and sigma is not None:
            _sig = sigma_to_batch(sigma, x).reshape(x.shape[0], 1, 1).to(dtype=x.dtype)
            tt = tt * (1.0 + self.text_scale_alpha * _sig)
        k_flat, v_flat, hit = self.kv_cache.get_or_compute(
            self.k, self.v, tt, cfg_tag or self.cfg_tag, self.model_version)
        self.last_cache_hit = hit
        return super().forward(x, None, text_mask, sigma,
                               (k_flat, v_flat), text_valid)


def sigma_gradient_coverage(sigma, lo: float = 0.78, hi: float = 0.98,
                            batch: Optional[int] = None,
                            device: Optional[torch.device] = None,
                            dtype: Optional[torch.dtype] = None):
    """OP_138 审计辅助（不改变 SigmaSlidingAdapter 默认行为）。

    返回 (active, coverage)：active[B] 为 g(σ)>0 的样本（即 σ>σ_lo 的分支），
    coverage 为其比例张量。注意有效梯度还受 residual_gate 控制：默认
    residual_gate=0 时即便 active 为真，分支梯度在 gate 打开前仍为零。
    """
    if batch is None and torch.is_tensor(sigma):
        batch = int(sigma.numel()) if sigma.ndim <= 1 else int(sigma.shape[0])
    g = sigma_gate(sigma, ref=None, lo=lo, hi=hi, batch=batch,
                   dtype=dtype or torch.float32, device=device)
    active = (g.reshape(-1) > 0)
    return active, active.to(torch.float32).mean()


class StructuredSemanticCrossCondition(nn.Module):
    """J-22 opt-in：结构化语义交叉条件。

    C_sem = Compile(E, A, S, X, M)：四个字段槽（ENTITY/APPEARANCE/SPATIAL/
    ACTION）与 X 的全局摘要**只池化一次、只投影一次**，得到共享条件 C_sem；
    字段类型嵌入零初始化且逐字段独立， ENTITY 与 ACTION 不会混成同一个向量。
    G_S, G_R = Route(C_sem, σ, γ)：同一份条件 + σ + 可信度 γ 产出两条链门控。
    Y = X + G_S·Φ_S(C_sem) + G_R·Φ_R(C_sem)。

    ``inject=False`` -> 严格恒等（不建图、不池化、不投影）。
    回滚：不实例化本类即可（默认路径完全不引用）。
    """

    FIELD_ORDER = ("ENTITY", "APPEARANCE", "SPATIAL", "ACTION")

    def __init__(self, dim: int = 3072, field_dim: Optional[int] = None,
                 c_dim: int = 128, hidden: int = 64, inject: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.field_dim = int(field_dim or dim)
        self.c_dim = int(c_dim)
        self.inject = bool(inject)
        # 零初始化 -> 起步时字段只靠内容区分，类型嵌入不扰动；训练后可分辨。
        self.field_type = nn.Parameter(torch.zeros(4, self.field_dim))
        self.compile_proj = nn.Sequential(
            nn.Linear(self.field_dim * 4 + self.dim, self.c_dim), nn.SiLU())
        self.route = nn.Sequential(
            nn.Linear(self.c_dim + 2, hidden), nn.SiLU(),
            nn.Linear(hidden, 2))
        nn.init.zeros_(self.route[-1].weight)
        nn.init.zeros_(self.route[-1].bias)
        self.phi_s = nn.Linear(self.c_dim, dim)
        self.phi_r = nn.Linear(self.c_dim, dim)
        for p in (self.phi_s, self.phi_r):
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)
        # 审计读数：默认不参与 forward 图外语义，仅供 opt-in 测试。
        self.compile_calls = 0
        self.last_c_sem = None
        self.last_route = None

    def forward(self, field_tokens: torch.Tensor, x: torch.Tensor,
                field_mask: Optional[torch.Tensor] = None,
                sigma: Optional[torch.Tensor] = None,
                gamma: Optional[torch.Tensor] = None,
                inject: Optional[bool] = None) -> torch.Tensor:
        if inject is None:
            inject = self.inject
        if not inject:
            return x
        B, N, C = x.shape
        F, K, D = field_tokens.shape[1:]
        if F != 4 or D != self.field_dim:
            raise ValueError(f"field_tokens shape {tuple(field_tokens.shape)} "
                             f"!= [B,4,K,{self.field_dim}]")
        self.compile_calls += 1
        typed = field_tokens + self.field_type.to(
            dtype=field_tokens.dtype).view(1, 4, 1, self.field_dim)
        pooled = []
        for f in range(4):
            m = None if field_mask is None else field_mask[:, f, :]
            pooled.append(_g8_masked_mean(typed[:, f, :, :], m, x))
        compile_in = torch.cat(pooled + [x.mean(dim=1)], dim=-1)
        c = self.compile_proj(compile_in).to(dtype=x.dtype)   # 共享条件：一次投影
        s = sigma_to_batch(sigma, x)                          # [B,1] fp32
        gam = torch.ones_like(s) if gamma is None else sigma_to_batch(gamma, x)
        route_in = torch.cat([c, s.to(dtype=c.dtype), gam.to(dtype=c.dtype)], dim=-1)
        gs, gr = self.route(route_in).chunk(2, dim=-1)
        gs = torch.tanh(gs).to(dtype=x.dtype).reshape(B, 1, 1)
        gr = torch.tanh(gr).to(dtype=x.dtype).reshape(B, 1, 1)
        self.last_c_sem = c.detach()
        self.last_route = (gs.detach(), gr.detach())
        return x + gs * self.phi_s(c).unsqueeze(1) + gr * self.phi_r(c).unsqueeze(1)


class HierarchicalTierContextTokens(nn.Module):
    """OP_140 opt-in：四级层级语义 Scene -> Actor -> Part -> Pixel。

    细粒度层通过零初始化投影 + 零门控继承上一级约束；默认残差门控=0 -> 严格
    恒等（z 不变）。与既有 TierContextTokens 完全独立，不修改其默认行为。

    回滚：不实例化本类即可；或构造 inherit=False（退化为扁平四级 token）。
    """

    LEVELS = ("scene", "actor", "part", "pixel")

    def __init__(self, dim: int = 3072, rank: int = 128, heads: int = 8,
                 inherit: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.inherit = bool(inherit)
        self.tokens = nn.Parameter(torch.zeros(4, dim))
        nn.init.normal_(self.tokens, std=0.02)
        self.read = _LowRankTokenCross(dim, rank, heads)
        self.write = _LowRankTokenCross(dim, rank, heads)
        self.inherit_proj = nn.ModuleList([nn.Linear(dim, dim, bias=False)
                                           for _ in range(3)])
        for p in self.inherit_proj:
            nn.init.zeros_(p.weight)
        self.inherit_gate = nn.Parameter(torch.zeros(()))
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor, inherit: Optional[bool] = None):
        B = z.shape[0]
        base = self.tokens.unsqueeze(0).expand(B, -1, -1).to(z.dtype)
        use_inherit = self.inherit if inherit is None else bool(inherit)
        if use_inherit:
            levels = [base[:, 0:1]]
            for i in range(1, 4):
                upper = levels[i - 1] + self.inherit_gate.to(z.dtype) * \
                    self.inherit_proj[i - 1](levels[i - 1])
                levels.append(base[:, i:i + 1] + (upper - levels[i - 1]))
            tok = torch.cat(levels, dim=1)
        else:
            tok = base
        g = self.residual_gate.to(z.dtype)
        tok = tok + g * self.read(tok, z)
        z2 = z + g * self.write(z, tok)
        return z2, tok


__all__ = [
    "LowRankLinear",
    "sigma_to_batch",
    "sigma_gate",
    "WanTextProjection",
    "TextCrossAttention",
    "AdaLNZeroText",
    "BottleneckGlobalMLP",
    "SigmaSlidingAdapter",
    "TierContextTokens",
    "CoarseX0Head",
    "WanTensorGetter",
    "init_text_cross_from_wan",
    # R2-G6 opt-in
    "VersionedKVCache",
    "TextCrossAttentionCached",
    "sigma_gradient_coverage",
    "StructuredSemanticCrossCondition",
    "HierarchicalTierContextTokens",
]
