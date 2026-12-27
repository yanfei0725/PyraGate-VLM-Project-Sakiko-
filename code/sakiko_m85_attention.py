"""自研 M85 注意力模块（面向 ComfyUI WanAttentionBlock，签名逐位兼容）。

覆盖范围: 30 层 × (self_attn + cross_attn) = 60 模块, 2.266B 参数
(= 教师 2.3569B 非 FFN 主干的 96%)。

自研四要素 (计算图不含教师 WanSelfAttention / WanT2VCrossAttention / optimized_attention):
  - SakikoRMSNorm: 对齐 F.rms_norm(x, (dim,), weight, eps)
  - _apply_rope1:  自研 RoPE 复数旋转 (数学函数, 对齐 comfy _apply_rope1)
  - _sdpa:         自研 scaled dot-product attention (SDPA MATH / flash 可选)
  - q/k/v/o:       自研 Linear, 权重从 M85 热启

装回口径: 直接替换 blk.self_attn / blk.cross_attn, 教师 block forward 调:
  self.self_attn(modulate(x, self.norm1, e[0], e[1]), freqs, transformer_options=...)
  self.cross_attn(self.norm3(x), context, context_img_len=..., transformer_options=...)
故签名必须兼容 (x, freqs, transformer_options={}) 与 (x, context, transformer_options={}, **kwargs)。

诚实边界: 本模块第一步是「自研类接管计算图 + 权重热启逐位等价」(teacher-free,
无教师注意力类参与前向), 尚未让自研结构脱离教师原值; 与 FFN 替换同纪律,
先证等价+真图继承, 再谈结构接管。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


class SakikoRMSNorm(nn.Module):
    """自研 RMSNorm, 逐位对齐 ComfyUI operations.RMSNorm (F.rms_norm)。"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x):
        return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)


def _apply_rope1(x, freqs_cis):
    """自研 RoPE, 逐位对齐 comfy.ldm.flux.math._apply_rope1。"""
    x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    if x_.shape[2] != 1 and freqs_cis.shape[2] != 1 and x_.shape[2] != freqs_cis.shape[2]:
        freqs_cis = freqs_cis[:, :, :x_.shape[2]]
    x_out = freqs_cis[..., 0] * x_[..., 0]
    x_out.addcmul_(freqs_cis[..., 1], x_[..., 1])
    return x_out.reshape(*x.shape).type_as(x)


class SakikoM85SelfAttention(nn.Module):
    """自研 self-attention, 前向逐位对齐 ComfyUI WanSelfAttention。"""
    def __init__(self, dim=3072, num_heads=24, eps=1e-6, impl="sdpa"):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.eps, self.impl = float(eps), str(impl)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = SakikoRMSNorm(dim, eps=eps)
        self.norm_k = SakikoRMSNorm(dim, eps=eps)

    @classmethod
    def from_teacher(cls, t_attn, impl="sdpa"):
        is_qk = not isinstance(t_attn.norm_q, nn.Identity)
        m = cls(dim=t_attn.dim, num_heads=t_attn.num_heads,
                eps=getattr(t_attn, "eps", 1e-6), impl=impl)
        with torch.no_grad():
            for attr in ("q", "k", "v", "o"):
                getattr(m, attr).weight.copy_(getattr(t_attn, attr).weight)
                getattr(m, attr).bias.copy_(getattr(t_attn, attr).bias)
            if is_qk:
                m.norm_q.weight.copy_(t_attn.norm_q.weight)
                m.norm_k.weight.copy_(t_attn.norm_k.weight)
            else:
                m.norm_q = nn.Identity()
                m.norm_k = nn.Identity()
        return m

    def _attn(self, q, k, v):
        """q/k/v: [B,S,C]; 返回 [B,S,C]。自研 SDPA 核。"""
        b, s, _ = q.shape
        nh, d = self.num_heads, self.head_dim
        qh = q.view(b, s, nh, d).transpose(1, 2)
        kh = k.view(b, k.shape[1], nh, d).transpose(1, 2)
        vh = v.view(b, v.shape[1], nh, d).transpose(1, 2)
        if self.impl == "flash":
            from flash_attn import flash_attn_func
            out = flash_attn_func(qh.transpose(1, 2), kh.transpose(1, 2), vh.transpose(1, 2))
            return out.reshape(b, s, -1)
        if self.impl == "math":
            with sdpa_kernel(SDPBackend.MATH):
                out = F.scaled_dot_product_attention(qh, kh, vh)
            return out.transpose(1, 2).reshape(b, s, -1)
        # impl="sdpa": 逐位复刻 ComfyUI 默认 attention_pytorch + comfy.ops.scaled_dot_product_attention
        # (AMD SDPA_BACKEND_PRIORITY = FLASH→CUDNN→EFFICIENT→MATH, set_priority=True)
        if qh.nelement() < 1024 * 128:
            out = F.scaled_dot_product_attention(qh, kh, vh, dropout_p=0.0, is_causal=False)
        else:
            priority = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                        SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
            with sdpa_kernel(priority, set_priority=True):
                out = F.scaled_dot_product_attention(qh, kh, vh, dropout_p=0.0, is_causal=False)
        return out.transpose(1, 2).reshape(b, s, -1)

    def forward(self, x, freqs, transformer_options={}):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = _apply_rope1(self.norm_q(self.q(x)).view(b, s, n, d), freqs)
        k = _apply_rope1(self.norm_k(self.k(x)).view(b, s, n, d), freqs)
        v = self.v(x)
        out = self._attn(q.reshape(b, s, n * d), k.reshape(b, s, n * d), v.reshape(b, s, n * d))
        return self.o(out)


class SakikoM85CrossAttention(SakikoM85SelfAttention):
    """自研 cross-attention, 前向逐位对齐 ComfyUI WanT2VCrossAttention。"""
    def forward(self, x, context, transformer_options={}, **kwargs):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        c = context.shape[1]
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(context))
        v = self.v(context)
        return self.o(self._attn(q, k, v))
