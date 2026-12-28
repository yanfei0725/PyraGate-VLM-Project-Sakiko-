# -*- coding: utf-8 -*-
"""Cross-X1-Cond：在 X1 之上叠加「条件感知投影」（D 项，单变量增量，可回滚）。

12-26 Cross 蓝图「条件感知独立投影」的最小忠实实现：
  - 文本 context 的全局语义摘要 s = mean(context) in R^d；
  - 由 s 经低秩 MLP 生成逐通道的 V 增益门控 m = 1 + tanh(gate) * W2(silu(W1 s))，
    乘到 V 侧投影输出上，实现「按 prompt 语义动态调制文本值注入」；
  - gate 为 FP32 标量、初值 0 -> step-0 严格等价于 X1（逐位透传、可回滚）；
  - 仅 ~ d*rank + rank*d = 2*3072*64 ≈ 0.39M 参/层。
对标 Comp-Attn(ICML26) SCI+LAM / DiT-ST 的条件感知思想，但不改 X1 的独立 SVD 结构。
"""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from cross_x1 import CrossX1


class CrossX1Cond(nn.Module):
    def __init__(self, x1: CrossX1, rank=64, dtype=torch.float32):
        super().__init__()
        self.x1 = x1
        d = 3072
        self.w1 = nn.Linear(d, rank, bias=False).to(x1.Vs_q.device, dtype)
        self.w2 = nn.Linear(rank, d, bias=False).to(x1.Vs_q.device, dtype)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.zeros_(self.w2.weight)   # step-0 m=1
        self.gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=x1.Vs_q.device),
                                 requires_grad=False)
        self.impl = "cross_x1_cond"

    def param_count(self):
        return sum(p.numel() for n, p in self.named_parameters()
                   if not n.startswith("x1.") and p.numel() > 1)

    def forward(self, x, context, context_img_len=None, transformer_options=None, **kwargs):
        b, s, d = x.shape
        m = context.shape[1]
        q = self.x1.norm_q((x @ self.x1.Vs_q) @ self.x1.A_q + self.x1.b_q).view(b, s, self.x1.nh, self.x1.hd).transpose(1, 2)
        k = self.x1.norm_k((context @ self.x1.Vs_k) @ self.x1.A_k + self.x1.b_k).view(b, m, self.x1.nh, self.x1.hd).transpose(1, 2)
        v = ((context @ self.x1.Vs_v) @ self.x1.A_v + self.x1.b_v).view(b, m, self.x1.nh, self.x1.hd)
        g = float(self.gate.item())
        if g != 0.0 or self.training:
            cs = context.mean(dim=1).to(self.w1.weight.dtype)             # [B,d]
            mod = torch.tanh(self.w2(F.silu(self.w1(cs))))                # [B,d]
            v = v * (1.0 + g * mod.to(v.dtype)).view(b, 1, self.x1.nh, self.x1.hd)
        v = v.transpose(1, 2)
        with sdpa_kernel(SDPBackend.MATH):
            y = F.scaled_dot_product_attention(q, k, v)
        return self.x1.o(y.transpose(1, 2).contiguous().view(b, s, d))
