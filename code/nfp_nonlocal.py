# -*- coding: utf-8 -*-
"""NFP §15 非局部场算子：内容条件化低秩全局场模式耦合。

突破风险三（局部离散场无法表达任意两 token 内容关系）而不退化成 O(N^2) 注意力：
  - 维护 M 个共享全局场模式 Z in R^{M x c}（方案 §13「多个共享场状态、低维全局耦合模式」）；
  - token 由内容查询 q=Wq(u) 计算对 M 个模式的耦合权重 alpha=softmax(q K^T/sqrt(r)) in R^{N x M}；
  - 汇聚 Z = alpha^T v（内容加权的全局场状态）-> 模式间低秩混合 W_m -> 广播 u_nl = alpha Z'；
  - 等效核 K(i,j) = alpha_i^T W_m alpha_j，秩 <= M，任意两 token 通过共享模式间接交换
    内容相关信息，复杂度 O(N*M*(r+c)) 线性，不构造 N x N 矩阵，无 Q/K/V/Head/Softmax。
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankNonlocalField(nn.Module):
    def __init__(self, c=256, m=128, r=64, scale_init=0.1):
        super().__init__()
        self.c, self.m, self.r = c, m, r
        self.wq = nn.Linear(c, r, bias=False)
        self.wk = nn.Parameter(torch.randn(m, r) * (r ** -0.5))
        self.wv = nn.Linear(c, c, bias=False)
        self.mode_mix = nn.Linear(m, m, bias=False)
        self.wo = nn.Linear(c, c, bias=False)
        nn.init.eye_(self.mode_mix.weight)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, u):
        # u: [B,N,c]
        q = self.wq(u)                                        # [B,N,r]
        logits = torch.matmul(q, self.wk.t()) / (self.r ** 0.5)  # [B,N,m]
        alpha = F.softmax(logits, dim=-1)                     # [B,N,m]
        v = self.wv(u)                                        # [B,N,c]
        Z = torch.einsum("bnm,bnc->bmc", alpha, v)            # [B,m,c] 全局场状态
        Z = self.mode_mix(Z.transpose(1, 2)).transpose(1, 2)  # [B,m,c] 模式混合
        out = torch.einsum("bnm,bmc->bnc", alpha, Z)          # [B,N,c] 广播回 token
        return self.scale * self.wo(out)
