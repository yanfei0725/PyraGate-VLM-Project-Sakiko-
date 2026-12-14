"""S 链离散结构状态：置换摘要 + S=(S_id,S_rel,S_mem) 三分（文档第13轮 §3.1）。

- 块级摘要 A_b^S=(P_b, A_b, B_b)：P 是离散置换（封闭组合），A/B 是连续仿射。
- 组合规则：P_21=P_2∘P_1，A_21=A_2 A_1，B_21=A_2 B_1+B_2（文档 §261）。
- 关系状态 S_rel 不强制对称（文档 §409："主体持有物体"≠"物体属于主体"）。

工程约束：
- 置换用可微 soft permutation（Sinkhorn）表示，组合用张量 batch matmul，
  避免逐元素 Python 循环与 .item()；
- 硬置换用于诊断/离散拓扑，训练走 soft 保持梯度；
- 默认恒等置换初始化，未训练时不扰动结构流。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import LayerNormFP32, sanitize


def perm_compose(p2: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
    """置换组合 P2∘P1 = p2 @ p1（batch matmul）。p: [B,K,K]。"""
    return torch.matmul(p2, p1)


def sinkhornperm(logits: torch.Tensor, iters: int = 4, tau: float = 0.5) -> torch.Tensor:
    """从 logits [B,K,K] 得双随机（soft permutation）矩阵，行列各归一。"""
    p = torch.softmax(logits / tau, dim=-1)
    for _ in range(iters):
        p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-8)   # 列归一
        p = p / p.sum(dim=2, keepdim=True).clamp_min(1e-8)   # 行归一
    return p


def structure_summary_compose(s2, s1):
    """组合两个 S 链块摘要 (P,A,B)。A/B 走仿射组合，P 走置换组合。"""
    p2, a2, b2 = s2
    p1, a1, b1 = s1
    return (perm_compose(p2, p1), a2 * a1, a2 * b1 + b2)


class DiscreteStructureState(nn.Module):
    """单层 S 链离散结构状态更新：产出 (P,A,B) 摘要 + S 三分视图。

    输入当前结构特征 u [B,F,N,d] 与上一步 S 三分，输出：
      - 本层摘要 (P,A,B) 供块边界提交
      - S_id/S_rel/S_mem 更新（无对称性强制）
    """

    def __init__(self, cfg, k: int = 8):
        super().__init__()
        d, ds = cfg.hidden_dim, cfg.state_dim
        self.d, self.ds, self.k = d, ds, k
        self.norm = RMS = LayerNormFP32(d)
        # 置换 logits：从 id 状态生成 [B,K,K]
        self.to_perm = nn.Linear(ds, k * k, bias=False)
        # 三分状态投影
        self.to_id = nn.Linear(d, ds, bias=False)
        self.to_rel = nn.Linear(d, ds, bias=False)   # 非对称关系，不约束对称
        self.to_mem = nn.Linear(d, ds, bias=False)
        # 摘要仿射系数（分组对角）
        self.to_ab = nn.Linear(d, 2 * ds, bias=False)
        self.gain = nn.Parameter(torch.zeros(1))     # 恒等初始化

    def forward(self, u, s_id, s_rel, s_mem):
        b, f, n, _ = u.shape
        u = self.norm(u)
        pooled = u.mean(dim=(1, 2))                  # [B,d]
        g = torch.tanh(self.gain)
        # 置换：恒等 + 有界扰动
        eye = torch.eye(self.k, device=u.device, dtype=u.dtype).unsqueeze(0)
        plogits = self.to_perm(s_id).view(b, self.k, self.k)
        P = eye + g * (sinkhornperm(plogits) - eye)
        # 三分状态（非对称 rel）
        nid = s_id + g * torch.tanh(self.to_id(pooled))
        nrel = s_rel + g * torch.tanh(self.to_rel(pooled))
        nmem = s_mem + g * torch.tanh(self.to_mem(pooled))
        # 仿射摘要 A/B（分组对角）
        ab = self.to_ab(pooled)
        a = 1.0 + g * torch.tanh(ab[..., :self.ds])
        bb = g * torch.tanh(ab[..., self.ds:])
        return (P, a, bb), nid, nrel, nmem


def empty_structure_state(b: int, ds: int, device, dtype):
    z = torch.zeros(b, ds, device=device, dtype=dtype)
    return z, z.clone(), z.clone()
