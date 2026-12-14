"""状态条件共享算子基：Y=Σα_k(S,R) O_k(X)（第13轮 §868，R13-22）。

文档硬约束：不是 MoE —— 没有大量专家、路由网络和独立专家参数；
算子基是共享、可联合训练的计算基元，α_k 由压缩状态 S/R 决定。
实现：K 个共享低秩算子 O_k（同一批参数族），α_k 由 [S;R] 预测并 softmax，
输出是基算子的加权和，不物化动态大权重。
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import LayerNormFP32, sanitize


def _env_on(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() not in {"0", "false", "no", "off"}


class SharedOperatorBasis(nn.Module):
    """状态条件共享算子基，Y = Σ_k α_k(S,R) · O_k(X)。

    执行路径（2026-12-12 修复 + 融合）：
      * fused（默认）：先把 per-batch 的 α 收缩进 op_up 得到 [B,r,d]，
        再一次 einsum 得输出。严格等于显式 per-batch 数学参考（实测 maxdiff=0.0），
        并且不再物化 [B,F,N,K,d] 中间张量（满宽 b4a1 下约 893MB/层）。
      * legacy（PYRAGATE_NG_OPBASIS_LEGACY=1）：旧的双 einsum 路径，
        仅作 A/B 对照。**旧路径有 batch 对齐 bug**：
        einsum("...kd,bk->...d") 的输出没有 b，PyTorch 把 α 的 batch 维当收缩维求和，
        导致所有样本的 α 被加成一个全局共享权重，per-sample 状态条件失效。
        实测 old[b,n] = ops[b,n,k=0] + ops[b,n,k=1]（α 为 per-b one-hot）。
        因此 legacy 只用于复现旧结果，不得作为默认训练路径。
    """

    def __init__(self, cfg, k: int = 4, rank_ratio: float = 0.125):
        super().__init__()
        d, ds = cfg.hidden_dim, cfg.state_dim
        self.on = bool(getattr(cfg, "operator_basis_on", True))
        self.k, self.r = k, max(8, int(d * rank_ratio))
        self.legacy = _env_on("PYRAGATE_NG_OPBASIS_LEGACY", False)
        self.exec_path = "legacy_buggy" if self.legacy else "fused_per_batch"
        self.norm = LayerNormFP32(d)
        # 共享算子基：K 个低秩投影，但共享一个 down，避免 K 套独立参数
        self.down = nn.Linear(d, self.r, bias=False)
        self.op_up = nn.Parameter(torch.randn(k, self.r, d) * (self.r ** -0.5))
        # 状态 → 算子权重
        self.to_alpha = nn.Linear(2 * ds, k)
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, s_sum: torch.Tensor, r_sum: torch.Tensor) -> torch.Tensor:
        if not self.on:
            return torch.zeros_like(x)
        b = x.shape[0]
        u = self.down(self.norm(x))                       # [B,F,N,r]
        alpha = torch.softmax(self.to_alpha(torch.cat([s_sum, r_sum], -1)), -1)  # [B,K]
        if self.legacy:
            # 旧路径（仅对照）：batch 维被错误收缩，且物化 [B,F,N,K,d]
            ops = torch.einsum("...r,krd->...kd", u, self.op_up)
            y = torch.einsum("...kd,bk->...d", ops, alpha)
        else:
            # 修复 + 融合：α 严格按 batch 作用；w_eff 仅 [B,r,d]（约 1.3MB 满宽）
            w_eff = torch.einsum("bk,krd->brd", alpha, self.op_up)
            y = torch.einsum("b...r,brd->b...d", u, w_eff)
        return sanitize(torch.tanh(self.gain) * y)
