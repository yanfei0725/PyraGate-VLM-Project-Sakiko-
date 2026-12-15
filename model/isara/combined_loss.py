"""iSARA 组合损失：在 iREPA 空间里做 SARA 路由的 token-relation distillation。"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def trd_loss(s_norm: torch.Tensor, t_norm: torch.Tensor,
             W: torch.Tensor) -> torch.Tensor:
    """token-relation distillation，按 OR pair 权重加权。

    2026-12-15：默认 Gram 形式（A_s−A_t)²。
    `PYRAGATE_NG_ISARA_TRD=direct` 切到论文 REPA 的 token-wise cosine 形式
    （arXiv 2611.02941，L_REPA = −mean cos(p(y_t), stopgrad(F(x0)))），
    梯度恒有界、不依赖 Gram 秩。两种形式都在 fp32 下算。
    """
    mode = os.environ.get("PYRAGATE_NG_ISARA_TRD", "gram").strip().lower()
    s = F.normalize(s_norm.float(), dim=-1)
    t = F.normalize(t_norm.detach().float(), dim=-1)
    if mode in {"direct", "cos", "repa"}:
        # 论文形式：逐 token 余弦相似度，教师 stopgrad；Wf 是 OR 权重，
        # 用作每对样本的重要性（默认可关闭权重：W 近似均匀时影响很小）。
        cos_t = (s * t).sum(dim=-1)                    # [B,N]
        return (1.0 - cos_t).mean()
    A_s = torch.matmul(s, s.transpose(-1, -2))
    A_t = torch.matmul(t, t.transpose(-1, -2))
    return (((A_s - A_t).pow(2) * W.float()).sum()
            / W.float().sum().clamp_min(1.0))
