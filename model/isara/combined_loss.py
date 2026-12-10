"""iSARA 组合损失：在 iREPA 空间里做 SARA 路由的 token-relation distillation。"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def trd_loss(s_norm: torch.Tensor, t_norm: torch.Tensor,
             W: torch.Tensor) -> torch.Tensor:
    """token-relation distillation，按 OR pair 权重加权。"""
    s = F.normalize(s_norm, dim=-1)
    t = F.normalize(t_norm.detach(), dim=-1)
    A_s = torch.matmul(s, s.transpose(-1, -2))
    A_t = torch.matmul(t, t.transpose(-1, -2))
    return (((A_s - A_t).pow(2) * W).sum()
            / W.sum().clamp_min(1.0))
