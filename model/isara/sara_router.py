"""SARA-lite：文本条件显著性 + OR pair-routing。

官方 SARA（arXiv 2605.07800）Stage1 需要 V-JEPA/SAM3.1/Qwen3-VL 对齐器；
本模块只用现有 pooled 文本 embedding，是从设计哲学出发的轻量近似，
不是官方代码复现。路由权重必须用未归一化特征计算。
"""
from __future__ import annotations

import torch


def saliency(text_align: torch.nn.Module, raw_stu: torch.Tensor,
             raw_tea: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
    """返回 per-token w∈[0,1]；aligner 只更新自身，不回传学生主干。"""
    # 权重本身是 bf16（模型 dtype），输入必须匹配权重 dtype；
    # 后续显著性比较再统一升 fp32，避免 F.linear 的 float != BFloat16。
    _p = next(text_align.parameters())
    tv = text_align(text_emb.to(dtype=_p.dtype))
    tv = tv.float() / (tv.shape[-1] ** 0.5)
    s = (raw_stu.detach().float() * tv[:, None, :]).sum(dim=-1).sigmoid()
    t = (raw_tea.detach().float() * tv[:, None, :]).sum(dim=-1).sigmoid()
    return 0.5 * (s + t)


def or_pair_weights(w: torch.Tensor) -> torch.Tensor:
    """W_ij = w_i + w_j - w_i*w_j（OR routing）。"""
    return w[:, :, None] + w[:, None, :] - w[:, :, None] * w[:, None, :]
