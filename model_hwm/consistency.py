#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HWM 一致性约束与局部修复（GPT HWM 指导 §3/§4）。

四类世界损失：
  L_world = λ1 L_identity + λ2 L_geometry + λ3 L_motion + λ4 L_interaction

可靠性门控（硬红线）：只对可靠监督的对象/帧计算。不可靠伪标签既不计入
loss 分子也不计入分母（用 mask 加权 mean），绝不把不确定标签当真值。

局部修复：
  E_t = Ŝ_t - S_t^pred          （预测状态 vs 生成视频反提取状态）
  M_t = Select(E_t, C_t)        （固定阈值 + 对象区域规则，无需训练调度网络）
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from world_state import FIELD_DIMS, field_slice


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim=None) -> torch.Tensor:
    """只对 mask=1 的位置求全均值（标量）；全 0 时返回 0（不制造假梯度）。

    mask 会按 x 的形状广播（如 [B,N] mask 对 [B,N,D] 的字段损失，
    先对字段维 D 取 mean 再与 mask 相乘）。dim 仅用于 interaction 的二维邻接。
    """
    m = mask.to(x.dtype)
    if dim is None:
        # 若 mask 维数少于 x（字段损失 [B,N,D] vs [B,N]），先把 x  fold 到 mask 形状
        if x.ndim > m.ndim:
            x = x.mean(dim=tuple(range(m.ndim, x.ndim)))
        while m.ndim < x.ndim:
            m = m.unsqueeze(-1)
        num = (x * m).sum()
        den = m.sum().clamp(min=1e-6)
    else:
        num = (x * m).sum(dim=dim)
        den = m.sum(dim=dim).clamp(min=1e-6)
    return num / den


class WorldConsistencyLoss:
    """四类约束，输入为预测状态/目标状态/可靠性 mask。无状态，可复用。"""

    def __init__(self, lam_identity: float = 1.0, lam_geometry: float = 1.0,
                 lam_motion: float = 0.5, lam_interaction: float = 0.5):
        self.lam = {
            "identity": float(lam_identity), "geometry": float(lam_geometry),
            "motion": float(lam_motion), "interaction": float(lam_interaction),
        }

    def __call__(self, pred: torch.Tensor, target: torch.Tensor,
                 reliable: torch.Tensor,
                 relations: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """pred/target: [B,N,STATE_DIM]；reliable: [B,N] 1=可靠监督。"""
        assert pred.shape == target.shape, "pred/target shape 必须一致"
        id_s, geom_s = field_slice("id"), field_slice("geom")
        vel_s, rel_s = field_slice("vel"), field_slice("rel")
        depth_s = field_slice("depth")

        # Identity：同一对象身份稳定（ID 嵌入余弦距离，越接近 1 越稳）
        pid, tid = pred[..., id_s], target[..., id_s]
        cos = F.cosine_similarity(pid, tid, dim=-1)
        l_id = _masked_mean(1.0 - cos, reliable)

        # Geometry：bbox/形状/深度合理（平滑 L1，含 D 深度）
        gpred = torch.cat([pred[..., geom_s], pred[..., depth_s]], dim=-1)
        gtarget = torch.cat([target[..., geom_s], target[..., depth_s]], dim=-1)
        l_geo = _masked_mean(F.smooth_l1_loss(gpred, gtarget, reduction="none").mean(-1), reliable)

        # Motion：速度连续（平滑 L1）
        l_mot = _masked_mean(
            F.smooth_l1_loss(pred[..., vel_s], target[..., vel_s], reduction="none").mean(-1),
            reliable)

        # Interaction：关系一致（邻接矩阵 BCE，只在可靠对象对上算）
        if relations is None:
            l_int = pred.new_zeros(())
        else:
            # 用关系字段向量余弦近似对象间关系一致性（无需真值邻接）
            pr, tr = pred[..., rel_s], target[..., rel_s]
            rcos = F.cosine_similarity(pr, tr, dim=-1)          # [B,N]
            # 对象级关系一致性：对每个可靠对象取余弦距离，再按可靠性全局归约
            rel_mask = reliable * relations.any(dim=-1).float()
            l_int = _masked_mean(1.0 - rcos, rel_mask)          # 标量

        parts = {"identity": l_id, "geometry": l_geo,
                 "motion": l_mot, "interaction": l_int}
        total = sum(self.lam[k] * v for k, v in parts.items())
        parts["total"] = total
        return parts


def local_repair_mask(pred_state: torch.Tensor, gen_state: torch.Tensor,
                      confidence: torch.Tensor, reliable: torch.Tensor,
                      err_thresh: float = 0.15, conf_thresh: float = 0.5,
                      top_k: Optional[int] = None) -> Dict[str, torch.Tensor]:
    """E_t = Ŝ_t - S_t^pred；M_t = Select(E_t, C_t)。

    - pred_state: 预测状态 S^pred [B,N,D]
    - gen_state : 生成视频反提取状态 Ŝ   [B,N,D]
    - confidence: 提取置信度 C_t        [B,N]
    - reliable  : 监督可靠性           [B,N]（不可靠对象不进修复掩码）
    返回 error 与 repair mask（1=需要修复的区域）。
    """
    err = (gen_state - pred_state).float().norm(dim=-1)      # [B,N]
    err = err / max(1, pred_state.shape[-1]) ** 0.5
    # Select：误差超阈值 + 置信度足够（低置信提取不可信，不据此修复）+ 可靠监督
    sel = (err > err_thresh) & (confidence > conf_thresh) & (reliable > 0.5)
    if top_k is not None:
        # 每样本最多修 top_k 个对象，避免大面积破坏正确区域
        k = min(top_k, sel.shape[-1])
        top = torch.topk((err * sel.float()), k=k, dim=-1).indices
        keep = torch.zeros_like(sel)
        keep.scatter_(-1, top, True)
        sel = sel & keep
    return {"error": err, "mask": sel.float(),
            "n_repair": float(sel.sum()), "frac_repair": float(sel.float().mean())}


__all__ = ["WorldConsistencyLoss", "local_repair_mask"]
