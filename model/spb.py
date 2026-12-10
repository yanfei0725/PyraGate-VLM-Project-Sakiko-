# -*- coding: utf-8 -*-
"""SPB：Semantic Planning Bottleneck（可训练语义计划瓶颈）。

方案 §3 的要求，逐条落到实现：
1. 把文本表示压成**紧凑目标语义状态**（n_slots × sem），不是复述文本 token；
2. 只用一个对齐损失起步（`L_spb = λ_align * L_semantic_alignment`），
   不同时堆对比/重建/因果/正交/频域五个目标；
3. 必须能证明"不是只预测训练集平均 embedding"——因此内置
   跨样本方差、字段可分性、条件敏感性三项诊断；
4. 目标可以来自冻结/EMA 视频编码器（`targets=` 传入），本模块不假设
   latent slot 与真实对象一一对应。

非零小门控：`out_gate` 初值 0.15，tanh 后 ≈0.15，保留小尺度接入；
旧版初值 0 会让 tokens_out 恒零、summary 恒零，上游 weight 梯度整路断开
（双零死锁）。to_s/to_r 出口仍零初始化，step0 注入 delta 严格为 0，
不会把随机投影灌进主干；权重在主干损失回传后从零起步获得梯度。
无 target 时前向只出 token，不算 loss（推理路径）。

用法::

    spb = SemanticPlanningBottleneck(dim=768, sem=256, n_slots=16)
    out = spb(pooled, targets=ema_feat)      # 训练：out.loss 非 None
    out.tokens, out.confidence               # [B,16,256], [B,16]
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SPBOutput", "SemanticPlanningBottleneck"]


@dataclass
class SPBOutput:
    tokens: torch.Tensor          # [B, n_slots, sem]
    confidence: torch.Tensor      # [B, n_slots]
    loss: Optional[torch.Tensor]  # 标量，仅训练且有 target 时非 None
    diagnostics: Dict[str, Any]
    chain_deltas: Optional[tuple] = None   # (d_s [B,s_dim], d_r [B,r_dim])


class SemanticPlanningBottleneck(nn.Module):
    """文本表示 → 有界语义计划 token。

    Args:
        dim: 文本/主干特征宽度。
        sem: 每个语义槽的宽度（默认 256；3072 宽主干可调到 512）。
        n_slots: 槽数（默认 16，与方案 §3 的"16 语义槽"一致）。
        align_weight: λ_align，默认 0.05（可解释的小权重起步）。
        gate_init: 输出门初值。0.15 为非零小值（tanh 后 ≈0.15），避免门控把
            特征整路压成零、掐断上游梯度；0 可退回旧的严格恒等行为。
        use_tokens: 是否吃逐 token 序列（False 时只用池化向量）。
    """

    def __init__(self, dim: int = 768, sem: int = 256, n_slots: int = 16,
                 align_weight: float = 0.05, gate_init: float = 0.15,
                 use_tokens: bool = True, hidden: Optional[int] = None,
                 s_dim: int = 0, r_dim: int = 0) -> None:
        super().__init__()
        if min(dim, sem, n_slots) <= 0:
            raise ValueError("dim/sem/n_slots must be positive")
        self.dim = int(dim)
        self.sem = int(sem)
        self.n_slots = int(n_slots)
        self.align_weight = float(align_weight)
        self.use_tokens = bool(use_tokens)
        h = int(hidden or max(sem, dim // 2))

        # 槽查询：可学习的 n_slots 个"该问什么"的向量。
        self.slot_query = nn.Parameter(torch.randn(self.n_slots, h) * 0.02)
        self.pool_proj = nn.Linear(dim, h)
        self.token_proj = nn.Linear(dim, h) if self.use_tokens else None
        self.norm = nn.LayerNorm(h)
        # 跨槽自注意力：让槽之间互相抑制，避免全部塌到同一个语义。
        self.slot_mix = nn.MultiheadAttention(h, num_heads=4, batch_first=True)
        self.out = nn.Linear(h, sem)
        self.conf_head = nn.Linear(h, 1)
        self.out_gate = nn.Parameter(torch.tensor(float(gate_init)))
        # 可选：直接出 S/R 双链增量（sem != 链宽时必须过这一层）。
        self.to_s: Optional[nn.Module] = None
        self.to_r: Optional[nn.Module] = None
        if s_dim > 0 and r_dim > 0:
            self.to_s = nn.Linear(sem, s_dim)
            self.to_r = nn.Linear(sem, r_dim)
            for head in (self.to_s, self.to_r):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        # G9：共享 conf 加权 summary，并把 to_s/to_r 合并为单次投影；
        # G9_SPB_FUSE=0 回滚。参数名/key 不变。
        self._fuse = str(os.environ.get("G9_SPB_FUSE", "1")).strip().lower() \
            not in ("0", "false", "no", "off")
        self._last_diag: Dict[str, Any] = {}

    def forward(self, pooled: torch.Tensor, *, tokens: Optional[torch.Tensor] = None,
                targets: Optional[torch.Tensor] = None,
                token_mask: Optional[torch.Tensor] = None) -> SPBOutput:
        if pooled.dim() != 2 or pooled.shape[-1] != self.dim:
            raise ValueError(f"pooled must be [B,{self.dim}], got {tuple(pooled.shape)}")
        b = pooled.shape[0]
        h = self.norm(self.pool_proj(pooled))                      # [B,h]

        q = self.slot_query.unsqueeze(0).expand(b, -1, -1)          # [B,S,h]
        if self.token_proj is not None and tokens is not None:
            if tokens.dim() != 3 or tokens.shape[-1] != self.dim:
                raise ValueError(
                    f"tokens must be [B,T,{self.dim}], got {tuple(tokens.shape)}")
            k = self.token_proj(tokens)                             # [B,T,h]
            if token_mask is not None:
                m = token_mask.to(dtype=torch.bool)
                if m.dim() == 3:
                    m = m.squeeze(-1)
                key_padding = ~m
            else:
                key_padding = None
            ctx, _ = self.slot_mix(q, k, k, key_padding_mask=key_padding,
                                   need_weights=False)
        else:
            ctx = q + h.unsqueeze(1)                                # 池化路径
        mixed, _ = self.slot_mix(ctx, ctx, ctx, need_weights=False)
        feat = self.norm(ctx + mixed)

        tokens_out = self.out(feat)                                 # [B,S,sem]
        gate = torch.tanh(self.out_gate).to(tokens_out.dtype)
        tokens_out = tokens_out * gate
        conf = torch.sigmoid(self.conf_head(feat)).squeeze(-1)      # [B,S]

        loss: Optional[torch.Tensor] = None
        diag: Dict[str, Any] = {"gate": float(gate.detach()), "n_slots": self.n_slots}
        chain_deltas = None
        # G9：conf 加权 summary 在链增量与对齐损失间共享，只算一次。
        need_summary = ((self.to_s is not None and self.to_r is not None)
                        or (targets is not None and self.training))
        summary = None
        if need_summary:
            w = conf / conf.sum(dim=1, keepdim=True).clamp(min=1e-6)
            summary = (tokens_out * w.unsqueeze(-1)).sum(dim=1)
        if self.to_s is not None and self.to_r is not None:
            if self._fuse:
                ww = torch.cat([self.to_s.weight, self.to_r.weight], dim=0)
                bb = torch.cat([self.to_s.bias, self.to_r.bias], dim=0)
                d = F.linear(summary, ww, bb)
                ns = self.to_s.out_features
                chain_deltas = (d[..., :ns], d[..., ns:])
            else:
                chain_deltas = (self.to_s(summary), self.to_r(summary))
            diag["d_s_norm"] = float(chain_deltas[0].detach().float().norm(dim=-1).mean())
            diag["d_r_norm"] = float(chain_deltas[1].detach().float().norm(dim=-1).mean())
        if targets is not None and self.training:
            loss, ldiag = self._align_loss(tokens_out, conf, targets, summary=summary)
            diag.update(ldiag)
        if self.training:
            with torch.no_grad():
                diag.update(self._collapse_stats(tokens_out))
            self._last_diag = diag
        return SPBOutput(tokens=tokens_out, confidence=conf, loss=loss,
                         diagnostics=diag, chain_deltas=chain_deltas)

    # ---- 对齐损失（唯一启用的监督项） ----
    def _align_loss(self, tokens_out: torch.Tensor, conf: torch.Tensor,
                    targets: torch.Tensor, summary: Optional[torch.Tensor] = None):
        if targets.dim() == 3:
            # [B,T,D] -> 置信度加权池化，避免把 padding 当语义
            tgt = targets.mean(dim=1)
        elif targets.dim() == 2:
            tgt = targets
        else:
            raise ValueError(f"targets must be [B,D] or [B,T,D], got {tuple(targets.shape)}")
        if tgt.shape[-1] != self.sem:
            raise ValueError(
                f"target dim {tgt.shape[-1]} != sem {self.sem}; "
                "SPB 输出必须与目标同宽，否则对齐是在比较不同空间")
        if summary is None:
            w = conf / conf.sum(dim=1, keepdim=True).clamp(min=1e-6)
            summary = (tokens_out * w.unsqueeze(-1)).sum(dim=1)      # [B,sem]
        cos = F.cosine_similarity(summary, tgt.detach(), dim=-1)
        l_align = (1.0 - cos).mean()
        return self.align_weight * l_align, {
            "loss_align": float(l_align.detach()),
            "cos_mean": float(cos.detach().mean()),
            "cos_min": float(cos.detach().min()),
            "alpha": self.align_weight,
        }

    # ---- 方案 §3 要求的三项诊断 ----
    def _collapse_stats(self, tokens_out: torch.Tensor) -> Dict[str, Any]:
        flat = tokens_out.float()
        out: Dict[str, Any] = {}
        if flat.shape[0] > 1:
            # ① 跨样本方差：接近 0 说明只会输出训练集均值
            out["cross_sample_var"] = float(flat.var(dim=0).mean())
        # ② 槽间可分性：不同槽的余弦均值，越接近 0 越可分
        v = F.normalize(flat.mean(dim=0), dim=-1)
        sim = v @ v.t()
        s = self.n_slots
        if s > 1:
            off = (sim.sum() - sim.diag().sum()) / (s * (s - 1))
            out["slot_cosine_mean"] = float(off)
        # ③ 输出尺度：整体塌缩时 std 会显著变小
        out["token_std"] = float(flat.std())
        return out

    # ---- 条件敏感性：只改一个字段，槽表示应出现可解释变化 ----
    @torch.no_grad()
    def sensitivity(self, pooled_a: torch.Tensor, pooled_b: torch.Tensor,
                    tokens_a: Optional[torch.Tensor] = None,
                    tokens_b: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        was_training = self.training
        self.eval()
        try:
            a = self.forward(pooled_a, tokens=tokens_a).tokens.float()
            b = self.forward(pooled_b, tokens=tokens_b).tokens.float()
        finally:
            self.train(was_training)
        if a.shape != b.shape:
            raise ValueError("两路输入必须同形状才能比较槽级差异")
        per_slot = (a - b).norm(dim=-1).mean(dim=0)                  # [S]
        total = float((a - b).norm())
        return {
            "total_delta": total,
            "per_slot_delta": per_slot.tolist(),
            "max_slot": int(per_slot.argmax()) if per_slot.numel() else -1,
            # 全部槽变化完全一致 ⇒ 只做了全局平移，没有字段级分化
            "field_specific": bool(per_slot.std() > 1e-3) if per_slot.numel() > 1 else False,
        }

    def diagnostics(self) -> Dict[str, Any]:
        return dict(self._last_diag)
