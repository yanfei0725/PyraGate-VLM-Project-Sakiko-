#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HWM 离线自生成历史训练流程（GPT HWM 指导 §4/§6）。

闭环（离线，不推理时反复修复）：
  当前模型生成短视频 → World Encoder 提取生成视频对象状态 Ŝ
  → 与预测状态 S^pred 比较 → 一致性检查/局部修复掩码
  → 把偏差区域作为下一轮训练条件（正确区域保持，错误区域修复）
  → 更新历史状态，进入下一段

第一版：用 stub 生成器/提取器接口，纯 CPU 可跑通流程与数据流；
真实视频生成/视觉解析后续接入时只需替换 generate_fn / extract_fn。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch

from world_state import WorldState, encode_world_state


@dataclass
class HistoryStep:
    """一段自生成历史的记录。"""
    prompt: str
    gen_state: torch.Tensor        # [N, STATE_DIM] 生成视频反提取状态
    pred_state: torch.Tensor       # [N, STATE_DIM] 预测状态
    reliable: torch.Tensor         # [N] 监督可靠性
    repair_mask: Optional[torch.Tensor] = None
    meta: Dict[str, object] = field(default_factory=dict)


class SelfGeneratedHistory:
    """维护自生成历史状态队列，产出下一轮训练条件。"""

    def __init__(self, max_history: int = 8):
        self.max_history = int(max_history)
        self.steps: List[HistoryStep] = []

    def push(self, step: HistoryStep) -> None:
        self.steps.append(step)
        if len(self.steps) > self.max_history:
            self.steps = self.steps[-self.max_history:]

    def latest_pred(self) -> Optional[torch.Tensor]:
        return self.steps[-1].pred_state if self.steps else None

    def training_condition(self) -> Dict[str, object]:
        """把历史偏差汇总成下一轮训练条件：正确区域保持 + 错误区域修复。"""
        if not self.steps:
            return {"has_history": False}
        masks, errs = [], []
        for s in self.steps:
            if s.repair_mask is not None:
                masks.append(s.repair_mask)
            errs.append((s.gen_state - s.pred_state).float().norm(dim=-1).mean())
        repair = torch.stack(masks).mean(0) if masks else torch.zeros_like(self.steps[-1].reliable)
        return {
            "has_history": True,
            "n_segments": len(self.steps),
            "repair_condition": repair,             # [N] 0..1，越大越需要修复
            "mean_drift": float(torch.stack(errs).mean()),
            "note": "正确区域由 repair_condition≈0 保持；错误区域作为下轮条件",
        }


def run_offline_history_loop(
    initial_state: WorldState,
    n_segments: int,
    generate_fn: Callable[[WorldState, Dict[str, object]], torch.Tensor],
    extract_fn: Callable[[torch.Tensor], torch.Tensor],
    predictor, encoder, consistency,
    err_thresh: float = 0.15, conf_thresh: float = 0.5,
) -> SelfGeneratedHistory:
    """跑一段离线自生成历史闭环（不训练生成器，只走数据流）。

    generate_fn(state, cond) -> video_latent (tensor, 任意形状)
    extract_fn(video_latent)  -> gen_state [N, STATE_DIM]（真实版由 World Encoder 承担）
    predictor(h, states, rel, action) -> next_states
    """
    hist = SelfGeneratedHistory()
    state = initial_state
    for seg in range(n_segments):
        enc = encode_world_state(state, batch=1)
        h, summary = encoder(enc)
        pred = predictor(h, enc.states, enc.relations, action=None)  # [1,N,D]
        cond = hist.training_condition()
        latent = generate_fn(state, cond)
        gen = extract_fn(latent).unsqueeze(0)                        # [1,N,D]
        if gen.shape != pred.shape:
            # 对齐到 pred 的 N（截断/补零），不编造状态
            n = pred.shape[1]
            if gen.shape[1] < n:
                gen = F_pad(gen, n)
            else:
                gen = gen[:, :n, :]
        conf = enc.states[..., -1:]                                  # C 字段近似置信度
        from consistency import local_repair_mask
        rep = local_repair_mask(pred, gen, conf.squeeze(-1),
                                enc.mask, err_thresh, conf_thresh)
        hist.push(HistoryStep(
            prompt=state.prompt,
            gen_state=gen.squeeze(0), pred_state=pred.squeeze(0),
            reliable=enc.mask.squeeze(0), repair_mask=rep["mask"].squeeze(0),
            meta={"segment": seg, "mean_error": rep["error"].mean().item()},
        ))
        # 更新历史状态：用生成状态替换对象状态（简化：只更新几何/运动字段）
        state = _advance_state_from_gen(state, gen.squeeze(0))
    return hist


def F_pad(t: torch.Tensor, n: int) -> torch.Tensor:
    b, cur, d = t.shape
    return torch.cat([t, torch.zeros(b, n - cur, d, dtype=t.dtype)], dim=1)


def _advance_state_from_gen(state: WorldState, gen: torch.Tensor) -> WorldState:
    """用生成状态更新对象的几何/运动/深度字段（S0 弱流程，不改 ID）。"""
    from world_state import WorldObjectState, field_slice
    gs, ds, vs = field_slice("geom"), field_slice("depth"), field_slice("vel")
    out = []
    for i, o in enumerate(state.objects):
        if i >= gen.shape[0]:
            out.append(o)
            continue
        g = gen[i, gs][:4].tolist()
        d = gen[i, ds][:2].tolist()
        v = gen[i, vs][:2].tolist()
        out.append(WorldObjectState(
            object_id=o.object_id, class_name=o.class_name,
            bbox=tuple(g) if len(g) == 4 else o.bbox,
            depth=tuple(d) if len(d) == 2 else o.depth,
            vel=tuple(v) if len(v) == 2 else o.vel,
            confidence=o.confidence, appearance=o.appearance,
            relations=list(o.relations), temporal_extent=o.temporal_extent,
        ))
    return WorldState(objects=out, camera=state.camera, event=state.event,
                      source=state.source, prompt=state.prompt)


__all__ = ["HistoryStep", "SelfGeneratedHistory", "run_offline_history_loop"]
