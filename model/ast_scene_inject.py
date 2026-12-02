#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HSTA-R B 接线：把 R1 的 CompiledScene 编译产物接入主干条件接口。

设计红线（对齐 HELIOS-X HSTA-R 文档 §2/§3.2/§11）：
- **零门控起步**：输出 = gate(0) * 投影(scene)，初始严格不改主干，可热启动。
- **默认关**：cfg.ast_scene_inject=False 时本模块不构造、不进 forward。
- **采样前编译一次**：CompiledScene 由 ASTCompilerAdapter 生成，本模块只做张量投影，
  不在 forward 里遍历 Python AST（文档 §2.6）。
- **Object Slots 进模型**：slot_feat/slot_region/slot_pyramid 投影成 [B,S,dim] token，
  作为条件摘要注入（Scene/Camera→P0，Entity→Slots，Relation→跨链）。

消费接口：
  inject(compiled_scene, e) -> e'
    compiled_scene: ast_compiler_adapter.CompiledScene（CPU/GPU 张量已在 to_device）
    e: [B, 6, dim] 或 [B, dim] 主干 AdaLN 条件
  返回同 shape 的 e'，gate 零起步时 e'==e。
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ASTSceneInject(nn.Module):
    """把 CompiledScene 的 object slots 摘要投影成条件，经零门控注入 e。"""

    def __init__(self, dim: int, feat_dim: int = 10, max_slots: int = 16,
                 hidden: int = 128, gate_init: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        self.max_slots = int(max_slots)
        # slot_feat(role/tier/time) + region(4) + pyramid + conf = 10+4+1+1
        in_dim = feat_dim + 4 + 1 + 1
        self.slot_mlp = nn.Sequential(
            nn.Linear(in_dim, int(hidden)), nn.SiLU(),
            nn.Linear(int(hidden), dim),
        )
        # 只让 gate 零起步保证恒等；投影层必须正常初始化，否则 tanh(0)=0 时
        # dL/dgate = dL/dout * proj(=0) = 0，门控永远学不起来（E1 双重零锁教训）。
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.last_summary: Optional[torch.Tensor] = None

    def _slot_tokens(self, compiled_scene) -> torch.Tensor:
        feat = compiled_scene.slot_feat       # [N,10]
        region = compiled_scene.slot_region   # [N,4]
        pyr = compiled_scene.slot_pyramid.float().unsqueeze(-1)  # [N,1]
        conf = compiled_scene.slot_conf.unsqueeze(-1)            # [N,1]
        x = torch.cat([feat.float(), region.float(), pyr, conf], dim=-1)
        return self.slot_mlp(x.to(self.slot_mlp[0].weight.dtype))  # [N,dim]

    def forward(self, compiled_scene, e: torch.Tensor) -> torch.Tensor:
        toks = self._slot_tokens(compiled_scene)          # [N,dim]
        B = e.shape[0]
        conf = compiled_scene.slot_conf.float().unsqueeze(-1)  # [N,1]
        # 2026-12-01 P2 修复：max_slots 之前只存不用。现在按置信度取 top-k，
        # 避免超量低置信 slot 稀释结构条件；N<=max_slots 时行为不变。
        if self.max_slots > 0 and toks.shape[0] > self.max_slots:
            k = min(int(self.max_slots), int(toks.shape[0]))
            idx = torch.topk(conf.squeeze(-1), k, largest=True).indices
            toks, conf = toks[idx], conf[idx]
        # 置信度加权池化成全局条件摘要 [dim]，再广播到 batch
        summary = (toks * conf).sum(dim=0) / (conf.sum() + 1e-6)
        summary = summary.to(e.dtype)
        self.last_summary = summary.detach()
        g = torch.tanh(self.gate).to(e.dtype)
        if e.dim() == 3:                                   # [B,6,dim]
            return e + g * summary.view(1, 1, -1)
        return e + g * summary.view(1, -1)                 # [B,dim]


def build_ast_scene_inject(cfg, dim: int) -> Optional[ASTSceneInject]:
    if not bool(getattr(cfg, "ast_scene_inject", False)):
        return None
    return ASTSceneInject(
        dim=dim,
        feat_dim=int(getattr(cfg, "ast_scene_feat_dim", 10)),
        max_slots=int(getattr(cfg, "ast_scene_max_slots", 16)),
        hidden=int(getattr(cfg, "ast_scene_hidden", 128)),
        gate_init=float(getattr(cfg, "ast_scene_gate_init", 0.0)),
    )
