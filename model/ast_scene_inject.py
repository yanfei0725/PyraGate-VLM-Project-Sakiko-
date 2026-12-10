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

2026-12-10 G5 重构（严格等价优先）
------------------------------------
- 单次张量构造：slot_feat/region/pyramid/conf 只构造/转换一次，置信度张量在
  token 投影与摘要归约之间共享，避免原来 forward 里重复 unsqueeze/float。
- aggregation="hard_topk"（默认）：与旧实现逐值等价（N<=max_slots 时完全不变）。
- aggregation="soft_topk"（**opt-in**）：仅增强，默认不启用，不产生新参数/新 ckpt key。
- DeepSets / Set Transformer / 实体级条件注入：本模块**不默认构造**；如需引入必须
  作为独立 opt-in 类，且不改变 build_ast_scene_inject 的默认行为。
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ASTSceneInject(nn.Module):
    """把 CompiledScene 的 object slots 摘要投影成条件，经零门控注入 e。"""

    def __init__(self, dim: int, feat_dim: int = 10, max_slots: int = 16,
                 hidden: int = 128, gate_init: float = 0.0,
                 aggregation: str = "hard_topk", soft_topk_tau: float = 0.1):
        super().__init__()
        self.dim = int(dim)
        self.max_slots = int(max_slots)
        # 不新增 nn.Parameter / buffer：state_dict key 与旧 ckpt 完全一致。
        if aggregation not in ("hard_topk", "soft_topk"):
            raise ValueError(f"未知聚合模式 {aggregation!r}")
        self.aggregation = str(aggregation)
        self.soft_topk_tau = float(soft_topk_tau)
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

    def _slot_tokens_and_conf(self, compiled_scene):
        """单次构造 slot 输入并同时返回 token 与置信度（共享归约）。

        旧实现在 _slot_tokens 里构造一次 conf（未 .float），又在 forward 里
        构造一次 conf.float()；这里只构造一次 float 版本。由于 slot_mlp 输入
        最终 .to(weight.dtype)，float/slot_conf 原 dtype 的差异不会改变结果；
        而 forward 的 conf 本来就是 float 版本，严格等价。
        """
        conf = compiled_scene.slot_conf.float().unsqueeze(-1)    # [N,1] 唯一构造
        feat = compiled_scene.slot_feat.float()                  # [N,F]
        region = compiled_scene.slot_region.float()              # [N,4]
        pyr = compiled_scene.slot_pyramid.float().unsqueeze(-1)  # [N,1]
        x = torch.cat([feat, region, pyr, conf], dim=-1)
        toks = self.slot_mlp(x.to(self.slot_mlp[0].weight.dtype))  # [N,dim]
        return toks, conf

    def _slot_tokens(self, compiled_scene) -> torch.Tensor:
        """保留旧私有接口：只返回 token（与旧版逐值一致）。"""
        return self._slot_tokens_and_conf(compiled_scene)[0]

    def forward(self, compiled_scene, e: torch.Tensor) -> torch.Tensor:
        toks, conf = self._slot_tokens_and_conf(compiled_scene)
        # 2026-12-01 P2 修复：max_slots 之前只存不用。现在按置信度取 top-k，
        # 避免超量低置信 slot 稀释结构条件；N<=max_slots 时行为不变。
        if self.max_slots > 0 and toks.shape[0] > self.max_slots:
            k = min(int(self.max_slots), int(toks.shape[0]))
            idx = torch.topk(conf.squeeze(-1), k, largest=True).indices
            toks, conf = toks[idx], conf[idx]
        if self.aggregation == "soft_topk":
            # opt-in 增强：置信度经温度 softmax 后再加权，不新增参数。
            w = conf.squeeze(-1) * torch.softmax(
                conf.squeeze(-1) / max(1e-6, self.soft_topk_tau), dim=0)
            w = w.unsqueeze(-1)
            summary = (toks * w).sum(dim=0) / (w.sum() + 1e-6)
        else:
            # 默认路径：硬 top-k + 置信度加权池化，逐值等价旧实现。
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
        # opt-in 增强：未配置时保持 hard_topk 严格等价默认行为
        aggregation=str(getattr(cfg, "ast_scene_aggregation", "hard_topk")),
        soft_topk_tau=float(getattr(cfg, "ast_scene_soft_topk_tau", 0.1)),
    )
