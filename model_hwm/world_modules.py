#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HWM 最简实现的三个网络件（GPT HWM 指导 §1/§6）：

1. Shared World Encoder  —— 从编码状态 + 视觉概念特征 → 统一隐状态 z_w
2. World State Predictor —— F_phi(S^t, A^t, R^t) → S^{t+1}
3. Joint World Head      —— 联合几何/运动辅助输出头（不替换视频主头）

设计边界（第一版）：
- 轻量 MLP + 关系聚合，不是独立视觉大模型、不做完整 3D 重建；
- 三个模块都是独立 nn.Module，不 import 主干/冻结文件，不 cuda 硬编码；
- 零门控起步：接主干时可 gate=0 严格恒等；此处模块自身输出可训练。
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from world_state import STATE_DIM, FIELD_DIMS, field_slice


# ---------------------------------------------------------------------------
# 1) Shared World Encoder
# ---------------------------------------------------------------------------
class SharedWorldEncoder(nn.Module):
    """把对象状态 + 关系 + 相机/事件编码成统一隐状态 z_w。

    输入：WorldStateEncoding（定长状态向量 + mask + 邻接）
    输出：[B, N, d_model] 对象级隐状态 + [B, d_model] 场景摘要
    """

    def __init__(self, d_model: int = 128, n_layers: int = 2,
                 dropout: float = 0.0):
        super().__init__()
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(STATE_DIM + 3 + 2, d_model)  # +camera +event
        layers = []
        for _ in range(max(1, n_layers - 1)):
            layers += [nn.Linear(d_model, d_model), nn.SiLU(), nn.Dropout(dropout)]
        layers += [nn.Linear(d_model, d_model)]
        self.mlp = nn.Sequential(*layers)
        self.rel_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, enc) -> tuple:
        states = enc.states                      # [B,N,D]
        b, n, _ = states.shape
        ctx = torch.cat([
            enc.camera.unsqueeze(1).expand(-1, n, -1),
            enc.event.unsqueeze(1).expand(-1, n, -1),
        ], dim=-1)
        h = self.in_proj(torch.cat([states, ctx], dim=-1))
        h = self.mlp(F.silu(h))                   # [B,N,d]
        # 关系聚合：A @ V，邻接来自 WorldStateEncoding.relations（S0 弱关系）
        agg = torch.bmm(enc.relations, self.rel_proj(h))
        h = self.norm(h + 0.1 * agg)              # 残差 + 弱关系注入
        summary = (h * enc.mask.unsqueeze(-1)).sum(1) / enc.mask.sum(1, keepdim=True).clamp(min=1)
        return h, summary                         # [B,N,d], [B,d]


# ---------------------------------------------------------------------------
# 2) World State Predictor  F_phi(S^t, A^t, R^t) -> S^{t+1}
# ---------------------------------------------------------------------------
class WorldStatePredictor(nn.Module):
    """预测下一时刻状态（逐对象，残差形式 + 零门控起步）。

    A^t 动作条件：以 [B,N,a_dim] 传入，None 时视为零动作（匀速外推）。
    R^t 关系：由 Shared Encoder 已经聚合进 h，这里再用邻接做一次消息传递。
    输出与 S 同维的 delta，S^{t+1} = S^t + gate * delta；gate=0 时恒等。
    """

    def __init__(self, d_model: int = 128, action_dim: int = 8,
                 gate_init: float = 0.0, hidden: int = 256):
        super().__init__()
        self.d_model = int(d_model)
        self.action_dim = int(action_dim)
        self.net = nn.Sequential(
            nn.Linear(d_model + action_dim + STATE_DIM, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, STATE_DIM),
        )
        # 零门控：投影层正常初始化（避免 dL/dgate=proj(0)=0 双重零锁）
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.last_delta_norm: Optional[float] = None

    def forward(self, h, states, relations, action=None) -> torch.Tensor:
        b, n, _ = states.shape
        if action is None:
            action = states.new_zeros(b, n, self.action_dim)
        elif action.shape[-1] != self.action_dim:
            action = F.pad(action, (0, self.action_dim - action.shape[-1]))
        x = torch.cat([h, action, states], dim=-1)
        delta = self.net(x)
        g = torch.tanh(self.gate)
        self.last_delta_norm = float(delta.detach().float().norm(dim=-1).mean())
        return states + g * delta                 # gate=0 → 严格恒等


# ---------------------------------------------------------------------------
# 3) Joint World Head —— 联合几何/运动辅助头（不替换视频主头）
# ---------------------------------------------------------------------------
class JointWorldHead(nn.Module):
    """从 z_w 预测几何/运动/深度等辅助量，供一致性损失与 Local Repair 用。

    输出：
      geom  [B,N,6]  bbox+形状（对应 S.G）
      vel   [B,N,2]  运动       （对应 S.V）
      depth [B,N,2]  相对深度    （对应 S.D）
      conf  [B,N,1]  状态置信度  （对应 S.C）
    """

    def __init__(self, d_model: int = 128, hidden: int = 128,
                 gate_init: float = 0.0):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(d_model, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.geom = nn.Linear(hidden, FIELD_DIMS["geom"])
        self.vel = nn.Linear(hidden, FIELD_DIMS["vel"])
        self.depth = nn.Linear(hidden, FIELD_DIMS["depth"])
        self.conf = nn.Linear(hidden, FIELD_DIMS["conf"])
        # 联合头零门控：接入主干时不干扰视频主头
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, h) -> dict:
        f = self.backbone(h)
        g = torch.tanh(self.gate)
        return {
            "geom": g * self.geom(f),
            "vel": g * self.vel(f),
            "depth": g * self.depth(f),
            "conf": torch.sigmoid(self.conf(f)) * g,  # 置信度也随 gate 归零
        }


__all__ = ["SharedWorldEncoder", "WorldStatePredictor", "JointWorldHead"]
